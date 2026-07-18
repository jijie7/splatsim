# 后端类的定义
import pickle
import threading
import time
from typing import Any, Dict, Optional

import mujoco
import mujoco.viewer
import numpy as np
import zmq
from dm_control import mjcf

from splatsim.robots.robot import Robot

assert mujoco.viewer is mujoco.viewer

# ==========================================
# 辅助函数：将夹爪（Hand/Gripper）模型动态拼接到机械臂（Arm）模型上
# ==========================================
def attach_hand_to_arm(
    arm_mjcf: mjcf.RootElement,
    hand_mjcf: mjcf.RootElement,
) -> None:
    """Attaches a hand to an arm.

    The arm must have a site named "attachment_site".

    Taken from https://github.com/deepmind/mujoco_menagerie/blob/main/FAQ.md#how-do-i-attach-a-hand-to-an-arm

    Args:
      arm_mjcf: The mjcf.RootElement of the arm.
      hand_mjcf: The mjcf.RootElement of the hand.

    Raises:
      ValueError: If the arm does not have a site named "attachment_site".
    """
    physics = mjcf.Physics.from_mjcf_model(hand_mjcf)

    # 寻找机械臂末端的预留挂载点
    attachment_site = arm_mjcf.find("site", "attachment_site")
    if attachment_site is None:
        raise ValueError("No attachment site found in the arm model.")

    # 扩展控制信号(ctrl)和关节位置(qpos)的数组，因为加上了夹爪，自由度变多了
    arm_key = arm_mjcf.find("key", "home")
    if arm_key is not None:
        hand_key = hand_mjcf.find("key", "home")
        if hand_key is None:
            arm_key.ctrl = np.concatenate([arm_key.ctrl, np.zeros(physics.model.nu)])
            arm_key.qpos = np.concatenate([arm_key.qpos, np.zeros(physics.model.nq)])
        else:
            arm_key.ctrl = np.concatenate([arm_key.ctrl, hand_key.ctrl])
            arm_key.qpos = np.concatenate([arm_key.qpos, hand_key.qpos])

    # 将夹爪物理模型附着到挂载点上
    attachment_site.attach(hand_mjcf)

# ==========================================
# 辅助函数：构建完整的 MuJoCo 仿真场景 (Arena)
# ==========================================
def build_scene(robot_xml_path: str, gripper_xml_path: Optional[str] = None):
    # assert robot_xml_path.endswith(".xml")

    # 创建一个空的物理世界
    arena = mjcf.RootElement()
    # 加载机械臂模型
    arm_simulate = mjcf.from_path(robot_xml_path)
    # arm_copy = mjcf.from_path(xml_path)

    # 如果有夹爪模型，就把它拼上去
    if gripper_xml_path is not None:
        # attach gripper to the robot at "attachment_site"
        gripper_simulate = mjcf.from_path(gripper_xml_path)
        attach_hand_to_arm(arm_simulate, gripper_simulate)

    # 将拼好的“机械臂+夹爪”放入物理世界中
    arena.worldbody.attach(arm_simulate)
    # arena.worldbody.attach(arm_copy)

    return arena

# ==========================================
# ZMQ 通信线程：让服务端在后台默默运行，不阻塞主物理循环
# ==========================================
class ZMQServerThread(threading.Thread):
    def __init__(self, server):
        super().__init__()
        self._server = server

    def run(self):
        self._server.serve()

    def terminate(self):
        self._server.stop()

# ==========================================
# 核心网络组件：ZMQ 机器人服务端 (RPC Server)
# ==========================================
class ZMQRobotServer:
    """A class representing a ZMQ server for a robot."""

    def __init__(self, robot: Robot, host: str = "127.0.0.1", port: int = 5556):
        self._robot = robot
        self._context = zmq.Context()
        # 创建 REP (Reply) 类型的 Socket，作为服务端响应请求
        self._socket = self._context.socket(zmq.REP)
        addr = f"tcp://{host}:{port}"
        self._socket.bind(addr)
        self._stop_event = threading.Event()

    def serve(self) -> None:
        """Serve the robot state and commands over ZMQ."""
        self._socket.setsockopt(zmq.RCVTIMEO, 1000)  # Set timeout to 1000 ms
        while not self._stop_event.is_set():
            try:
                # 接收前端发来的指令包裹
                message = self._socket.recv()
                request = pickle.loads(message)

                # 解析前端想干嘛（比如 "获取当前观测 get_observations" 或 "执行动作 command_joint_state"）
                method = request.get("method")
                args = request.get("args", {})
                result: Any
                # 根据方法名，调用底下 MujocoRobotServer 对应的方法
                if method == "num_dofs":
                    result = self._robot.num_dofs()
                elif method == "get_joint_state":
                    result = self._robot.get_joint_state()
                elif method == "command_joint_state":
                    result = self._robot.command_joint_state(**args)
                elif method == "get_observations":
                    result = self._robot.get_observations()
                else:
                    result = {"error": "Invalid method"}
                    print(result)
                    raise NotImplementedError(
                        f"Invalid method: {method}, {args, result}"
                    )

                # 将执行结果打包发送回前端
                self._socket.send(pickle.dumps(result))
            except zmq.error.Again:
                print("Timeout in ZMQLeaderServer serve")
                # Timeout occurred, check if the stop event is set

    def stop(self) -> None:
        self._stop_event.set()
        self._socket.close()
        self._context.term()

# ==========================================
# 核心物理组件：MuJoCo 机器人仿真服务器
# ==========================================
class MujocoRobotServer:
    def __init__(
        self,
        xml_path: str,
        gripper_xml_path: Optional[str] = None,
        host: str = "127.0.0.1",
        port: int = 5556,
        print_joints: bool = False,
    ):
        self._has_gripper = gripper_xml_path is not None
        # 使用上面的函数构建物理世界
        arena = build_scene(xml_path, gripper_xml_path)

        # 加载所有 3D 模型文件（网格/Mesh）到内存，供物理引擎计算碰撞和渲染使用
        assets: Dict[str, str] = {}
        for asset in arena.asset.all_children():
            if asset.tag == "mesh":
                f = asset.file
                assets[f.get_vfs_filename()] = asset.file.contents

        xml_string = arena.to_xml_string()
        # save xml_string to file
        with open("arena.xml", "w") as f:
            f.write(xml_string)

        # 正式初始化 MuJoCo 物理引擎的核心对象：Model (包含设定参数) 和 Data (包含运行时的动态数据)
        self._model = mujoco.MjModel.from_xml_string(xml_string, assets)
        self._data = mujoco.MjData(self._model)

        # 获取机器人的关节自由度数量
        self._num_joints = self._model.nu

        self._joint_state = np.zeros(self._num_joints)
        self._joint_cmd = self._joint_state

        # 初始化上面定义的 ZMQ 通信服务，并放入后台线程
        self._zmq_server = ZMQRobotServer(robot=self, host=host, port=port)
        self._zmq_server_thread = ZMQServerThread(self._zmq_server)

        self._print_joints = print_joints

    def num_dofs(self) -> int:
        return self._num_joints

    def get_joint_state(self) -> np.ndarray:
        return self._joint_state

    # 接收前端大脑传来的新动作，并暂存到 _joint_cmd 里
    def command_joint_state(self, joint_state: np.ndarray) -> None:
        assert len(joint_state) == self._num_joints, (
            f"Expected joint state of length {self._num_joints}, "
            f"got {len(joint_state)}."
        )
        if self._has_gripper:
            _joint_state = joint_state.copy()
            # 夹爪的控制信号映射（将0-1的开合度放大到物理引擎需要的控制范围）
            _joint_state[-1] = _joint_state[-1] * 255
            self._joint_cmd = _joint_state
        else:
            self._joint_cmd = joint_state.copy()

    def freedrive_enabled(self) -> bool:
        return True

    def set_freedrive_mode(self, enable: bool):
        pass

    # 前端大脑调用这个函数来“看”当前机械臂处于什么状态
    def get_observations(self) -> Dict[str, np.ndarray]:
        # 从 MuJoCo 的内存(data.qpos)中直接提取此刻真实的关节位置和速度
        joint_positions = self._data.qpos.copy()[: self._num_joints]
        joint_velocities = self._data.qvel.copy()[: self._num_joints]
        ee_site = "attachment_site"
        try:
            # 提取末端执行器（夹爪）的 X, Y, Z 坐标
            ee_pos = self._data.site_xpos.copy()[
                mujoco.mj_name2id(self._model, 6, ee_site)
            ]
            # 提取夹爪的空间旋转矩阵，并转化为四元数(Quaternion)
            ee_mat = self._data.site_xmat.copy()[
                mujoco.mj_name2id(self._model, 6, ee_site)
            ]
            ee_quat = np.zeros(4)
            mujoco.mju_mat2Quat(ee_quat, ee_mat)
        except Exception:
            ee_pos = np.zeros(3)
            ee_quat = np.zeros(4)
            ee_quat[0] = 1
        gripper_pos = self._data.qpos.copy()[self._num_joints - 1]

        # 将收集好的所有状态打包成字典返回给前端
        return {
            "joint_positions": joint_positions,
            "joint_velocities": joint_velocities,
            "ee_pos_quat": np.concatenate([ee_pos, ee_quat]),
            "gripper_position": gripper_pos,
        }

    # ==========================================
    # 物理引擎主心脏：不断的推进时间流逝
    # ==========================================
    def serve(self) -> None:
        # 启动后台 ZMQ 监听线程，随时准备接收前端指令
        self._zmq_server_thread.start()
        # 启动 MuJoCo 自带的 3D 物理可视化查看器
        with mujoco.viewer.launch_passive(self._model, self._data) as viewer:
            while viewer.is_running():
                step_start = time.time()

                # mj_step can be replaced with code that also evaluates
                # a policy and applies a control signal before stepping the physics.
                # 把前端发过来的动作指令(_joint_cmd)，赋值给物理引擎的控制寄存器
                self._data.ctrl[:] = self._joint_cmd
                # self._data.qpos[:] = self._joint_cmd
                # 【物理步进核心】：让物理世界的时间往前走一步！
                # 这一步会算尽天下事：重力怎么往下掉、骨头有没有互相撞到、电机施加的扭矩导致关节转了多少度
                mujoco.mj_step(self._model, self._data)
                self._joint_state = self._data.qpos.copy()[: self._num_joints]

                # 更新自身记录的状态变量
                if self._print_joints:
                    print(self._joint_state)

                # Example modification of a viewer option: toggle contact points every two seconds.
                # 将物理引擎后台算出的最新姿态，同步刷新到电脑屏幕的 3D 查看器上
                with viewer.lock():
                    # TODO remove?
                    viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(
                        self._data.time % 2
                    )

                # Pick up changes to the physics state, apply perturbations, update options from GUI.
                viewer.sync()

                # 锁帧：控制现实世界的时间和物理世界的时间流速一致
                # Rudimentary time keeping, will drift relative to wall clock.
                time_until_next_step = self._model.opt.timestep - (
                    time.time() - step_start
                )
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)

    def stop(self) -> None:
        self._zmq_server_thread.join()

    def __del__(self) -> None:
        self.stop()
