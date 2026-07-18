import pickle
import threading
import time
from typing import Any, Dict, Optional

import mujoco
import mujoco.viewer
import numpy as np
import zmq  # ZeroMQ，用于跨进程/节点通信，SplatSim中用于轨迹发送端和渲染接收端的通信
from dm_control import mjcf

from splatsim.robots.robot import Robot

assert mujoco.viewer is mujoco.viewer
import pybullet as p


import urdf_models.models_data as md
# 导入 PyBullet 路径规划工具，用于在生成轨迹时避障和求解运动学
from pybullet_planning.interfaces.robots.collision import pairwise_collision
from pybullet_planning import plan_joint_motion, get_movable_joints, set_joint_positions
import random
from collections import namedtuple
import math

import os
import pickle

# ==============================================================================
# ZMQ 通信线程类：用于在后台持续监听来自客户端（如轨迹回放脚本）的请求
# ==============================================================================
class ZMQServerThread(threading.Thread):
    def __init__(self, server):
        super().__init__()
        self._server = server

    def run(self):
        self._server.serve()

    def terminate(self):
        self._server.stop()

# ==============================================================================
# 数学工具：旋转矩阵转欧拉角
# ==============================================================================
def rotation_matrix_to_euler_angles(R):
    """
    Convert a rotation matrix to Euler angles.
    
    Parameters:
    R (numpy.ndarray): A 3x3 rotation matrix.
    
    Returns:
    tuple: A tuple containing the Euler angles (roll, pitch, yaw) in radians.
    """
    assert R.shape == (3, 3), "Rotation matrix must be 3x3"

    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])

    singular = sy < 1e-6

    if not singular:
        x = math.atan2(R[2, 1], R[2, 2])  # Roll
        y = math.atan2(-R[2, 0], sy)      # Pitch
        z = math.atan2(R[1, 0], R[0, 0])  # Yaw
    else:
        x = math.atan2(-R[1, 2], R[1, 1])
        y = math.atan2(-R[2, 0], sy)
        z = 0

    return x, y, z

# ==============================================================================
# ZMQ 机器人服务端：负责解析网络请求并调用底层机器人的物理控制接口
# ==============================================================================
class ZMQRobotServer:
    """A class representing a ZMQ server for a robot."""

    def __init__(self, robot: Robot, host: str = "127.0.0.1", port: int = 5556):
        self._robot = robot
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.REP)
        addr = f"tcp://{host}:{port}"
        self._socket.bind(addr)
        self._stop_event = threading.Event()

    def serve(self) -> None:
        """Serve the robot state and commands over ZMQ."""
        self._socket.setsockopt(zmq.RCVTIMEO, 1000)  # Set timeout to 1000 ms
        while not self._stop_event.is_set():
            try:
                # 接收来自 run_env_sim.py 等客户端发来的打包指令
                message = self._socket.recv()
                request = pickle.loads(message)

                # Call the appropriate method based on the request
                method = request.get("method")
                args = request.get("args", {})
                result: Any
                # 根据指令调用对应的方法（获取状态、控制关节、控制物体姿态等）
                if method == "num_dofs":
                    result = self._robot.num_dofs()
                elif method == "get_joint_state":
                    result = self._robot.get_joint_state()
                elif method == "command_joint_state":
                    result = self._robot.command_joint_state(**args)
                elif method == "get_observations":
                    result = self._robot.get_observations()
                # ====== 新增下面这两行 ======
                elif method == "set_object_pose":
                    result = self._robot.set_object_pose(**args)
                # ==========================
                else:
                    result = {"error": "Invalid method"}
                    print(result)
                    raise NotImplementedError(
                        f"Invalid method: {method}, {args, result}"
                    )

                self._socket.send(pickle.dumps(result))
            except zmq.error.Again:
                # print("Timeout in ZMQLeaderServer serve")
                pass
                # Timeout occurred, check if the stop event is set

    def stop(self) -> None:
        self._stop_event.set()
        self._socket.close()
        self._context.term()

# ==============================================================================
# 旧版 / 基础的 PyBullet 机器人服务端 (用于生成演示数据 / 物理仿真)
# 这个类负责搭建带有桌子、积木/水果的场景，并利用运动学规划生成抓取轨迹
# ==============================================================================
class OldPybulletRobotServer:
    def __init__(
        self,
        # urdf_path: str = '../gaussian-splatting/pybullet-playground/urdf/sisbot.urdf',
        urdf_path: str = '/data/fengmj/SplatSim/splatsim/robot_definitions/urdf/sisbot.urdf',
        host: str = "127.0.0.1",
        port: int = 5556,
        print_joints: bool = False,
        use_gripper: bool = True,
    ):
        
        self._zmq_server = ZMQRobotServer(robot=self, host=host, port=port)
        self._zmq_server_thread = ZMQServerThread(self._zmq_server)
        self.pybullet_client = p
        self.urdf_path = urdf_path
        self._num_joints = 7
        self.pybullet_client.connect(p.DIRECT)
        self.pybullet_client.setAdditionalSearchPath("/data/fengmj/SplatSim/splatsim/robot_definitions/urdf")

        # 加载机械臂模型
        flags = self.pybullet_client.URDF_USE_IMPLICIT_CYLINDER
        self.dummy_robot = self.pybullet_client.loadURDF(self.urdf_path, [0, 0, -0.1], useFixedBase=True, flags=flags)

        # 获取各个关节信息并记录末端执行器（End Effector）的 ID
        for i in range(self.pybullet_client.getNumJoints(self.dummy_robot)):
            info = self.pybullet_client.getJointInfo(self.dummy_robot, i)
            joint_id = info[0]
            joint_name = info[1].decode("utf-8")
            joint_type = info[2]
            if joint_name == "ee_fixed_joint":
                self.ur5e_ee_id = joint_id

        self.use_gripper = use_gripper
        if self.use_gripper:
            self.setup_gripper()  # 初始化夹爪联动
        # else:
        #     self.setup_spatula()
        #     pass

        # self.pybullet_client.resetBasePositionAndOrientation(self.robot, [0, 0, -0.1], [0, 0, 0, 1])
        # self.pybullet_client.resetBasePositionAndOrientation(self.dummy_robot, [0, 0, -0.1], [0, 0, 0, 1])
        self.joint_signs = [1, 1, -1, 1, 1, 1, 1]
        self.offsets = [np.pi/2, 0, 0, 0, 0, 0, 0]

        model_lib = md.model_lib()
        # objectid = self.pybullet_client.loadURDF(model_lib['potato_chip_1'], [0.5, 0.15, 0])

        # 设置场景中物体的初始随机位置和姿态
        # x = random.uniform(0.4, 0.6)
        # y = random.uniform(-0.3, 0.3)
        x = random.uniform(0.2, 0.7)
        y = random.uniform(-0.4, 0.4)
        # random euler angles for the orientation of the object
        euler_z =  random.uniform(-np.pi, np.pi)
        # random quaternion for the orientation of the object
        quat = self.pybullet_client.getQuaternionFromEuler([0, 0, 0])

        # 加载场景中的操作物体（如绿块、红块等）
        models_lib = md.model_lib()
        self.object_name_list = ['greenblock', 'redblock']
        self.splat_object_name_list = ['greenblock', 'redblock']
        self.randomize_object_positions = [True, False]
        self.randomize_object_rotations = [False, True]
        self.rotation_values = [[0, 0],  [-np.pi/6, np.pi/6]]
        self.use_fixed_base = [False,  True]
        global_scaling_list = [1, 1]
        self.urdf_object_list = []
        for object_name in range(len(self.object_name_list)):
            if self.object_name_list[object_name] in models_lib.model_name_list:
                object_loaded = self.pybullet_client.loadURDF(models_lib[self.object_name_list[object_name]], [x, y, 0.0], quat, globalScaling=global_scaling_list[object_name], useFixedBase=self.use_fixed_base[object_name])
                self.urdf_object_list.append(object_loaded)
            else:

                object_path = '/data/fengmj/SplatSim/virtual_objects/' + self.object_name_list[object_name] + '/object.urdf'
                object_loaded = self.pybullet_client.loadURDF(object_path, [x, y, 0.0], quat, globalScaling=1, useFixedBase=self.use_fixed_base[object_name])
                self.urdf_object_list.append(object_loaded)

        # 重置特定物体（如盘子/盒子）的位置
        self.pybullet_client.resetBasePositionAndOrientation(self.urdf_object_list[-1], [0.3, -0.5, 0.07], p.getQuaternionFromEuler([0, 0, np.pi/2]))

        # ======================================================================
        # 预设各种物体的“抓取位姿变换矩阵”（相对于物体中心），用于生成轨迹时的目标点
        # ======================================================================
        self.orange_grasp_pose = np.array([[ 0.02869176, -0.1490479,   0.98841363,  0.01647557],
                                    [-0.9995383 , -0.01416883,  0.0268781,   0.00119144],
                                    [ 0.00999854, -0.98872846, -0.14938562,  0.24006281],
                                    [ 0. ,         0. ,         0.,          1.        ]])



        self.banana_grasp_pose_1 = np.array([[-0.13784676, -0.14873802,  0.97922177,  0.01055928],
                                            [-0.98239786,  0.14637033, -0.11606107, -0.06527538],
                                            [-0.12606632, -0.97798401, -0.16629659,  0.23013977],
                                            [ 0.,          0.,          0.,          1.        ]])
        
        self.banana_grasp_pose_2 = np.array([[ 0.12773567,  0.02665088, -0.99145011,  0.00692899],
                                            [-0.87105321,  0.481048,   -0.09929316, -0.14203231],
                                            [ 0.47428884,  0.87628908,  0.08466133, -0.20627994],
                                            [ 0.,          0.,          0.,          1.        ]])

        

        self.apple_grasp_pose = np.array([[-0.12515046, -0.0412762,   0.99127879,  0.00471373],
                                [-0.98896543, -0.07464537, -0.12796658,  0.01413896],
                                [ 0.07927635, -0.99635553, -0.03147883,  0.27105228],
                                [ 0. ,         0. ,         0.,          1.        ]])
        
        # self.strawberry_grasp_pose = np.array([[-0.19612399,  0.06661985,  0.97831344 ,-0.03194745],
        #                                 [-0.90997152, -0.38409934, -0.15626751,  0.10821076],
        #                                 [ 0.36535902, -0.92088517,  0.13595326,  0.23474673],
        #                                 [ 0.,          0. ,         0. ,         1.        ]])

        self.strawberry_grasp_pose = np.array([[ 6.03600159e-04, 4.74883933e-01,  8.80048229e-01, -1.17034260e-01],
                                [-7.31850150e-01, -5.99512796e-01,  3.24005810e-01,  1.57542460e-01],
                                [ 6.81465328e-01, -6.44258999e-01,  3.47182012e-01,  1.72402069e-01],
                                [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]])
        
        self.grasp_poses = [self.orange_grasp_pose,]
        
        # 定义物体放置/丢弃的目标位置
        self.drop_ee_pos = [0.3, -0.5, 0.2375]
        self.drop_ee_euler = [-np.pi/2, 0, -np.pi/2]
        self.drop_ee_quat = self.pybullet_client.getQuaternionFromEuler(self.drop_ee_euler)

        # 设置机械臂初始关节角度
        initial_joint_state = [0, -np.pi/2, np.pi/2, -np.pi/2, -np.pi/2, 0]
        for i in range(1, 7):
            self.pybullet_client.resetJointState(self.dummy_robot, i, initial_joint_state[i-1])

        # 利用逆运动学 (IK) 计算机械臂到达 Drop 位置所需的关节角度
        lower_limits = [-np.pi, -np.pi, -np.pi, -np.pi, -np.pi, -np.pi]
        upper_limits = [np.pi, 0, np.pi, np.pi, np.pi, np.pi]
        self.drop_ee_joint = self.pybullet_client.calculateInverseKinematics(self.dummy_robot, 6, self.drop_ee_pos, self.drop_ee_quat, maxNumIterations=100000, 
                                                                             residualThreshold=1e-10, lowerLimits=lower_limits, upperLimits=upper_limits)
        
        print('drop_ee_joint', self.drop_ee_joint)


        # 设置场景物理参数（重力、地面、摩擦力等）
        for i in range(1, 7):
            self.pybullet_client.resetJointState(self.dummy_robot, i, self.drop_ee_joint[i-1])
        



        #change the friction of the object
        for T_object in self.urdf_object_list:  
            # self.pybullet_client.changeDynamics(T_object, -1, lateralFriction=16.5)
            # self.pybullet_client.changeDynamics(T_object, -1, rollingFriction=-10)

            #rolling friction
            # self.pybullet_client.changeDynamics(T_object, -1, rollingFriction=0)
            inertia = p.getDynamicsInfo(T_object, -1)[2]

        #add gravity
        self.pybullet_client.setGravity(0, 0, -9.81)
        
        #add plane
        import pybullet_data
        self.pybullet_client.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.plane = self.pybullet_client.loadURDF("plane.urdf", [0, 0, -0.022])

        # 放置一面隐形墙，防止物体掉落或机械臂越界
        quat = self.pybullet_client.getQuaternionFromEuler([ 0, np.pi/2,0])
        self.wall = self.pybullet_client.loadURDF("plane.urdf", [-0.4, 0, 0.0], quat)

        ##add a spher at 0.4, 0.5 0.01 without urdf 
        # self.sphere = self.pybullet_client.createVisualShape(shapeType=p.GEOM_SPHERE, radius=0.05, rgbaColor=[1, 0, 0, 1], specularColor=[0.4, .4, 0], visualFramePosition=[0.4, 0.6, 0.01])
        # self.sphere_id = self.pybullet_client.createMultiBody(baseMass=0, baseVisualShapeIndex=self.sphere)

        


        ## add stage 
        self.stage = 0 


        #change the friction of the plane
        # self.pybullet_client.changeDynamics(self.plane, -1, lateralFriction=random.uniform(0.2, 1.1))

        #set time step
        self.pybullet_client.setTimeStep(1/240)
        # self.pybullet_client.setRealTimeSimulation(0)

        #current gripper state 
        self.current_gripper_action = 0

        # ====== 核心数据存储路径：在这里指定生成的 .pkl 轨迹文件的保存位置 ======
        self.path = '/data/fengmj/data/splatsim/bc_data/assembly/'
        #get no of folders in the path
        self.trajectory_count = len(os.listdir(self.path))

        # self.trajectory_count = 

        # 预热仿真引擎，让物体自然下落稳定
        for i in range(100):
            self.pybullet_client.stepSimulation()
            # time.sleep(1/240)

        
    def set_object_pose(self, object_name: str, position, orientation, use_gravity: bool = False):
        """
        接收前端发来的轨迹中记录的物体坐标，
        让 PyBullet 里的积木（如 greenblock）真正移动到对应位置！
        """
        if object_name in self.splat_object_name_list:
            # 找到对应物体的 ID
            idx = self.splat_object_name_list.index(object_name)
            obj_id = self.urdf_object_list[idx]
            # 瞬间重置物体的位置和姿态
            self.pybullet_client.resetBasePositionAndOrientation(obj_id, position, orientation)
        
        return True
        
    def num_dofs(self) -> int:
        return 7


    def get_joint_state(self) -> np.ndarray:
        # 获取当前机器人的所有关节角度
        # return self._joint_state
        joint_states = []
        num_joints = self.pybullet_client.getNumJoints(self.dummy_robot)
        for i in range(1, num_joints):
            joint_states.append(self.pybullet_client.getJointState(self.dummy_robot, i)[0])
        return np.array(joint_states)
    

    def get_joint_state_dummy(self) -> np.ndarray:
        # return self._joint_state
        joint_states = []
        num_joints = self.pybullet_client.getNumJoints(self.dummy_robot)
        for i in range(1, num_joints):
            joint_states.append(self.pybullet_client.getJointState(self.dummy_robot, i)[0])
        return np.array(joint_states)

    def command_joint_state(self, joint_state: np.ndarray) -> None:
        """接收指令，控制机械臂移动到指定位姿。在回放模式下被频繁调用。"""
        assert len(joint_state) == self._num_joints, (
            f"Expected joint state of length {self._num_joints}, "
            f"got {len(joint_state)}."
        )

        # 1. 直接瞬移机械臂的 6 个关节到历史轨迹的确切位置
        for i in range(1, 7):
            self.pybullet_client.resetJointState(self.dummy_robot, i, joint_state[i-1])

        # 2. 瞬移夹爪状态
        if self.use_gripper:
            # PyBullet 夹爪通常由 mimic joints 组成，需要直接重置主要驱动关节
            open_length = (1 - joint_state[-1]) * 0.085
            import math
            open_angle = 0.715 - math.asin((open_length - 0.010) / 0.1143)
            self.pybullet_client.resetJointState(self.dummy_robot, self.mimic_parent_id, open_angle)
            self.current_gripper_action = joint_state[-1]

    def freedrive_enabled(self) -> bool:
        return True

    def set_freedrive_mode(self, enable: bool):
        pass

    def get_observations(self) -> Dict[str, np.ndarray]:
        """
        打包当前所有的状态信息（关节、末端坐标、物体坐标等），
        用于保存到 .pkl 轨迹文件中！这是 Sim2Real 数据集增广的核心数据结构。
        """
        import torch

        joint_positions = self.get_joint_state()
        joint_positions_dummy = self.get_joint_state_dummy()
        joint_velocities = np.array([self.pybullet_client.getJointState(self.dummy_robot, i)[1] for i in range(7)])

        dummy_ee_pos, dummy_ee_quat = self.pybullet_client.getLinkState(self.dummy_robot, 6)[0], self.pybullet_client.getLinkState(self.dummy_robot, 6)[1]
        #get the euler angles from the quaternion
        dummy_ee_euler = self.pybullet_client.getEulerFromQuaternion(dummy_ee_quat)

        #get quaternion from euler angles
        dummy_ee_quat_reconstruct = self.pybullet_client.getQuaternionFromEuler(dummy_ee_euler)

        #print the euler angles and the reconstructed quaternion
        self.current_gripper_state = self.get_current_gripper_state() / 0.8

        
        #combine the position and euler angles and self.current_gripper_state to get the state
        state = np.concatenate([dummy_ee_pos, dummy_ee_euler, [self.current_gripper_state]])
        action = np.concatenate([dummy_ee_pos, dummy_ee_euler, [self.current_gripper_action]])

        # # ====== 新增：用 PyBullet 渲染全局基座视角的 RGB 图像 ======
        # view_matrix = self.pybullet_client.computeViewMatrix(
        #     cameraEyePosition=[1.0, 0.0, 0.5],      # 相机放在哪里 (你可以自己微调)
        #     cameraTargetPosition=[0.0, 0.0, 0.0],   # 相机看哪里
        #     cameraUpVector=[0, 0, 1]
        # )
        # proj_matrix = self.pybullet_client.computeProjectionMatrixFOV(
        #     fov=60, aspect=640/480, nearVal=0.1, farVal=100.0
        # )
        
        # # 注意1：修改 renderer 为 ER_TINY_RENDERER，解决 X11 服务器无显示器报错的问题
        # _, _, rgb, _, _ = self.pybullet_client.getCameraImage(
        #     640, 480, view_matrix, proj_matrix, renderer=self.pybullet_client.ER_TINY_RENDERER
        # )
        
        # # 注意2：将 PyBullet 返回的元组转换为 Numpy 数组，并重塑为 (高度, 宽度, RGBA通道)
        # rgb_arr = np.array(rgb, dtype=np.uint8).reshape((480, 640, 4))
        
        # # 2. 截取前 3 个通道 (RGB) —— 你刚才很可能漏掉了下面这一行！
        # base_rgb_image = rgb_arr[:, :, :3]  
        
        # # 3. 转成 Tensor 并排列维度
        # base_rgb_tensor = torch.from_numpy(base_rgb_image).permute(2, 0, 1)
        # # =======================================================================

        # Target object position and orientation

        observations = {"joint_positions": joint_positions[:7],
            "all_joint_positions": joint_positions,
            "joint_velocities": joint_velocities,
            "joint_positions_dummy": joint_positions_dummy,
            "state": state,
            "action": action,
            # ====== 修改：这里传入刚才转换好的 Tensor ======
            # "base_rgb": base_rgb_tensor, 
            "base_rgb": None,
            # ============================================
            "ee_pos_quat": np.concatenate([dummy_ee_pos, dummy_ee_quat]),
            "gripper_position": np.array([self.current_gripper_state]),
            # ======================================================
            }
        
        # 遍历所有物体，保存它们此时此刻的真实物理坐标
        for i in range(len(self.urdf_object_list)):
            object_pos, object_quat = self.pybullet_client.getBasePositionAndOrientation(self.urdf_object_list[i])
            observations[self.splat_object_name_list[i]+ "_position"] = object_pos
            observations[self.splat_object_name_list[i] + "_orientation"] = object_quat

        return observations

    def serve(self) -> None:
        """
        核心服务循环。
        如果是用来【生成轨迹数据】，这里面包含了大量的自动轨迹规划逻辑：
        随机化物体位置 -> 运动学逆解 -> 避障路径规划 -> 控制机械臂抓取 -> 保存.pkl数据。
        """
        self._zmq_server_thread.start()
        initial_joint_state = [0, -np.pi/2, np.pi/2, -np.pi/2, -np.pi/2, 0]
        self.initial_joint_state = initial_joint_state
        joint_signs = [1, 1, 1, 1, 1, 1]
        for i in range(1, 7):
            self.pybullet_client.resetJointState(self.dummy_robot, i, initial_joint_state[i-1]*joint_signs[i-1])
            self.move_gripper(0.0)

        #get initial ee position and orientation
        self.initial_ee_pos, self.initial_ee_quat = self.pybullet_client.getLinkState(self.dummy_robot, 6)[0], self.pybullet_client.getLinkState(self.dummy_robot, 6)[1]
        #print joint angles 
        joint_states = []
        for i in range(1, 19):
            joint_states.append(self.pybullet_client.getJointState(self.dummy_robot, i)[0])


        for i in range(10000):
            #set to initial joint state
            for i in range(1, 7):
                self.pybullet_client.resetJointState(self.dummy_robot, i, initial_joint_state[i-1]*joint_signs[i-1])
            self.pybullet_client.stepSimulation()
            # time.sleep(1/240)

        # ====== 轨迹自动生成循环 ======
        while True:
            # self.get_camera_image_from_end_effector()
            # 1. 域随机化 (Domain Randomization)：随机打乱场景中物体的位置和姿态
            collison_between_objects = True
            while collison_between_objects:
                collison_between_objects = False
                for object_id in range(len(self.urdf_object_list)):
                    if self.randomize_object_positions[object_id]:
                        #randomly reset the object position and orientation
                        x = random.uniform(0.2, 0.6)
                        y = random.uniform(-0.5, 0.5)
                        # random euler angles for the orientation of the object
                        euler_z =  random.uniform(self.rotation_values[object_id][0], self.rotation_values[object_id][1])
                        # random quaternion for the orientation of the object
                        #get object name from the object id
                        object_name = self.object_name_list[object_id]
                        if object_name == 'plastic_banana':
                            flip = random.choice([0, 1])
                            if flip == 1:
                                self.grasp_poses[object_id] = self.banana_grasp_pose_2
                                quat = self.pybullet_client.getQuaternionFromEuler([0, np.pi, euler_z])
                                self.pybullet_client.resetBasePositionAndOrientation(self.urdf_object_list[object_id], [x, y, 0], quat)

                            else :
                                self.grasp_poses[object_id] = self.banana_grasp_pose_1
                                quat = self.pybullet_client.getQuaternionFromEuler([0, 0, euler_z])
                                self.pybullet_client.resetBasePositionAndOrientation(self.urdf_object_list[object_id], [x, y, 0], quat)

                        else : 
                            quat = self.pybullet_client.getQuaternionFromEuler([0, 0, euler_z])
                            self.pybullet_client.resetBasePositionAndOrientation(self.urdf_object_list[object_id], [x, y, 0], quat)

                # 检查物体之间是否有碰撞，如果有则重新随机化
                for object_id in range(len(self.urdf_object_list)):
                    for object_id_2 in range(len(self.urdf_object_list)):
                        if object_id != object_id_2:
                            collison_between_objects_1 = pairwise_collision(self.urdf_object_list[object_id], self.urdf_object_list[object_id_2])
                            if collison_between_objects_1:
                                collison_between_objects = True
                                break


            
            # 2. 随机化放置盘子和掉落位置 (Drop Location)
            # [0.3, -0.5, 0.07]
            while True:
                x = random.uniform(0.2, 0.65)
                y =  random.uniform(-0.4, 0.4)
                z = 0.

                #get obj[0] position 
                object_pos, object_quat = self.pybullet_client.getBasePositionAndOrientation(self.urdf_object_list[0])
                

                euler_z =  0
                quat = self.pybullet_client.getQuaternionFromEuler([0, 0, euler_z])

                self.pybullet_client.resetBasePositionAndOrientation(self.urdf_object_list[-1], [x, y, z], quat)
                
                self.drop_ee_pos = [x-0.0175, y, 0.285]    

                #calculate the drop ee joint
                self.drop_ee_joint = self.pybullet_client.calculateInverseKinematics(self.dummy_robot, 6, self.drop_ee_pos, self.drop_ee_quat, maxNumIterations=100000,)

                #check the distance between the object and the drop location
                if np.linalg.norm(np.array(object_pos)[:2] - np.array([x, y])) > 0.05:
                    break

            
            for i in range(10000):
                self.pybullet_client.stepSimulation()
                # time.sleep(1/240)
                self.move_gripper(0.084)
                for k in range(1, 7):
                    self.pybullet_client.resetJointState(self.dummy_robot, k, initial_joint_state[k-1]*joint_signs[k-1])
            

            self.pybullet_client.stepSimulation()

            # 创建保存当前轨迹的文件夹
            os.makedirs(self.path + str(self.trajectory_count).zfill(3), exist_ok=True)
            self.trajectory_length = 0

            #generating random initial joint state using random end effector position and orientation
            # 生成机械臂的一个随机初始位置
            if random.uniform(0, 1) > 0.2:
                random_ee_pos = np.array([random.uniform(0.2, 0.5), random.uniform(-0.6, 0.6), random.uniform(0.25, 0.65)])
            else:
                #get object position
                object_pos, object_quat = self.pybullet_client.getBasePositionAndOrientation(self.urdf_object_list[0])
                random_x = random.uniform(-0.1, 0.1)
                random_y = random.uniform(-0.1, 0.1)
                random_x = 0.05 * random_x / np.abs(random_x) + random_x
                random_y = 0.05 * random_y / np.abs(random_y) + random_y
                random_ee_pos = np.array([object_pos[0] + random_x, object_pos[1] + random_y, object_pos[2] + random.uniform(0.25, 0.3)])
            # random_ee_pos = np.array([random.uniform(0.2, 0.5), random.uniform(-0.6, 0.6), random.uniform(0.2, 0.65)])
            random_ee_quat = self.initial_ee_quat

            #get the euler angles from the quaternion
            #get quaternion from euler angles
            random_ee_quat = self.initial_ee_quat
            #joint angles using inverse kinematics
            initial_joint_positions = self.pybullet_client.calculateInverseKinematics(self.dummy_robot, 6, random_ee_pos, random_ee_quat, maxNumIterations=100000, residualThreshold=1e-10)

            #reset the joint positions to the initial joint positions
            
            for i in range(1, 7):
                self.pybullet_client.resetJointState(self.dummy_robot, i, initial_joint_positions[i-1])

            


            all_paths = []
            skip_recording_first = 0
            object_order = [0]

            # skip_recording_first = 1

            # 3. 开始执行复杂的轨迹规划 (Move to Object -> Pre-grasp -> Grasp -> Move to Drop -> Drop)
            for object in object_order:

                #get object position
                object_pos, object_quat = self.pybullet_client.getBasePositionAndOrientation(self.urdf_object_list[object])

                # 根据预设的抓取姿势计算目标末端位姿
                object_transformation = np.eye(4)
                object_transformation[:3, :3] = np.array(self.pybullet_client.getMatrixFromQuaternion(object_quat)).reshape(3, 3)
                object_transformation[:3, 3] = np.array(object_pos)

                #get the end effector position and orientation according to self.apple_grasp_pose
                ee_transformation =  object_transformation @ self.grasp_poses[object]

                # 求解 Pre-grasp 到 Grasp 这一小段的平滑路径
                pre_grasp2grasp_path, pregrasp_transformation = self.pre_grasp_to_grasp(ee_transformation)
                if pre_grasp2grasp_path is None:
                    break

                ee_pos = pregrasp_transformation[:3, 3]
                #convert transformation matrix to euler angles
                ee_euler = rotation_matrix_to_euler_angles(ee_transformation[:3, :3])
                ee_quat = self.pybullet_client.getQuaternionFromEuler(ee_euler)

                # IK 求解目标关节角
                joint_positions = self.pybullet_client.calculateInverseKinematics(self.dummy_robot, 6, ee_pos, ee_quat, maxNumIterations=100000, residualThreshold=1e-10)
                joint_positions = list(joint_positions)
                

                # 调用 plan_joint_motion 进行避障路径规划（避免机械臂碰到桌子或其他物体）
                ik_joints = get_movable_joints(self.dummy_robot)
                ik_joint_positions = []
                path = plan_joint_motion(self.dummy_robot, ik_joints, joint_positions, obstacles=[self.plane, self.urdf_object_list[0], self.urdf_object_list[1]], self_collisions=False)

                #set the joints to the last joint positions of path
                if path is not None :
                    #reset the joint positions to the initial joint positions
                    for i in range(1, 7):
                        self.pybullet_client.resetJointState(self.dummy_robot, i, path[0][i-1])

                else : 
                    break

                path = path 

                if path is not None:
                    all_paths.append(path)

                all_paths.append(pre_grasp2grasp_path)

                all_paths.append(pre_grasp2grasp_path[::-1])


                
                #set the joint angle to pre_grasp2grasp_path[0]
                for i in range(1, 7):
                    self.pybullet_client.resetJointState(self.dummy_robot, i, pre_grasp2grasp_path[0][i-1])

                # 规划从 Pre-grasp 抬升到一个中间安全点
                ee_pos = self.pybullet_client.getLinkState(self.dummy_robot, 6)[0]
                intermediate_ee_pos = [ee_pos[0], ee_pos[1], 0.4]
                intermediate_ee_quat = self.initial_ee_quat
                intermediate_joint_positions = self.pybullet_client.calculateInverseKinematics(self.dummy_robot, 6, intermediate_ee_pos, intermediate_ee_quat, maxNumIterations=100000, residualThreshold=1e-10)

                
                #compute the path from the current joint positions to the target joint positions
                path = plan_joint_motion(self.dummy_robot, ik_joints, intermediate_joint_positions, obstacles=[self.plane, self.urdf_object_list[-1]], self_collisions=False)

                # 规划从中间安全点到目标丢下点
                if path is not None :
                    #reset the joint positions to the initial joint positions
                    for i in range(1, 7):
                        self.pybullet_client.resetJointState(self.dummy_robot, i, path[-1][i-1])

                    all_paths.append(path)
                
                #now plan the path from intermediate to drop location
                path = plan_joint_motion(self.dummy_robot, ik_joints, self.drop_ee_joint, obstacles=[self.plane, self.urdf_object_list[-1]], self_collisions=False)

                #set the joints to the last joint positions of path
                if path is not None :
                    #reset the joint positions to the initial joint positions
                    for i in range(1, 7):
                        self.pybullet_client.resetJointState(self.dummy_robot, i, path[-1][i-1])

                    all_paths.append(path)

                    if skip_recording_first:
                        for i in range(1, 7):
                            self.pybullet_client.resetJointState(self.dummy_robot, i, initial_joint_positions[i-1])


            for i in range(100):
                self.pybullet_client.stepSimulation()
                # time.sleep(1/240)
                self.move_gripper(0.0)
                for k in range(1, 7):
                    self.pybullet_client.resetJointState(self.dummy_robot, k, initial_joint_positions[k-1]*joint_signs[k-1])

            # 如果没有成功生成所有 5 段路径，丢弃并重试
            if len(all_paths) !=5:
                #delete the trajectory folder
                import shutil
                shutil.rmtree(self.path + str(self.trajectory_count).zfill(3))
                continue

            # 4. 执行规划好的轨迹并采样记录 (follow_trajectory 内部包含了把数据写入 .pkl 的逻辑)
            for k in range(1):

                #go to first object
                self.follow_trajectory(all_paths[4*k + 0], 0, gripper_velocity=0.2, skip_recording_first=1, threshold=0.001)

                self.follow_trajectory(all_paths[4*k + 1], 0, skip_recording_first=1, threshold=0.001)


                # 闭合夹爪进行抓取
                for i in range(320):
                    for _ in range(10):
                        self.move_gripper(0.085)
                    self.pybullet_client.stepSimulation()

                    self.current_gripper_action = 1
                    observations = self.get_observations()
                    #save the observations in the correct format zfill(5)

                    #set the joint positions to the all_paths[4*k + 1][-1]
                    for j in range(1, 7):
                        self.pybullet_client.setJointMotorControl2(self.dummy_robot, j, p.POSITION_CONTROL, targetPosition=all_paths[4*k + 1][-1][j-1], force=250)
                    # if i%40 == 0 and not 1:
                    #     self.trajectory_length += 1
                    #     with open(self.path + str(self.trajectory_count).zfill(3) + '/' + str(self.trajectory_length).zfill(5) + '.pkl', 'wb') as f:
                    #         pickle.dump(observations, f)

                # 按顺序走完剩下的移动、投递路径
                self.follow_trajectory(all_paths[4*k + 2], 1, skip_recording_first=1)

                # go to intermediate
                self.follow_trajectory(all_paths[4*k + 3], 1, skip_recording_first=skip_recording_first)

                # go to drop location
                self.follow_trajectory(all_paths[4*k + 4], 1, skip_recording_first=skip_recording_first)

                # go to drop location
                self.follow_trajectory([all_paths[4*k + 4][-1]], 1, skip_recording_first=skip_recording_first, threshold=0.0001)
                self.follow_trajectory([all_paths[4*k + 4][-1]], 1, skip_recording_first=skip_recording_first, threshold=0.0001)
                self.follow_trajectory([all_paths[4*k + 4][-1]], 1, skip_recording_first=skip_recording_first, threshold=0.0001)


                # 释放物体
                for i in range(160):
                    self.move_gripper(0)
                    self.pybullet_client.stepSimulation()

                    self.current_gripper_action = 0
                    observations = self.get_observations()
                    # ====== 关键点：将动作帧数据保存为 .pkl 文件 ======
                    if i%20 == 0 and not skip_recording_first:
                        self.trajectory_length += 1
                        with open(self.path + str(self.trajectory_count).zfill(3) + '/' + str(self.trajectory_length).zfill(5) + '.pkl', 'wb') as f:
                            pickle.dump(observations, f)


                if skip_recording_first:
                    for i in range(100):
                        self.pybullet_client.stepSimulation()
                        # time.sleep(1/240)
                        self.move_gripper(0.0)
                        for k in range(1, 7):
                            self.pybullet_client.resetJointState(self.dummy_robot, k, initial_joint_positions[k-1]*joint_signs[k-1])
                    

                skip_recording_first = 0

            # 回退到原点
            path = [np.array(self.drop_ee_joint[:6]) *0.1*(10-i) + np.array(initial_joint_state[:6])*0.1*(i) for i in range(1, 11)]
            
            self.follow_trajectory(path, 0)

            path = [initial_joint_state for _ in range(5)]
            self.follow_trajectory(path, 0)


            # 5. 轨迹质量验证：检查放置后的物体位置是否正确。如果不符合要求，删除整个文件夹
            #check the mse of xy position of the objects with the drop location
            correct_trajectory = True
            for i in range(len(self.urdf_object_list)-1):
                object_pos, _ = self.pybullet_client.getBasePositionAndOrientation(self.urdf_object_list[i])
                mse = (object_pos[0] - self.drop_ee_pos[0])**2 + (object_pos[1] - self.drop_ee_pos[1])**2

                if mse > 0.002:
                    print('object not placed correctly')
                    correct_trajectory = False
                    
                    #delete the trajectory folder
                    import shutil
                    shutil.rmtree(self.path + str(self.trajectory_count).zfill(3))
                    break
            
            # 记录成功生成的轨迹数量
            if correct_trajectory:
                self.trajectory_count += 1

                if self.trajectory_count > 500:
                    exit()
                     
           

    def stop(self) -> None:
        self._zmq_server_thread.join()

    def __del__(self) -> None: 
        self.stop()


    def __parse_joint_info__(self):
        """解析 PyBullet 机器人模型的关节信息"""
        numJoints = p.getNumJoints(self.dummy_robot)
        jointInfo = namedtuple('jointInfo', 
            ['id','name','type','damping','friction','lowerLimit','upperLimit','maxForce','maxVelocity','controllable'])
        self.joints = []
        self.controllable_joints = []
        for i in range(numJoints):
            info = p.getJointInfo(self.dummy_robot, i)
            jointID = info[0]
            jointName = info[1].decode("utf-8")
            jointType = info[2]  # JOINT_REVOLUTE, JOINT_PRISMATIC, JOINT_SPHERICAL, JOINT_PLANAR, JOINT_FIXED
            jointDamping = info[6]
            jointFriction = info[7]
            jointLowerLimit = info[8]
            jointUpperLimit = info[9]
            jointMaxForce = info[10]
            jointMaxVelocity = info[11]
            controllable = (jointType != p.JOINT_FIXED)
            if controllable:
                self.controllable_joints.append(jointID)
                self.pybullet_client.setJointMotorControl2(self.dummy_robot, jointID, self.pybullet_client.VELOCITY_CONTROL, targetVelocity=0, force=0)
            info = jointInfo(jointID,jointName,jointType,jointDamping,jointFriction,jointLowerLimit,
                            jointUpperLimit,jointMaxForce,jointMaxVelocity,controllable)
            self.joints.append(info)


    def setup_gripper(self):
        """设置平行夹爪的联动关系 (Mimic Joints)。因为URDF通常只驱动一侧手指，需要约束另一侧跟随"""
        self.__parse_joint_info__()
        self.gripper_range = [0, 0.085]
        
        mimic_parent_name = 'finger_joint'
        mimic_children_names = {'right_outer_knuckle_joint': 1,
                                'left_inner_knuckle_joint': 1,
                                'right_inner_knuckle_joint': 1,
                                'left_inner_finger_joint': -1,
                                'right_inner_finger_joint': -1}
        # self.__setup_mimic_joints__(mimic_parent_name, mimic_children_names)

        self.mimic_parent_id = [joint.id for joint in self.joints if joint.name == mimic_parent_name][0]
        self.mimic_child_multiplier = {joint.id: mimic_children_names[joint.name] for joint in self.joints if joint.name in mimic_children_names}

        for joint_id, multiplier in self.mimic_child_multiplier.items():
            c = self.pybullet_client.createConstraint(self.dummy_robot, self.mimic_parent_id,
                                   self.dummy_robot, joint_id,
                                   jointType=self.pybullet_client.JOINT_GEAR,
                                   jointAxis=[0, 1, 0],
                                   parentFramePosition=[0, 0, 0],
                                   childFramePosition=[0, 0, 0])
            self.pybullet_client.changeConstraint(c, gearRatio=-multiplier, maxForce=50, erp=1)  # Note: the mysterious `erp` is of EXTREME importance

    def get_link_pose(self, body, link):
        result = self.pybullet_client.getLinkState(body, link)
        return result[4], result[5]
    
    def move_gripper(self, open_length, velocity=2):
        # open_length = np.clip(open_length, *self.gripper_range)
        open_angle = 0.715 - math.asin((open_length - 0.010) / 0.1143)  # angle calculation
        # Control the mimic gripper joint(s)
        p.setJointMotorControl2(self.dummy_robot, self.mimic_parent_id, self.pybullet_client.POSITION_CONTROL, targetPosition=open_angle,
                                force=self.joints[self.mimic_parent_id].maxForce, maxVelocity=velocity)


    def get_current_gripper_state(self):
        return self.pybullet_client.getJointState(self.dummy_robot, self.mimic_parent_id)[0]
    
    def get_camera_image_from_end_effector(self):
        """如果需要在仿真中获得腕部相机的图像，使用此方法"""
        # 1. 设置相机基本光学参数
        cam_fov = 90      # 视野范围（Field of View），90度属于比较广角的镜头
        near_plane = 0.01 # 相机能看清的最近距离
        far_plane = 100   # 相机能看清的最远距离（100米）

        # 2. 找到相机的安装位置（找夹爪的坐标）
        end_effector_state = self.pybullet_client.getLinkState(self.dummy_robot, 8)
        end_effector_pos = end_effector_state[4]  # 提取位置 (X,Y,Z)
        end_effector_orn = end_effector_state[5]  # 提取姿态四元数

        # 3. 将四元数转为旋转矩阵（为了方便做几何向量计算）
        rot_matrix = self.pybullet_client.getMatrixFromQuaternion(end_effector_orn)
        rot_matrix = np.array(rot_matrix).reshape(3, 3)

        # 4. 计算相机镜头的【绝对坐标】
        # 假设相机镜头在夹爪前方 0.1米（10厘米）的位置 (局部坐标 [0,0,0.1])
        camera_position = np.array([0, 0, 0.1])  # Adjust as needed
        # 局部坐标 乘上 旋转矩阵，再加上 夹爪中心坐标 = 相机镜头在世界里的绝对坐标
        camera_position_world = end_effector_pos + rot_matrix.dot(camera_position)

        # 5. 计算相机镜头的【看向哪里】（目标焦点）
        # 假设相机正直直地看着前方 1米 处 (局部坐标 [0,0,1])
        camera_target_position = np.array([0, 0, 1])  # Adjust as needed
        # 同样转换到世界绝对坐标
        camera_target_position_world = end_effector_pos + rot_matrix.dot(camera_target_position)

        # 6. 生成视图矩阵（View Matrix）和 投影矩阵（Projection Matrix）
        view_matrix = self.pybullet_client.computeViewMatrix(camera_position_world, camera_target_position_world, [0, 0, 1])
        projection_matrix = self.pybullet_client.computeProjectionMatrixFOV(cam_fov, 1.0, near_plane, far_plane)

        # Get the camera image
        width, height, rgb_img, depth_img, seg_img = self.pybullet_client.getCameraImage(320, 240, view_matrix, projection_matrix, flags=self.pybullet_client.ER_NO_SEGMENTATION_MASK)

        return rgb_img


    def pre_grasp_to_grasp(self, transformation_matrix):
        """计算末端执行器如何从 '预抓取位置' 沿着逼近向量平滑移动到 '抓取位置'"""
        #get the end effector position and orientation according to self.apple_grasp_pose
        ee_transformation =  transformation_matrix 

        #get approach vector
        approach_vector = ee_transformation[:3, :3][:, 1] / np.linalg.norm(ee_transformation[:3, :3][:, 1])

        #check the angle of the approach vector with the -ve z axis
        angle = np.arccos(np.dot(approach_vector, np.array([0, 0, -1])))
        # if angle > 0.1 or angle < -0.1:
        #     print('angle is greater than 0.1')
        #     return None, None
        
        # #check the angle of the approach vector with the y axis
        # angle = np.arccos(np.dot(approach_vector, np.array([0, 1, 0])))
        # if np.abs(angle - np.pi/2) > 0.1:
        #     print('angle is greater than 0.1')
        #     return None, None
        
        #check the angle of the approach vector with the x axis
        angle = np.arccos(np.dot(approach_vector, np.array([1, 0, 0])))
        print(angle)

        #get the pre-grasp position
        pre_grasp_pos = ee_transformation[:3, 3] - 0.1 * approach_vector

        #pre-grasp transformation
        pre_grasp_transformation = np.eye(4)
        pre_grasp_transformation[:3, 3] = pre_grasp_pos
        pre_grasp_transformation[:3, :3] = ee_transformation[:3, :3]

        #get joint positions going from pre-grasp to grasp
        path = []
        for i in range(12):
            ee_pos = pre_grasp_pos + 0.01 * i * approach_vector
            ee_quat = self.pybullet_client.getQuaternionFromEuler(rotation_matrix_to_euler_angles(ee_transformation[:3, :3]))
            joint_positions = self.pybullet_client.calculateInverseKinematics(self.dummy_robot, 6, ee_pos, ee_quat, maxNumIterations=100000, residualThreshold=1e-10)
            path.append(joint_positions)

        return path, pre_grasp_transformation
    

    def follow_trajectory(self, path, gripper_pos, use_current_iters=True, gripper_velocity=2, skip_recording_first=0, threshold=1e-2):
        """
        核心控制与采样函数：给定规划好的路径，逐步控制机械臂运动过去。
        同时，如果是有效操作周期，则调用 get_observations() 提取数据并以 .pkl 形式保存。
        """
        k = 0
        loop_iters = 0
        current_iters = 0 
        while k < len(path):
            error = 0

            # 驱动关节向目标点运动
            for j in range(1, 7):
                self.pybullet_client.setJointMotorControl2(self.dummy_robot, j, p.POSITION_CONTROL, targetPosition=path[k][j-1], force=250, maxVelocity=0.2)
            
            #get current joint positions
            joint_states = []
            for i in range(1, 7):
                joint_states.append(self.pybullet_client.getJointState(self.dummy_robot, i)[0])
            
            # 误差判断
            error = np.linalg.norm(np.array(joint_states) - path[k][:6])

            self.move_gripper((1-gripper_pos)*0.084, velocity=gripper_velocity)

            # 当关节达到目标后跳入下一段
            if error < threshold:
                k += 1
                current_iters = 0

                # if not skip_recording_first:
                #     self.trajectory_length += 1
                #     #get observations
                #     observations = self.get_observations()
                #     #save the observations with trajectory length as pickle file in format 0000x.pkl
                #     with open(self.path + str(self.trajectory_count).zfill(3) + '/' + str(self.trajectory_length).zfill(5) + '.pkl', 'wb') as f:
                #         pickle.dump(observations, f)

            current_iters += 1

            if use_current_iters:
                if current_iters > 400:
                    k += 1
                    current_iters = 0


            self.current_gripper_action = gripper_pos
            # ====== 核心点：按照频率持续将当前帧保存到磁盘 ======
            if loop_iters % 50 == 0 and not skip_recording_first:
                self.trajectory_length += 1
                # 获取状态数据 (包含关节角度、物体真实位置等)
                observations = self.get_observations()
                # 序列化保存为 0000x.pkl
                with open(self.path + str(self.trajectory_count).zfill(3) + '/' + str(self.trajectory_length).zfill(5) + '.pkl', 'wb') as f:
                    pickle.dump(observations, f)

            

            if loop_iters>10000:
                break

            # time.sleep(1/240)

            self.pybullet_client.stepSimulation()

            loop_iters += 1


        if not skip_recording_first:

            self.trajectory_length += 1
            #get observations
            observations = self.get_observations()
            #save the observations with trajectory length as pickle file in format 0000x.pkl
            with open(self.path + str(self.trajectory_count).zfill(3) + '/' + str(self.trajectory_length).zfill(5) + '.pkl', 'wb') as f:
                pickle.dump(observations, f)
        
# 引入含有高斯渲染魔法的父类
from splatsim.robots.sim_robot_pybullet_base import PybulletRobotServerBase
import time
import numpy as np

# 只要命名为 PybulletRobotServer，launch_nodes.py 启动时就会自动调用它！
class PybulletRobotServer(PybulletRobotServerBase):
    ENV_CONFIG_NAME = "assembly_splat"
    
    # 严格对齐你之前的积木设定，父类会自动去加载它们的高斯模型！
    ENV_CONFIG = {
        "objects": [
            {
                "object_name": "greenblock",
                "splat_object_name": "greenblock",
                "grasp_config": []
            },
            {
                "object_name": "redblock",
                "splat_object_name": "redblock",
                "grasp_config": []
            }
        ]
    }
    
    def __init__(self, **kwargs):
        kwargs['serve_mode'] = self.SERVE_MODES.INTERACTIVE
        # 👇 新增这一行：强行指定基座相机使用第 3 号相机的视角（即右前方视角）
        kwargs['cam_i'] = 3
        super().__init__(**kwargs)
        
    def serve_loop(self) -> None:
        # 交互模式下，只需要默默步进物理引擎
        self.pybullet_client.stepSimulation()
        time.sleep(1 / 240)
        
    def command_joint_state(self, joint_state: np.ndarray) -> None:
        # 【核心修正】：为了轨迹回放不卡顿，我们使用瞬移（reset），而不是施加力矩
        for i in range(1, self.num_dofs()):
            self.pybullet_client.resetJointState(
                self.dummy_robot, i, joint_state[i - 1]
            )
        
        # 瞬移夹爪
        if self.use_gripper:
            import math
            open_length = (1 - joint_state[-1]) * 0.085
            open_angle = 0.715 - math.asin((open_length - 0.010) / 0.1143)
            self.pybullet_client.resetJointState(
                self.dummy_robot, self.mimic_parent_id, open_angle
            )
            self.current_gripper_action = joint_state[-1]