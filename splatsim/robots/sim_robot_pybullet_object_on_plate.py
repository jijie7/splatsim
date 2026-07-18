# 后端轨迹增广：
#   【模式一】：交互模式 (连接 AI 策略部署或真人遥控，前端 run_env_sim.py，将图像传给前端)
#   【模式二】：全自动数据工厂模式 (连接带有上帝视角的纯数学算法，仅需后端)，保存.pkl轨迹文件
import time

import torch
import numpy as np
import mujoco
import mujoco.viewer
import zmq

assert mujoco.viewer is mujoco.viewer
import pybullet as p
# 引入古典机器人学的运动规划算法（用于在复杂环境中避障规划机械臂的移动路径）
from pybullet_planning import plan_joint_motion, get_movable_joints

# 引入父类！真正的高斯渲染、基础物理环境搭建都藏在这个 Base 类里
from splatsim.robots.sim_robot_pybullet_base import (
    PybulletRobotServerBase,
    TrajectoryPathSegment,
    GripperPathSegment,
    GripperState,
)
from splatsim.utils.transform_utils import rotation_matrix_to_euler_angles

# ==========================================
# 核心类：针对“抓取盘子上物体”这一类任务的物理后端
# 它继承了包含了高斯渲染能力的 PybulletRobotServerBase
# ==========================================
class ObjectOnPlatePybulletRobotServer(PybulletRobotServerBase):
    # To fill in with subclasses
    ENV_CONFIG_NAME = None
    ENV_CONFIG = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 👇 新增这一行：强行覆盖基类的设定，只收集 50 条就收工！
        self.MAX_TRAJECTORY_COUNT = 500

    # ==========================================
    # 自动轨迹规划核心：给定一个初始状态，全自动算出一整套抓取动作！
    # （这就解释了为什么不需要人类，电脑也能自动刷出几万条轨迹数据）
    # ==========================================
    def plan_given_this_state(self, initial_joint_positions):
        all_paths = []

        object = 0  # Object of interest; to be grasped

        # 1. 获取目标物体（比如苹果）在虚拟空间中的当前坐标和旋转（四元数）
        # get object position
        (object_pos, object_quat,) = self.pybullet_client.getBasePositionAndOrientation(
            self.urdf_object_list[object]
        )

        # 2. 计算机械臂夹爪(EE) 应该停在什么位置才能刚好抓住苹果
        # create transformation matrix from the object position and orientation
        object_transformation = np.eye(4)
        object_transformation[:3, :3] = np.array(
            self.pybullet_client.getMatrixFromQuaternion(object_quat)
        ).reshape(3, 3)
        object_transformation[:3, 3] = np.array(object_pos)

        # get the end effector position and orientation according to self.apple_grasp_pose
        ee_transformation = object_transformation @ self.grasp_poses[object]

        # 3. 计算“预抓取(Pre-grasp)”到“抓取(Grasp)”的一小段直线靠近路径
        # get pregrasp to grasp path
        pre_grasp2grasp_path, pregrasp_transformation = self.pre_grasp_to_grasp(
            ee_transformation
        )
        if pre_grasp2grasp_path is None:
            return []  # Failure (如果算不出来，说明姿态不好，直接放弃这条轨迹)

        # get the joint positions using the inverse kinematics
        ee_pos = pregrasp_transformation[:3, 3]
        # convert transformation matrix to euler angles
        ee_euler = rotation_matrix_to_euler_angles(ee_transformation[:3, :3])
        ee_quat = self.pybullet_client.getQuaternionFromEuler(ee_euler)

        # 4. 【运动学逆解 IK】：算出机械臂到达“预抓取位置”所需的各个电机角度
        # get the joint positions using the inverse kinematics
        joint_positions = self.pybullet_client.calculateInverseKinematics(
            self.dummy_robot,
            6,
            ee_pos,
            ee_quat,
            maxNumIterations=100000,
            residualThreshold=1e-10,
        )
        joint_positions = list(joint_positions)

        # 5. 【防碰撞运动规划】：计算从“当前位置”到“预抓取位置”的安全行驶路径
        # compute the path from the current joint positions to the target joint positions
        ik_joints = get_movable_joints(self.dummy_robot)
        ik_joint_positions = []
        path = plan_joint_motion(
            self.dummy_robot,
            ik_joints,
            joint_positions,
            obstacles=[
                self.plane,
                self.urdf_object_list[0],
                self.urdf_object_list[1],
            ],
            self_collisions=False,
        )
        if path is None:
            return []  # Failure

        # 6. 【组装动作录像带】：将一段段路程拼装成完整的轨迹
        # set the joints to the last joint positions of path
        # reset the joint positions to the initial joint positions
        # Note: Doesn't reset gripper open/close state
        for i in range(1, self.num_dofs()):
            self.pybullet_client.resetJointState(self.dummy_robot, i, path[0][i - 1])

        # 阶段 A：移动到预抓取点
        all_paths.append(
            TrajectoryPathSegment(
                path=path, gripper_pos=0, gripper_velocity=0.2, threshold=0.001
            )
        )
        # 阶段 B：手往前伸，靠近物体
        all_paths.append(
            TrajectoryPathSegment(
                path=pre_grasp2grasp_path,
                gripper_pos=0,
                gripper_velocity=0.2,
                threshold=0.001,
            )
        )
        # 阶段 C：闭合夹爪(抓住苹果)
        all_paths.append(GripperPathSegment(target_state=GripperState.CLOSE))
        # 阶段 D：原路退回，把苹果从盘子里拉出来
        all_paths.append(
            TrajectoryPathSegment(
                path=pre_grasp2grasp_path[::-1],
                gripper_pos=1,  # this is closed, unlike the GripperState enum that says 0 is closed
            )
        )

        # set the joint angle to pre_grasp2grasp_path[0]
        # Note: doesn't affect gripper open/close state
        for i in range(1, self.num_dofs()):
            self.pybullet_client.resetJointState(
                self.dummy_robot, i, pre_grasp2grasp_path[0][i - 1]
            )

        # 阶段 E：将苹果举高到半空 (Z = 0.4)
        # now plan the path from pre_grasp to intermediate position
        ee_pos = self.pybullet_client.getLinkState(self.dummy_robot, 6)[0]
        intermediate_ee_pos = [ee_pos[0], ee_pos[1], 0.4]
        intermediate_ee_quat = self.initial_ee_quat
        intermediate_joint_positions = self.pybullet_client.calculateInverseKinematics(
            self.dummy_robot,
            6,
            intermediate_ee_pos,
            intermediate_ee_quat,
            maxNumIterations=100000,
            residualThreshold=1e-10,
        )

        # compute the path from the current joint positions to the target joint positions
        path = plan_joint_motion(
            self.dummy_robot,
            ik_joints,
            intermediate_joint_positions,
            obstacles=[self.plane, self.urdf_object_list[-1]],
            self_collisions=False,
        )
        if path is None:
            return []  # Failure
        # set the joints to the last joint positions of path
        # reset the joint positions to the initial joint positions
        # Note: doesn't affect gripper open/close state
        for i in range(1, self.num_dofs()):
            self.pybullet_client.resetJointState(self.dummy_robot, i, path[-1][i - 1])

        all_paths.append(
            TrajectoryPathSegment(
                path=path,
                gripper_pos=1,
            )
        )

        # 阶段 F：把苹果移动到旁边的“丢弃区(drop location)”
        # now plan the path from intermediate to drop location
        path = plan_joint_motion(
            self.dummy_robot,
            ik_joints,
            self.drop_ee_joint,
            obstacles=[self.plane, self.urdf_object_list[-1]],
            self_collisions=False,
        )
        if path is None:
            return []  # Failure
        # set the joints to the last joint positions of path
        # reset the joint positions to the initial joint positions
        # Note: doesn't affect gripper open/close state
        for i in range(1, self.num_dofs()):
            self.pybullet_client.resetJointState(self.dummy_robot, i, path[-1][i - 1])

        all_paths.append(
            TrajectoryPathSegment(
                path=path,
                gripper_pos=1,
            )
        )

        # 阶段 G：松开夹爪 (苹果掉落)
        all_paths.append(
            GripperPathSegment(
                target_state=GripperState.OPEN,
            )
        )

        # TODO why is this here. Can it be moved outside?
        if self.skip_recording_first:
            for i in range(1, self.num_dofs()):
                self.pybullet_client.resetJointState(
                    self.dummy_robot, i, initial_joint_positions[i - 1]
                )

        # 阶段 H：机械臂归位，准备下一次抓取
        # create a path from the drop location to the initial joint positions
        path = [
            np.array(self.drop_ee_joint[:6]) * 0.1 * (10 - i)
            + np.array(self.initial_joint_state[:6]) * 0.1 * (i)
            for i in range(1, 11)
        ]
        all_paths.append(
            TrajectoryPathSegment(
                path=path,
                gripper_pos=0,
            )
        )

        path = [self.initial_joint_state for _ in range(5)]
        all_paths.append(
            TrajectoryPathSegment(
                path=path,
                gripper_pos=0,
            )
        )

        if len(all_paths) != 9:
            print("WARNING: Incorrect number of segments in the path")
            # Failure
            return []

        return all_paths

    # ==========================================
    # 🌟 核心调度循环 (由 launch_nodes.py 启动)
    # ==========================================
    def serve_loop(self) -> None:
        # To be called in the parent's serve()
        # 【模式一】：交互模式 (连接 AI 策略部署或真人遥控，前端 run_env_sim.py)
        if self.serve_mode == self.SERVE_MODES.INTERACTIVE:
            
            # ==========================================================
            # 🌟 修复：交互模式启动的第一帧，强制初始化一次苹果和盘子的位置
            # 仿照 GENERATE_DEMOS 模式，确保苹果在桌子上且在包围盒内！
            # ==========================================================
            if not getattr(self, '_scene_initialized', False):
                print("🚀 [INTERACTIVE] 正在初始化苹果和盘子的位置...")
                self.randomize_object_pose()
                self.randomize_plate_and_drop_pose()
                
                # 让苹果遵循重力掉进盘子里滚稳 (跑 2000 步结算就足够了)
                for i in range(2000):
                    self.pybullet_client.stepSimulation()
                    self.open_gripper()
                    for k in range(1, self.num_dofs()):
                        self.pybullet_client.resetJointState(
                            self.dummy_robot,
                            k,
                            self.initial_joint_state[k - 1] * self.joint_signs[k - 1],
                        )
                self._scene_initialized = True
                print("✅ 苹果位置初始化完成，可以开始评测了！")
            # ==========================================================

            self.pybullet_client.stepSimulation()
            time.sleep(1 / 240)
        # 【模式二】：全自动数据工厂模式 (连接纯数学算法，仅需后端)
        elif self.serve_mode == self.SERVE_MODES.GENERATE_DEMOS:
            # 1. 自动打乱环境：把苹果随机丢在盘子里的新位置
            # self.get_camera_image_from_end_effector()
            self.randomize_object_pose()
            self.randomize_plate_and_drop_pose()

            # 2. 等待物理引擎结算：让苹果遵循重力掉进盘子里滚稳
            # Let the simulation settle
            for i in range(10000):
                self.pybullet_client.stepSimulation()
                self.open_gripper()
                for k in range(1, self.num_dofs()):
                    self.pybullet_client.resetJointState(
                        self.dummy_robot,
                        k,
                        self.initial_joint_state[k - 1] * self.joint_signs[k - 1],
                    )
            self.pybullet_client.stepSimulation()

            initial_joint_positions = self.randomize_ee_pose()

            # 3. 呼叫上面的规划算法，自动计算抓取路线，并执行 + 录制！
            success = self.plan_execute_record_trajectory(
                initial_joint_positions, self.joint_signs
            )
            # 如果成功抓到并录完，计数器+1
            if success:
                self.trajectory_count += 1

            # 4. 如果刷够了几万条数据，就自动退出工厂模式，切回等待模式
            if self.trajectory_count > self.MAX_TRAJECTORY_COUNT:
                print(
                    f"Exiting record_demos mode because max trajectory count of {self.MAX_TRAJECTORY_COUNT} was reached in folder {self.path}"
                )
                self.set_serve_mode(self.SERVE_MODES.INTERACTIVE)
        else:
            raise ValueError(f"Unknown serve mode {self.serve_mode}. ")

# ==========================================
# 下方为具体任务的子类定义，仅负责提供物体的配置文件
# ==========================================
class AppleOnPlatePybulletRobotServer(ObjectOnPlatePybulletRobotServer):
    ENV_CONFIG_NAME = "apple_on_plate"

    ENV_CONFIG = {
        "objects": [
            {
                "object_name": "plastic_apple",
                "splat_object_name": "plastic_apple",
                "grasp_config": [PybulletRobotServerBase.GRASP_CONFIGS["apple"]],
            },
            {
                "object_name": "plate",
                "splat_object_name": "plate",
                "grasp_config": [],
            },
        ]
    }


class BananaOnPlatePybulletRobotServer(ObjectOnPlatePybulletRobotServer):
    ENV_CONFIG_NAME = "banana_on_plate"

    ENV_CONFIG = {
        "objects": [
            {
                "object_name": "plastic_banana",
                "splat_object_name": "plastic_banana",
                "grasp_config": [
                    PybulletRobotServerBase.GRASP_CONFIGS["banana1"],
                    PybulletRobotServerBase.GRASP_CONFIGS["banana2"],
                ],
            },
            {
                "object_name": "plate",
                "splat_object_name": "plate",
                "grasp_config": [],
            },
        ]
    }


class OrangeOnPlatePybulletRobotServer(ObjectOnPlatePybulletRobotServer):
    ENV_CONFIG_NAME = "orange_on_plate"

    ENV_CONFIG = {
        "objects": [
            {
                "object_name": "plastic_orange",
                "splat_object_name": "plastic_orange",
                "grasp_config": [PybulletRobotServerBase.GRASP_CONFIGS["orange"]],
            },
            {
                "object_name": "plate",
                "splat_object_name": "plate",
                "grasp_config": [],
            },
        ]
    }
