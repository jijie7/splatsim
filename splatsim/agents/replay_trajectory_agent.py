# 前端：读取轨迹动作，发给后端，后端传回图片，保存2D新视角图像
import numpy as np
from typing import List
import pybullet as p
import pybullet_data
from splatsim.agents.agent import Agent
import pickle
import os
from tqdm import tqdm
from gello.env import RobotEnv
import cv2

# ==========================================
# 核心类：轨迹回放代理 
# 它继承自 Agent，在 run_env_sim.py 中像普通智能体一样被调用
# ==========================================
class ReplayTrajectoryAgent(Agent): 
    def __init__(self, traj_folder: str, env: RobotEnv, save_images: bool = False):
        self.robot = None
        # TODO does this need to be set?
        self.joint_signs = [1] * 6

        # env is using for setting the pose of recorded objects in the scene
        # 保存传入的 RobotEnv，它负责与后台 ZMQ 通信
        self.env = env

        # 默认的初始动作 (7自由度，最后一位是夹爪)
        self.last_action = np.array([0, 0, 0, 0, 0, 0, 1])  # 7-DoF

        # 之前人类专家摇操作录制好的轨迹数据文件夹路径(在folder_configs.yaml)
        self.traj_folder = traj_folder
        self.image_folder = None
        # 是否要将回放时新渲染的画面保存下来（如果为True，这就是在做数据增广！）
        self.save_images = save_images
        self.traj_index = 1
        # 读取轨迹文件夹下所有的子文件夹（每个子文件夹就是一次完整的抓取演示 episode）
        self.traj_subfolders = sorted(os.listdir(traj_folder))
        # 准备加载第一条轨迹
        self.load_next_recorded_trajectory()

    # ==========================================
    # 加载下一条完整的演示轨迹 (Episode)
    # ==========================================
    def load_next_recorded_trajectory(self):
        self.traj_index += 1
        print(f"Loading trajectory {self.traj_index + 1}/{len(self.traj_subfolders)}: {self.traj_subfolders[self.traj_index]}")
        
        # 如果开启了保存图像功能，就为当前这条轨迹创建专属的 `base` 和 `wrist` 文件夹
        if self.save_images:
            for cam_dir in ['base', 'wrist']:
                cam_folder = os.path.join(self.traj_folder, self.traj_subfolders[self.traj_index], cam_dir)
                os.makedirs(cam_folder, exist_ok=True)

                # 清空文件夹里之前可能遗留的旧图片，保证数据干净
                for filename in os.listdir(cam_folder):
                    file_path = os.path.join(cam_folder, filename)
                    if os.path.isfile(file_path):
                        os.remove(file_path)
        
        # 获取这条轨迹下所有的 .pkl 文件（每一个 .pkl 就是当时录制的一帧状态）
        file_names = os.listdir(os.path.join(self.traj_folder, self.traj_subfolders[self.traj_index]))
        file_names.sort()

        # 创建一个迭代器，方便后面一帧一帧地读取
        self.trajectory_iter = iter(file_names)

    # ==========================================
    # 读取当前轨迹的“下一帧”动作
    # ==========================================
    def next_trajectory_step(self):
        file = next(self.trajectory_iter, None)

        # 如果当前这条轨迹的所有帧都读完了，就自动加载下一条完整轨迹
        if file is None:
            if self.traj_index + 1 < len(self.traj_subfolders):
                self.load_next_recorded_trajectory()
                return self.next_trajectory_step()
            else:
                print("No more recorded trajectories.")
                return None

        # 过滤掉非 .pkl 文件
        if not file.endswith('.pkl'):
            # print(f"Skipping non-pkl file: {file}")
            return self.next_trajectory_step()
        
        # 读取这一帧的 .pkl 数据
        file_path = os.path.join(self.traj_folder, self.traj_subfolders[self.traj_index], file)
        file = open(file_path, 'rb')
        data = pickle.load(file)

        # 【提取关节指令】：一个浮点数数组（列表），通常包含 6 个机械臂关节角度和 1 个夹爪开合度（记录了人类专家当时推摇杆时，真实机械臂的姿态）。
        cur_joint = data['joint_positions'][:]
        cur_joint = cur_joint.tolist()
        # Add the world joint to the recorded joint state
        # cur_joint = [0] + cur_joint 
        cur_joint = np.array(cur_joint)

        # 【提取场景物体位姿】：字典里还有以物体名字命名的键，提取出它们对应的 [X, Y, Z] 坐标数组，以及对应的 _orientation（四元数旋转数组）。
        object_list = [object_position_key[:-len("_position")] for object_position_key in data.keys() if object_position_key.endswith("_position")]
        # gripper_position is for gello integration. Ignore this value
        if "gripper" in object_list:
            object_list.remove("gripper")
        for object_name in object_list:
            cur_object_position = np.array(data[object_name + '_position'])
            cur_object_rotation = np.array(data[object_name + '_orientation'])
            # cur_object_rotation = np.roll(cur_object_rotation, 1)

            # 【核心操作】：直接给后端的仿真器发指令，把物体“瞬移”到当年它在这一帧的位置。
            # 注意：这里强制关闭了重力 (use_gravity=False)。因为这是在“回放历史”，如果不关重力，
            # 仿真器自己算的物理下落可能会和历史轨迹发生冲突，导致物体疯狂鬼畜抖动。
            self.env._robot.set_object_pose(object_name, cur_object_position, cur_object_rotation, use_gravity=False)

        # 把这帧的关节角度返回，准备发给后端的机械臂
        return cur_joint

    # ==========================================
    # Agent 标准接口：输出动作并(可选)保存新渲染的图片
    # 此方法在 run_env_sim.py 的主循环中被不断调用
    # ==========================================
    def act(self, obs):
        # 1. 读出“剧本”里的下一步关节角度
        angles = self.next_trajectory_step()
        if angles is None:
            print("No more trajectory steps available.")
            return self.last_action
        else:
            # 2. 【数据增广核心】：如果我们开启了保存功能
            if self.save_images:
                # 遍历当前前端收到的所有摄像头画面（这些画面是后端 3DGS 刚刚根据新视角新鲜渲染出来的！）
                for image_name in [image_name for image_name in obs.keys() if image_name.endswith("_rgb") and obs[image_name] is not None]:
                    frame = obs[image_name]
                    frame = np.transpose(frame.detach().cpu().numpy(), (1, 2, 0))  # CxHxW -> HxWxC
                    frame = (frame * 255).astype(np.uint8)
                    
                    # 【新增逻辑】：智能分流。提取相机名 (base_rgb -> base, wrist_rgb -> wrist)
                    cam_dir = image_name.replace('_rgb', '')
                    target_folder = os.path.join(self.traj_folder, self.traj_subfolders[self.traj_index], cam_dir)
                    
                    # 按照 00000.png, 00001.png 的格式，把高斯渲染的图片分别存到各自的文件夹里
                    image_index = len(os.listdir(target_folder))
                    image_path = os.path.join(target_folder, f"{image_index:05d}.png")
                    
                    # 保存时把 RGB 转回 OpenCV 默认的 BGR
                    cv2.imwrite(image_path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            self.last_action = angles
            # 3. 将剧本上的动作下发，让环境执行
            return angles