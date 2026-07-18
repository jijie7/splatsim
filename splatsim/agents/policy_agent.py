# 用训练好的扩散策略，部署到机器人上，验证成功率
import os
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from splatsim.agents.agent import Agent
from splatsim.robots.dynamixel import DynamixelRobot

import torch
import dill
import hydra
# from diffusion_policy.policy.diffusion_unet_image_policy.DiffusionUnetImagePolicy import DiffusionUnetImagePolicy
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.policy.base_image_policy import BaseImagePolicy

import pybullet as p
import cv2
import matplotlib.pyplot as plt
import copy

# ==========================================
# 硬件配置区：定义真实机械臂（例如通过 Dynamixel 舵机控制）的端口、关节偏移和夹爪配置。
# 这些主要用于直接对接底层硬件，但在这个纯预测策略的 Agent 类中，目前主要是作为配置留存。
# ==========================================
@dataclass
class DynamixelRobotConfig:
    joint_ids: Sequence[int]
    """The joint ids of GELLO (not including the gripper). Usually (1, 2, 3 ...)."""

    joint_offsets: Sequence[float]
    """The joint offsets of GELLO. There needs to be a joint offset for each joint_id and should be a multiple of pi/2."""

    joint_signs: Sequence[int]
    """The joint signs of GELLO. There needs to be a joint sign for each joint_id and should be either 1 or -1.

    This will be different for each arm design. Refernce the examples below for the correct signs for your robot.
    """

    gripper_config: Tuple[int, int, int]
    """The gripper config of GELLO. This is a tuple of (gripper_joint_id, degrees in open_position, degrees in closed_position)."""

    def __post_init__(self):
        assert len(self.joint_ids) == len(self.joint_offsets)
        assert len(self.joint_ids) == len(self.joint_signs)

    def make_robot(
        self, port: str = "/dev/ttyUSB1", start_joints: Optional[np.ndarray] = None
    ) -> DynamixelRobot:
        return DynamixelRobot(
            joint_ids=self.joint_ids,
            joint_offsets=list(self.joint_offsets),
            real=True,
            joint_signs=list(self.joint_signs),
            port=port,
            gripper_config=self.gripper_config,
            start_joints=start_joints,
        )


PORT_CONFIG_MAP: Dict[str, DynamixelRobotConfig] = {
    # xArm
    # "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT3M9NVB-if00-port0": DynamixelRobotConfig(
    #     joint_ids=(1, 2, 3, 4, 5, 6, 7),
    #     joint_offsets=(
    #         2 * np.pi / 2,
    #         2 * np.pi / 2,
    #         2 * np.pi / 2,
    #         2 * np.pi / 2,
    #         -1 * np.pi / 2 + 2 * np.pi,
    #         1 * np.pi / 2,
    #         1 * np.pi / 2,
    #     ),
    #     joint_signs=(1, 1, 1, 1, 1, 1, 1),
    #     gripper_config=(8, 279, 279 - 50),
    # ),
    # panda
    # "/dev/cu.usbserial-FT3M9NVB": DynamixelRobotConfig(
    "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT3M9NVB-if00-port0": DynamixelRobotConfig(
        joint_ids=(1, 2, 3, 4, 5, 6, 7),
        joint_offsets=(
            3 * np.pi / 2,
            2 * np.pi / 2,
            1 * np.pi / 2,
            4 * np.pi / 2,
            -2 * np.pi / 2 + 2 * np.pi,
            3 * np.pi / 2,
            4 * np.pi / 2,
        ),
        joint_signs=(1, -1, 1, 1, 1, -1, 1),
        gripper_config=(8, 195, 152),
    ),
    # Left UR
    "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT7WBEIA-if00-port0": DynamixelRobotConfig(
        joint_ids=(1, 2, 3, 4, 5, 6),
        joint_offsets=(
            0,
            1 * np.pi / 2 + np.pi,
            np.pi / 2 + 0 * np.pi,
            0 * np.pi + np.pi / 2,
            np.pi - 2 * np.pi / 2,
            -1 * np.pi / 2 + 2 * np.pi,
        ),
        joint_signs=(1, 1, -1, 1, 1, 1),
        gripper_config=(7, 20, -22),
    ),
    # Right UR
    "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT7WBG6A-if00-port0": DynamixelRobotConfig(
        joint_ids=(1, 2, 3, 4, 5, 6),
        joint_offsets=(
            np.pi + 0 * np.pi,
            2 * np.pi + np.pi / 2,
            2 * np.pi + np.pi / 2,
            2 * np.pi + np.pi / 2,
            1 * np.pi,
            3 * np.pi / 2,
        ),
        joint_signs=(1, 1, -1, 1, 1, 1),
        gripper_config=(7, 286, 248),
    ),
    # Custom UR
    "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT8ISNEF-if00-port0": DynamixelRobotConfig(
        joint_ids=(1, 2, 3, 4, 5, 6),
        joint_offsets=(
         3*np.pi/2, 6*np.pi/2, 4*np.pi/2, 4*np.pi/2, 1*np.pi/2, 1*np.pi/2 
        ),
        joint_signs=(1, 1, -1, 1, 1, 1),
        gripper_config=(7, 110, 68),
    ),
}

# ==========================================
# 核心策略类：封装了预训练的 Diffusion Policy
# ⚠️ 注意：此文件是专为 2D 任务（如 Push-T）设计的降维版本！
# ee_pose：末端执行器的XYZ 坐标位置
# ee_quat：末端执行器的 旋转四元数（相对于三元数，计算效率更高且没有死锁）
# correct_ee_quat：“固定/修正过的”末端四元数（夹爪垂直向下）
# ==========================================
class DiffusionAgent(Agent):
    def __init__(
        self,
        port: str,
        dynamixel_config: Optional[DynamixelRobotConfig] = None,
        start_joints: Optional[np.ndarray] = None,
    ):
        # self.policy = 
        print('Loading policy')

        # ------------------ 1. 加载模型权重 ------------------
        # 作者在本地电脑上训练好的 Diffusion Policy 模型权重文件路径
        ckpt_path = '/home/nomaan/Desktop/corl24/main/diffusion_policy/diffusion_policy/data/outputs/2024.07.16/00.55.58_train_diffusion_unet_image_real_image/checkpoints/epoch=0150-train_loss=0.009.ckpt'
        # ckpt_path = '/home/nomaan/Desktop/corl24/main/diffusion_policy/diffusion_policy/data/outputs/2024.07.17/23.07.05_train_diffusion_unet_image_real_image/checkpoints/epoch=0250-train_loss=0.007.ckpt'
        ckpt_path = '/home/nomaan/Desktop/corl24/main/diffusion_policy/diffusion_policy/data/outputs/2024.07.23/13.49.47_train_diffusion_unet_image_real_image/checkpoints/epoch=0150-train_loss=0.010.ckpt'

        ######################## Final Pusht Checkpoint ########################
        ckpt_path = '/home/nomaan/Desktop/corl24/main/diffusion_policy/diffusion_policy/data/outputs/2024.07.30/02.38.06_train_diffusion_unet_image_real_image/checkpoints/epoch=0150-train_loss=0.011.ckpt'
        ########################################################################
        
        # 使用 dill 解析加载的 PyTorch 权重文件
        payload = torch.load(open(ckpt_path, 'rb'), pickle_module=dill)
        cfg = payload['cfg']
        # 根据配置文件动态实例化模型架构
        cls = hydra.utils.get_class(cfg._target_)
        workspace = cls(cfg)
        workspace: BaseWorkspace
        workspace.load_payload(payload, exclude_keys=None, include_keys=None)

        if 'diffusion' in cfg.name:
            # diffusion model
            self.policy: BaseImagePolicy
            self.policy = workspace.model
            # 如果训练时使用了 EMA (指数移动平均)，则加载平滑后的模型权重（表现更好）
            if cfg.training.use_ema:
                self.policy = workspace.ema_model

            # 把模型推到 GPU 加速运算，并设置为 eval() 推理模式
            device = torch.device('cuda')
            self.policy.eval().to(device)

            # set inference params
            # 扩散模型的推理步数 (DDIM)。每生成一个动作预测，需要去噪 16 次
            self.policy.num_inference_steps = 16 # DDIM inference iterations
            self.policy.n_action_steps = self.policy.horizon - self.policy.n_obs_steps + 1
        
        # ------------------ 2. 运动学数学求解器初始化 ------------------
        # 注意这里是 p.connect(p.DIRECT) -> DIRECT 模式意味着没有可视化窗口，不渲染任何物理画面！
        # 它仅仅把 PyBullet 当成一个提供 FK(正运动学) 和 IK(逆运动学) 函数的底层数学库来使用。
        p.connect(p.DIRECT)
        self.dummy_robot = p.loadURDF("../gaussian-splatting/pybullet-playground/urdf/sisbot.urdf", useFixedBase=True)
        p.resetBasePositionAndOrientation(self.dummy_robot, [0, 0, -0.1], [0, 0, 0, 1])
        
        p.setGravity(0, 0, -9.81)
        # p.setRealTimeSimulation(1)
        p.setTimeStep(1/240)
        #set initial joint positions
        initial_joint_state = [0, -1.57, 1.57, -1.57, -1.57, 0]
        self.initial_joint_state = initial_joint_state
        joint_signs = [1, 1, 1, 1, 1, 1]
        for i in range(1, 7):
            p.resetJointState(self.dummy_robot, i, initial_joint_state[i-1]*joint_signs[i-1])
        # p.stepSimulation()

        # 记录默认的夹爪方向四元数。由于 PushT 是 2D 滑动任务，夹爪方向被永远定死了
        ee_pos, ee_quat = p.getLinkState(self.dummy_robot, 6)[0], p.getLinkState(self.dummy_robot, 6)[1]
        self.correct_ee_quat = ee_quat

        # ------------------ 3. 动作分块(Action Chunking)控制缓存 ------------------
        # 扩散策略不是看一帧输出一步，而是一次性输出未来 N 步的动作轨迹(Chunking)。
        # cur_index 用来记录当前执行到这批轨迹的哪一步了。
        self.cur_index = -1
        self.cur_joint_list = None

        self.last_image_obs = None
        self.last_state_obs = None

        self.policy.reset()

    # ==========================================
    # 大脑核心方法：输入当前的观测画面，输出下一步的关节动作
    # ==========================================
    def act(self, obs_dict: Dict[str, np.ndarray]) -> np.ndarray:
        '''
        obs_dict: must include "obs" key
        '''
        # -------- 前处理：通过正运动学计算当前末端执行器 (End-Effector) 的位置 --------
        # 把目前真实机器人/虚拟机器人的关节角度，塞给后台那个看不见的数学机器人
        for i in range(1, 7):
                p.resetJointState(self.dummy_robot, i, obs_dict['joint_positions'][i-1])
        # 利用 PyBullet 算出现在机械臂“夹爪”在空间中的 XYZ 坐标
        ee_pos, ee_quat = p.getLinkState(self.dummy_robot, 6)[0], p.getLinkState(self.dummy_robot, 6)[1]
        obs_dict['state'] = np.array([ee_pos[0], ee_pos[1]+0.0, ee_pos[2]])
        
        # -------- 前处理：图像缩放与加噪 --------
        #resize the image to 480x640x3 to 240x320x3
        image = cv2.resize(obs_dict['wrist_rgb'], (320, 240))

    
        plt.imsave('image.png', image) # 调试：把当前腕部相机画面存下来
        #make image sharper
        image = image.transpose(2, 0, 1)
        image = np.expand_dims(image, axis=0)
        image = np.expand_dims(image, axis=0)
        image = torch.from_numpy(image).float()/255.0
        # 【数据增强】：给输入的图像故意加上一点高斯噪声。
        # 这种微小的随机扰动能让 AI 模型对画面不那么敏感，从而更好地应对 Sim2Real 时的画面差异。
        image = image + np.random.normal(0, 0.1, image.shape)
        # exit()

        # 对基座相机执行同样的处理
        image_2 = cv2.resize(obs_dict['base_rgb'], (320, 240))
        
        plt.imsave('image_2.png', image_2)
        image_2 = image_2.transpose(2, 0, 1)
        image_2 = np.expand_dims(image_2, axis=0)
        image_2 = np.expand_dims(image_2, axis=0)
        image_2 = torch.from_numpy(image_2).float()/255.0
        image_2 = image_2 + np.random.normal(0, 0.1, image_2.shape)

        # 维护历史帧缓冲池（保存上一帧数据，若为第一帧则填入自身）
        if self.last_image_obs is None:
            self.last_image_obs = image
            self.last_image_obs_1 = image_2
            # 🔴 核心降维特征：[:2] 表示只提取 X 和 Y 两个坐标！
            # 因为这是 Push-T 任务，机器人在桌面上平移，Z 轴和旋转角度是不变的废数据。
            self.last_state_obs = obs_dict['state'][:2].reshape(1, 1, 2)
            self.last_state_obs = torch.from_numpy(self.last_state_obs).float()


        # 同样，当前帧状态也只提取前两个坐标 (X, Y)
        cur_state_obs = obs_dict['state'][:2].reshape(1, 1, 2)
        cur_state_obs = torch.from_numpy(cur_state_obs).float()

        # 拼接 T-1 (上一帧) 和 T (当前帧)，组成多帧观测输入给模型
        image_out = torch.cat(( self.last_image_obs, image,  ), dim=1)
        image_out_1 = torch.cat(( self.last_image_obs_1, image_2,  ), dim=1)
        state_out = torch.cat((  self.last_state_obs, cur_state_obs, ), dim=1)
            
        
            
        # -------- 推理阶段：让大模型进行预测 --------
        # 如果上一次预测的一大串动作已经执行完了（或者刚开机），才需要耗费算力让模型重新推测一次
        if self.cur_index == -1 or self.cur_joint_list is None:
        # if True:  
            print('new step')
            

            obs_dict_1 = {
                'camera_1' :  image_out,
                'camera_2' :  image_out_1 ,
                'robot_eef_pose': state_out
            }
            # 【AI大脑核心算法】：这里触发了基于扩散模型的降噪过程，生成未来一条完整的运动轨迹！
            result = self.policy.predict_action(obs_dict_1)
            
            # result = {
            #     'action': action,
            #     'action_pred': action_pred
            # }
            self.cur_index = 0
            self.cur_joint_list = []
            print('result:', result['action'][0].shape)
            self.cur_joint_list_1 = result['action'][0].detach().cpu().numpy()

            # 把模型预测出的一整段轨迹存入任务列表 (Chunking)
            for i in range(0, len(self.cur_joint_list_1)-8):
            # for i in range(4):
                for k in range(1):
                    # self.cur_joint_list.append(copy.deepcopy(out_1))
                    self.cur_joint_list.append(self.cur_joint_list_1[i])
                
            #reverse the order of the joints
                    
            

        if self.cur_index == len(self.cur_joint_list) -2:
            self.last_image_obs = copy.deepcopy(image)
            self.last_image_obs_1 = copy.deepcopy(image_2)
            self.last_state_obs = copy.deepcopy(cur_state_obs)
        
        # 从模型预测的未来轨迹队列中，取出当前需要执行的那一小步
        action_pred = self.cur_joint_list[self.cur_index]

        # 🔴 核心固定特征：模型输出的 action_pred 只有两个维度 (X, Y)
        # 高度 (Z 轴) 被硬编码死定在了 0.265 米，保证夹爪刚好贴着桌子滑动
        ee_pose = [action_pred[0], action_pred[1], 0.265  ]

        # ee_pose = [action_pred[0]*0.5 + obs_dict['state'][0]*0.5, action_pred[1]*0.5 + obs_dict['state'][1]*0.5, 0.095]

        # -------- 运动学逆解 (IK)：将大模型输出的空间坐标转换为给电机的关节角度 --------
        # 同样是调用隐藏在后台的纯数学 PyBullet 模型
        dummy_joint_pos = p.calculateInverseKinematics(self.dummy_robot, 6, ee_pose , self.correct_ee_quat,
            residualThreshold=0.00001, maxNumIterations=1000, 
            # 限制各个关节的求解范围，防止机械臂在计算出的动作中穿模或折断
            # lowerLimits=[self.initial_joint_state[k] - np.pi/2 for k in range(6)],
            lowerLimits=[obs_dict['joint_positions'][k] - np.pi/2 for k in range(6)],
            # upperLimits=[self.initial_joint_state[k] + np.pi/2 for k in range(6)],
            upperLimits=[obs_dict['joint_positions'][k] + np.pi/2 for k in range(6)],
            jointRanges=[12.566, 12.566, 6.282, 12.566, 12.566, 12.566],
            restPoses=[0* np.pi, -0.5* np.pi, 0.5* np.pi, -0.5* np.pi, -0.5* np.pi, 0]
            )
        
        # calculate difference between current and target joint angles
        joint_diff = np.array(dummy_joint_pos)[:6] - np.array(obs_dict['joint_positions'])[:6]
        # 当机械臂已经到达当前预测的微小目标点时，index+1，准备取出轨迹队列里的下一个动作点
        if np.linalg.norm(joint_diff) < 0.1:
            self.cur_index += 1
        
        # 如果队列执行完了，下一次调用就会重新触发 self.policy.predict_action，让大模型看着新画面再预测一段路
        if self.cur_index == len(self.cur_joint_list):
        # if True:
            self.cur_index = -1
            self.cur_joint_list = None

        joints = np.array(dummy_joint_pos)[:6]
        # joints = np.array([1.5681470689206045, -1.068216007103522, 2.1378836578411438, -2.6390424613000025, -1.5699116232851198, -0.0018527878551533776])
        # 加上夹爪的状态 (这里的 1 可能代表夹爪默认闭合或开启状态)
        joints = np.append(joints, 1)
        return joints   



if __name__ == "__main__":
    demo_agent = DiffusionAgent(port="/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT3M9NVB-if00-port0")
    obs = {
        "image": np.zeros((1, 1,  3, 240, 320)),
        "agent_pos": np.zeros((1, 4, 2)),
        # "joint_positions": np.array([0, 0, 0, 0, 0, 0, 0]),
        # "joint_velocities": np.array([0, 0, 0, 0, 0, 0, 0]),
        # "ee_pos_quat": np.zeros(7),
        # "gripper_position": np.array([0]),
    }

    action = demo_agent.act(obs)
    print('Action:', action)