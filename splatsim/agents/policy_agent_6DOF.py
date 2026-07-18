import os
import sys
import time
sys.path.append('/data/fengmj/diffusion_policy')

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import dill
import hydra
import cv2
import copy
import pybullet as p

from splatsim.agents.agent import Agent
from splatsim.robots.dynamixel import DynamixelRobot
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.policy.base_image_policy import BaseImagePolicy

# ==========================================
# 硬件配置类：保持原样
# ==========================================
@dataclass
class DynamixelRobotConfig:
    joint_ids: Sequence[int]
    joint_offsets: Sequence[float]
    joint_signs: Sequence[int]
    gripper_config: Tuple[int, int, int]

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

# 针对实验室中不同型号机械臂的预设硬件参数字典
PORT_CONFIG_MAP: Dict[str, DynamixelRobotConfig] = {
    "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT3M9NVB-if00-port0": DynamixelRobotConfig(
        joint_ids=(1, 2, 3, 4, 5, 6, 7),
        joint_offsets=(
            3 * np.pi / 2, 2 * np.pi / 2, 1 * np.pi / 2, 4 * np.pi / 2,
            -2 * np.pi / 2 + 2 * np.pi, 3 * np.pi / 2, 4 * np.pi / 2,
        ),
        joint_signs=(1, -1, 1, 1, 1, -1, 1),
        gripper_config=(8, 195, 152),
    ),
    # 省略了其他机械臂配置，保证核心逻辑干净
}


class DiffusionAgent(Agent):
    def __init__(
        self,
        port: str,
        dynamixel_config: Optional[DynamixelRobotConfig] = None,
        start_joints: Optional[np.ndarray] = None,
    ):
        print('⏳ Loading Cartesian-Space Diffusion Policy...')

        # 1. 指向你最新训练好的 checkpoint
        ckpt_path = '/data/fengmj/diffusion_policy/data/outputs/2026.04.09/19.13.52_train_diffusion_unet_image_apple_pick_splatsim/checkpoints/epoch=0600-val_loss=0.002692.ckpt'

        # 2. 解析 checkpoint，恢复模型架构并加载权重
        payload = torch.load(open(ckpt_path, 'rb'), pickle_module=dill)
        cfg = payload['cfg']
        cls = hydra.utils.get_class(cfg._target_)
        workspace = cls(cfg)
        workspace: BaseWorkspace
        workspace.load_payload(payload, exclude_keys=None, include_keys=None)

        if 'diffusion' in cfg.name:
            self.policy: BaseImagePolicy = workspace.model
            if cfg.training.use_ema:
                self.policy = workspace.ema_model

            device = torch.device('cuda:0')
            self.policy.eval().to(device)


            # 当前训练配置应为：
            #   num_inference_steps = 100
            #   n_action_steps = 8
            print(
                f"Policy config: horizon={self.policy.horizon}, "
                f"n_obs_steps={self.policy.n_obs_steps}, "
                f"n_action_steps={self.policy.n_action_steps}, "
                f"num_inference_steps={self.policy.num_inference_steps}"
            )

            assert self.policy.n_action_steps == cfg.n_action_steps, (
                self.policy.n_action_steps,
                cfg.n_action_steps,
            )
        # ---------------------------------------------------------
        # 4. 原汁原味恢复：静默 PyBullet 影子机器人进行 FK/IK 计算
        # ---------------------------------------------------------
        p.connect(p.DIRECT)
        self.dummy_robot = p.loadURDF("/data/fengmj/SplatSim/splatsim/robot_definitions/urdf/sisbot.urdf", useFixedBase=True)
        # 保持原作者的基础坐标系偏差！不要改变！
        p.resetBasePositionAndOrientation(self.dummy_robot, [0, 0, -0.1], [0, 0, 0, 1])
        
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(1/240)
        
        initial_joint_state = [0, -1.57, 1.57, -1.57, -1.57, 0]
        self.initial_joint_state = initial_joint_state
        joint_signs = [1, 1, 1, 1, 1, 1]
        for i in range(1, 7):
            p.resetJointState(self.dummy_robot, i, initial_joint_state[i-1]*joint_signs[i-1])

        ee_pos, ee_quat = p.getLinkState(self.dummy_robot, 6)[0], p.getLinkState(self.dummy_robot, 6)[1]
        self.correct_ee_quat = ee_quat

        self.cur_index = -1
        self.cur_joint_list = None

        self.last_image_obs = None
        self.last_image_obs_1 = None
        self.last_state_obs = None

        self.policy.reset()
        print('✅ Policy Loaded Successfully!')
        self.cur_total_steps = 0

        self.grasp_latched = False
        self.grasp_latched_step = None
        self.policy_control_step = 0


    def act(self, obs_dict: Dict[str, np.ndarray]) -> np.ndarray:
        # =========================================================
        # 步骤 1：正向运动学 (FK) 同步 (严格恢复原版计算)
        # =========================================================
        # 强制使用 dummy_robot 重算，保证后续 IK 和它绝对在一个坐标系下
        for i in range(1, 7):
            p.resetJointState(self.dummy_robot, i, obs_dict['joint_positions'][i-1])
            
        ee_pos, ee_quat = p.getLinkState(self.dummy_robot, 6)[0], p.getLinkState(self.dummy_robot, 6)[1]
        ee_euler = p.getEulerFromQuaternion(ee_quat)
        
        obs_dict['state'] = np.array([ee_pos[0], ee_pos[1], ee_pos[2], ee_euler[0], ee_euler[1], ee_euler[2], obs_dict['gripper_position'][0]])

        # =========================================================
        # 步骤 2：强壮的图像预处理 (保持原有的维度转换逻辑)
        # =========================================================
        wrist_raw = obs_dict.get('wrist_rgb', None)
        try:
            wrist_img = wrist_raw.detach().cpu().numpy() if hasattr(wrist_raw, 'cpu') else np.array(wrist_raw)
            if wrist_img.dtype in [np.float32, np.float64] and wrist_img.max() <= 1.0: wrist_img = (wrist_img * 255).astype(np.uint8)
            else: wrist_img = wrist_img.astype(np.uint8)
            if len(wrist_img.shape) == 3 and wrist_img.shape[0] in [3, 4]: wrist_img = wrist_img.transpose(1, 2, 0)
            if len(wrist_img.shape) == 3 and wrist_img.shape[2] == 4: wrist_img = wrist_img[:, :, :3]
            img_resized = cv2.resize(wrist_img, (320, 240))
        except Exception as exc:
            raise RuntimeError(
                f"Failed to preprocess wrist_rgb: "
                f"type={type(wrist_raw)}, "
                f"shape={getattr(wrist_raw, 'shape', None)}"
            ) from exc

        image = torch.from_numpy(np.expand_dims(np.expand_dims(img_resized.transpose(2, 0, 1), axis=0), axis=0)).float() / 255.0

        base_raw = obs_dict.get('base_rgb', None)
        try:
            base_img = base_raw.detach().cpu().numpy() if hasattr(base_raw, 'cpu') else np.array(base_raw)
            if base_img.dtype in [np.float32, np.float64] and base_img.max() <= 1.0: base_img = (base_img * 255).astype(np.uint8)
            else: base_img = base_img.astype(np.uint8)
            if len(base_img.shape) == 3 and base_img.shape[0] in [3, 4]: base_img = base_img.transpose(1, 2, 0)
            if len(base_img.shape) == 3 and base_img.shape[2] == 4: base_img = base_img[:, :, :3]
            img_resized_2 = cv2.resize(base_img, (320, 240))
        except Exception as exc:
            raise RuntimeError(
                f"Failed to preprocess base_rgb: "
                f"type={type(base_raw)}, "
                f"shape={getattr(base_raw, 'shape', None)}"
            ) from exc
        image_2 = torch.from_numpy(np.expand_dims(np.expand_dims(img_resized_2.transpose(2, 0, 1), axis=0), axis=0)).float() / 255.0

        # =========================================================
        # 步骤 3：构建历史观测队列
        # =========================================================
        if self.last_image_obs is None:
            self.last_image_obs = image
            self.last_image_obs_1 = image_2
            self.last_state_obs = torch.from_numpy(obs_dict['state'].reshape(1, 1, 7)).float()

        cur_state_obs = torch.from_numpy(obs_dict['state'].reshape(1, 1, 7)).float()

        image_out = torch.cat((self.last_image_obs, image), dim=1)
        image_out_1 = torch.cat((self.last_image_obs_1, image_2), dim=1)
        state_out = torch.cat((self.last_state_obs, cur_state_obs), dim=1)

        # =========================================================
        # 步骤 4：运行大模型生成后续动作序列
        # =========================================================
        if self.cur_index == -1 or self.cur_joint_list is None:
            obs_dict_1 = {
                'wrist_image': image_out.to(self.policy.device),
                'base_image':  image_out_1.to(self.policy.device),
                'state':       state_out.to(self.policy.device)
            }
            inference_start = time.perf_counter()

            with torch.no_grad():
                result = self.policy.predict_action(obs_dict_1)

            inference_seconds = time.perf_counter() - inference_start
            
            action_chunk = result["action"][0].detach().cpu().numpy()

            chunk_xyz_steps = np.linalg.norm(
                np.diff(action_chunk[:, :3], axis=0),
                axis=1,
            )

            chunk_rot_steps = np.linalg.norm(
                np.diff(action_chunk[:, 3:6], axis=0),
                axis=1,
            )

            current_state = obs_dict["state"]

            print(
                "new action chunk:",
                action_chunk.shape,
                "inference_seconds=",
                round(inference_seconds, 4),
                "first_xyz_error=",
                float(np.linalg.norm(
                    action_chunk[0, :3] - current_state[:3]
                )),
                "xyz_step_mean/max=",
                float(chunk_xyz_steps.mean()),
                float(chunk_xyz_steps.max()),
                "rot_step_mean/max=",
                float(chunk_rot_steps.mean()),
                float(chunk_rot_steps.max()),
                "first=",
                np.round(action_chunk[0], 4),
                "last=",
                np.round(action_chunk[-1], 4),
            )

            if action_chunk.ndim != 2 or action_chunk.shape[1] != 7:
                raise RuntimeError(
                    f"Expected action chunk [T, 7], got {action_chunk.shape}"
                )

            if action_chunk.shape[0] != self.policy.n_action_steps:
                raise RuntimeError(
                    f"Expected {self.policy.n_action_steps} actions, "
                    f"got {action_chunk.shape[0]}"
                )

            if not np.isfinite(action_chunk).all():
                raise RuntimeError("Policy produced NaN or Inf actions")

            self.cur_index = 0
            self.cur_joint_list = action_chunk.copy()

            print(
                "new action chunk:",
                self.cur_joint_list.shape,
                "first:", np.round(self.cur_joint_list[0], 4),
                "last:", np.round(self.cur_joint_list[-1], 4),
            )
                

        # =========================================================
        # 步骤 5：逆向运动学 (IK) 解算
        # =========================================================
        action_pred = self.cur_joint_list[self.cur_index].copy()
        model_gripper = float(action_pred[-1])

        self.policy_control_step += 1

        current_ee_position = np.asarray(
            obs_dict["state"][:3],
            dtype=np.float64,
        )

        # No object ground-truth position is available in RobotEnv.
        # Use the demonstrated grasp-height stage:
        # gripper 0 = open, gripper 1 = close.
        if not self.grasp_latched:
            action_pred[-1] = 0.0

            if current_ee_position[2] < 0.275:
                self.grasp_latched = True
                self.grasp_latched_step = (
                    self.policy_control_step
                )

                print(
                    "GRASP LATCHED:",
                    "step=", self.policy_control_step,
                    "ee_z=",
                    round(
                        float(current_ee_position[2]),
                        4,
                    ),
                    "model_gripper=",
                    round(model_gripper, 4),
                )

        if self.grasp_latched:
            action_pred[-1] = 1.0

        min_ee_z = 0.215

        if action_pred[2] < min_ee_z:
            action_pred[2] = min_ee_z

        ee_pose = [action_pred[0], action_pred[1], action_pred[2]] 
        ee_quat = p.getQuaternionFromEuler(action_pred[3:6])

        current_joints = np.asarray(
            obs_dict["joint_positions"][:6],
            dtype=np.float64,
        )

        # 让 IK 优先选择当前关节附近的解，避免在不同 IK 分支间跳转。
        ik_window = np.pi / 2

        ik_solution = p.calculateInverseKinematics(
            self.dummy_robot,
            6,
            ee_pose,
            ee_quat,
            residualThreshold=1e-5,
            maxNumIterations=1000,
            lowerLimits=(current_joints - ik_window).tolist(),
            upperLimits=(current_joints + ik_window).tolist(),
            jointRanges=([2 * ik_window] * 6),
            restPoses=current_joints.tolist(),
        )

        ik_solution = np.asarray(ik_solution[:6], dtype=np.float64)

        # 将周期性关节角转换为离当前关节最近的等价表示。
        raw_joint_delta = (
            ik_solution
            - current_joints
            + np.pi
        ) % (2 * np.pi) - np.pi

        max_joint_delta = 0.08

        joint_delta = np.clip(
            raw_joint_delta,
            -max_joint_delta,
            max_joint_delta,
        )

        dummy_joint_pos = current_joints + joint_delta

        print(
            "IK debug:",
            "action_index=", self.cur_index,
            "cart_delta=",
            round(float(np.linalg.norm(
                action_pred[:3] - obs_dict["state"][:3]
            )), 4),
            "raw_joint_norm=",
            round(float(np.linalg.norm(raw_joint_delta)), 4),
            "raw_joint_delta=",
            np.round(raw_joint_delta, 4),
            "command_delta=",
            np.round(joint_delta, 4),
        )
        
        for i in range(1, 7):
            p.resetJointState(self.dummy_robot, i, dummy_joint_pos[i-1])

        # =========================================================
        # 步骤 6：带超时的执行判定 (彻底解决停机问题)
        # =====self.cur_index = 0====================================================
        joint_diff = np.array(dummy_joint_pos)[:6] - np.array(obs_dict['joint_positions'])[:6]
        self.cur_total_steps += 1
        
        print(
            "GRASP DEBUG:",
            "step=", self.policy_control_step,
            "ee_z=",
            round(
                float(current_ee_position[2]),
                4,
            ),
            "model_gripper=",
            round(model_gripper, 4),
            "command_gripper=",
            round(float(action_pred[-1]), 1),
            "latched=", self.grasp_latched,
        )

        # if np.linalg.norm(joint_diff) < 0.02 or self.cur_total_steps >= 15:
        self.cur_index += 1
        self.cur_total_steps = 0
        
        if self.cur_index >= len(self.cur_joint_list):
            self.cur_index = -1
            self.cur_joint_list = None

        joints = np.array(dummy_joint_pos)[:6]
        joints = np.append(joints, action_pred[-1])

        # 每次控制循环都保存最新 observation。
        # 下一次策略推理时使用最近两帧，而不是 chunk 中间某个不固定时刻。
        self.last_image_obs = image.clone()
        self.last_image_obs_1 = image_2.clone()
        self.last_state_obs = cur_state_obs.clone()
        return joints