# 前端：连接仿真环境的后端，初始化后端机械臂动作，拿到画面后，决定后端下一步该怎么走（人类遥控/AI大模型），再把动作指令发回给后端。
import datetime
import glob
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import tyro
import termcolor

import cv2


from splatsim.agents.agent import BimanualAgent, DummyAgent
from splatsim.agents.gello_agent import GelloAgent
from gello.data_utils.format_obs import save_frame
from gello.env import RobotEnv
from splatsim.robots.robot import PrintRobot
from gello.zmq_core.robot_node import ZMQClientRobot
from gello.zmq_core.camera_node import ZMQClientCamera

import yaml


# 辅助打印彩色终端文本的函数
def print_color(*args, color=None, attrs=(), **kwargs):
    if len(args) > 0:
        args = tuple(termcolor.colored(arg, color=color, attrs=attrs) for arg in args)
    print(*args, **kwargs)

# 默认保底值，在实际使用中，我们会在电脑终端通过输入命令行来动态覆盖这些参数
@dataclass
class Args:
    agent: str = "none"                  # 智能体类型（例如：gello, quest, spacemouse, policy等）
    robot_port: int = 6001               # 机器人ZMQ服务端口
    wrist_camera_port: int = 5000        # 腕部相机ZMQ端口
    base_camera_port: int = 5001         # 基座相机ZMQ端口
    hostname: str = "127.0.0.1"          # 后端服务器的主机地址
    robot_type: str = None               # 机器人类型 (quest 或 spacemouse 代理需要此参数)
    hz: int = 100                        # 大脑每秒钟向机械臂发送多少次指令 (下方主循环中被锁定在了50Hz)
    start_joints: Optional[Tuple[float, ...]] = None # 初始关节角度

    gello_port: Optional[str] = None     # GELLO (遥操作硬件) 的串口端口
    mock: bool = False                   # 是否使用虚拟环境 (如果为 True，系统就不会去连真实的或者仿真的机器人，只是在代码里“空跑”打印一些数据，用来测试代码有没有写错)
    use_save_interface: bool = False     # 是否启用键盘记录接口以保存数据
    data_dir: str = "~/data/bc_data"     # 行为克隆(BC)数据的保存目录
    bimanual: bool = False               # 是否为双臂机器人设置
    verbose: bool = False                # 是否打印详细日志


def main(args):
    # ==========================================
    # 1. 初始化客户端 (连接到仿真或真实后端的ZMQ节点)
    # ==========================================
    if args.mock:
        # 如果是mock模式，使用打印机器人代理（不执行实际物理动作）
        robot_client = PrintRobot(8, dont_print=False)
        camera_clients = {}
    else:
        # 初始化相机客户端 (这里被注释掉了，按需可开启以用于模仿学习数据收集)
        camera_clients = {
            # 您可以在此处选择性地添加摄像头节点，用于模仿学习
            # "wrist": ZMQClientCamera(port=args.wrist_camera_port, host=args.hostname),
            # "base": ZMQClientCamera(port=args.base_camera_port, host=args.hostname),
        }
        # 连接到机器人核心的ZMQ服务端（该服务端可能在 launch_nodes.py 中启动）
        robot_client = ZMQClientRobot(port=args.robot_port, host=args.hostname)
    # 封装为 RobotEnv，处理高层级的观察(获取图像/关节)与动作(控制机器人)的接口
    env = RobotEnv(robot_client, control_rate_hz=args.hz, camera_dict=camera_clients)

    # ==========================================
    # 2. 根据命令行参数初始化对应的 Agent（智能体）
    # ==========================================
    if args.bimanual:
        # --- 双臂机器人智能体配置 ---
        if args.agent == "gello":
            # GELLO 遥操作硬件（左右臂通过不同的USB串口区分）
            # dynamixel control box port map (to distinguish left and right gello)
            right = "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT7WBG6A-if00-port0"
            left = "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT7WBEIA-if00-port0"
            left_agent = GelloAgent(port=left)
            right_agent = GelloAgent(port=right)
            agent = BimanualAgent(left_agent, right_agent)
        elif args.agent == "quest":
            # Meta Quest VR 控制器
            from splatsim.agents.quest_agent import SingleArmQuestAgent

            left_agent = SingleArmQuestAgent(robot_type=args.robot_type, which_hand="l")
            right_agent = SingleArmQuestAgent(
                robot_type=args.robot_type, which_hand="r"
            )
            agent = BimanualAgent(left_agent, right_agent)
            # raise NotImplementedError
        elif args.agent == "spacemouse":
            # 3D 鼠标 (Spacemouse) 控制
            from splatsim.agents.spacemouse_agent import SpacemouseAgent

            left_path = "/dev/hidraw0"
            right_path = "/dev/hidraw1"
            left_agent = SpacemouseAgent(
                robot_type=args.robot_type, device_path=left_path, verbose=args.verbose
            )
            right_agent = SpacemouseAgent(
                robot_type=args.robot_type,
                device_path=right_path,
                verbose=args.verbose,
                invert_button=True,
            )
            agent = BimanualAgent(left_agent, right_agent)
        else:
            raise ValueError(f"Invalid agent name for bimanual: {args.agent}")

        # System setup specific. This reset configuration works well on our setup. If you are mounting the robot
        # differently, you need a separate reset joint configuration.
        # 双臂复位关节角度配置（如果机器人安装方式不同，需要修改这个初始配置）
        reset_joints_left = np.deg2rad([0, -90, -90, -90, 90, 0, 0])
        reset_joints_right = np.deg2rad([0, -90, 90, -90, -90, 0, 0])
        reset_joints = np.concatenate([reset_joints_left, reset_joints_right])
        curr_joints = env.get_obs()["joint_positions"]
        max_delta = (np.abs(curr_joints - reset_joints)).max()
        # 插值平滑移动到双臂的初始位置
        steps = min(int(max_delta / 0.01), 100)

        for jnt in np.linspace(curr_joints, reset_joints, steps):
            env.step(jnt)
    else:
        # --- 单臂机器人智能体配置 ---
        if args.agent == "gello":
            # GELLO 单臂遥操作(人在用实体遥控器控制)
            gello_port = args.gello_port
            if gello_port is None:
                usb_ports = glob.glob("/dev/serial/by-id/*")
                print(f"Found {len(usb_ports)} ports")
                if len(usb_ports) > 0:
                    gello_port = usb_ports[0]
                    print('all usb ports:', usb_ports)
                    print(f"using port {gello_port}")
                else:
                    raise ValueError(
                        "No gello port found, please specify one or plug in gello"
                    )
            if args.start_joints is None:
                reset_joints = np.deg2rad(
                    [0, -90, 90, -90, -90, 0, 0]
                ) # 用户可以修改此处为自己的复位关节角度
            else:
                reset_joints = args.start_joints
                reset_joints = np.array(reset_joints)
            agent = GelloAgent(port=gello_port, start_joints=reset_joints)
            # curr_joints = env.get_obs()["joint_positions"]
            
            # #if not np array, then convert to np array
            # if not isinstance(curr_joints, np.ndarray):
            #     curr_joints = np.array(curr_joints)
            
            # if reset_joints.shape == curr_joints.shape:
            #     max_delta = (np.abs(curr_joints - reset_joints)).max()
            #     steps = min(int(max_delta / 0.01), 100)

            #     for jnt in np.linspace(curr_joints, reset_joints, steps):
            #         env.step(jnt)
            #         time.sleep(0.001)
            startup_steps = 2
            query_new_joints_per_startup_step = True
        elif args.agent == "quest":
            from splatsim.agents.quest_agent import SingleArmQuestAgent

            agent = SingleArmQuestAgent(robot_type=args.robot_type, which_hand="l")
            startup_steps = 100
            query_new_joints_per_startup_step = True
        elif args.agent == "spacemouse":
            from splatsim.agents.spacemouse_agent import SpacemouseAgent

            agent = SpacemouseAgent(robot_type=args.robot_type, verbose=args.verbose)
            startup_steps = 100
            query_new_joints_per_startup_step = True
        elif args.agent == "dummy" or args.agent == "none":
            # 虚拟/空代理，不执行实际操作
            agent = DummyAgent(num_dofs=robot_client.num_dofs())
            startup_steps = 2
            query_new_joints_per_startup_step = True
        elif args.agent == "policy":
            # ⭐⭐⭐ 论文核心：加载预训练的扩散策略(Diffusion Policy)网络
            from splatsim.agents.policy_agent import DiffusionAgent
            agent = DiffusionAgent(port="/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT3M9NVB-if00-port0")
            startup_steps = 25
            query_new_joints_per_startup_step = True
        elif args.agent == "policy6DOF":
            # 6自由度的策略代理
            from splatsim.agents.policy_agent_6DOF import DiffusionAgent
            agent = DiffusionAgent(port="/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT3M9NVB-if00-port0")
            startup_steps = 25
            query_new_joints_per_startup_step = True
        elif args.agent == "servoing":
            # 视觉伺服代理
            from splatsim.agents.servoing_agent import ServoingAgent
            agent = ServoingAgent(port="/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT3M9NVB-if00-port0")
            startup_steps = 25
            query_new_joints_per_startup_step = True
        elif args.agent == "interface":
            # GUI界面交互代理
            from splatsim.agents.interface_agent import InterfaceAgent
            agent = InterfaceAgent()
            startup_steps = 2
            query_new_joints_per_startup_step = True
        elif args.agent == "text_interface":
            # 文本命令交互代理
            from splatsim.agents.text_interface_agent import TextInterfaceAgent
            agent = TextInterfaceAgent()
            startup_steps = 2
            query_new_joints_per_startup_step = False
        elif args.agent == "slider_interface":
            # 滑块调节代理
            from splatsim.agents.slider_interface_agent import SliderInterfaceAgent
            agent = SliderInterfaceAgent()
            startup_steps = 2
            query_new_joints_per_startup_step = False
        elif args.agent == "replay_trajectory":
            # 回放之前的操作轨迹记录 (常用于回播检验)
            from splatsim.agents.replay_trajectory_agent import ReplayTrajectoryAgent
            with open("configs/folder_configs.yaml", "r") as file:
                folder_config = yaml.safe_load(file)
            traj_folder = folder_config["traj_folder"]
            agent = ReplayTrajectoryAgent(traj_folder=traj_folder, env=env, save_images=False)
            startup_steps = 2
            query_new_joints_per_startup_step = False
        elif args.agent == "replay_trajectory_and_save":
            # 回放轨迹的同时保存视觉渲染数据
            from splatsim.agents.replay_trajectory_agent import ReplayTrajectoryAgent
            with open("configs/folder_configs.yaml", "r") as file:
                folder_config = yaml.safe_load(file)
            traj_folder = folder_config["traj_folder"]
            agent = ReplayTrajectoryAgent(traj_folder=traj_folder, env=env, save_images=True)
            startup_steps = 2
            query_new_joints_per_startup_step = False
        else:
            raise ValueError("Invalid agent name")
        
    if args.use_save_interface:
        # 初始化键盘录制控制组件（按 's' 开始，'q' 结束等）
        from gello.data_utils.keyboard_interface import KBReset

    # ------------------ 初始化阶段结束，开始启动 ------------------

    # 让机器人移动到代理指定的起始位置
    print("Going to start position")
    start_pos = agent.act(env.get_obs())
    obs = env.get_obs()
    joints = obs["joint_positions"]
    
    if not isinstance(joints, np.ndarray):
        joints = np.array(joints)
    
    #if start pose is of dimension 7 and joints is of dimension 6, then add last element to joints
    # 维度兼容处理：如果代理指令是7自由度（含夹爪）而环境只有6自由度关节，则追加匹配
    if start_pos.shape[0] == 7 and joints.shape[0] == 6:
        joints = np.append(joints, start_pos[-1])
        
    
    print('start_pos:', start_pos)
    print('joints:', joints)

    abs_deltas = np.abs(start_pos - joints)
    id_max_joint_delta = np.argmax(abs_deltas)

    # max_joint_delta = 0.8
    # if abs_deltas[id_max_joint_delta] > max_joint_delta:
    #     id_mask = abs_deltas > max_joint_delta
    #     print()
    #     ids = np.arange(len(id_mask))[id_mask]
    #     for i, delta, joint, current_j in zip(
    #         ids,
    #         abs_deltas[id_mask],
    #         start_pos[id_mask],
    #         joints[id_mask],
    #     ):
    #         print(
    #             f"joint[{i}]: \t delta: {delta:4.3f} , leader: \t{joint:4.3f} , follower: \t{current_j:4.3f}"
    #         )
    #     return

    print(f"Start pos: {len(start_pos)}", f"Joints: {len(joints)}")
    assert len(start_pos) == len(
        joints
    ), f"agent output dim = {len(start_pos)}, but env dim = {len(joints)}"

    # ==========================================
    # 3. 缓慢、平滑地上电和归位 (Startup Steps)
    # ==========================================
    max_delta = 0.05  # 每次控制的最大步长限制，防止机械臂剧烈抖动或飞车
    command_joints = start_pos
    for _ in range(startup_steps):
        obs = env.get_obs()
        if query_new_joints_per_startup_step:
            command_joints = agent.act(obs)
        current_joints = obs["joint_positions"]
        if not isinstance(current_joints, np.ndarray):
            current_joints = np.array(current_joints)
        
        flag = False
        if command_joints.shape[0] == 7 and current_joints.shape[0] == 6:
            current_joints = np.append(current_joints, command_joints[-1])
            flag = True
        
        delta = command_joints - current_joints
        max_joint_delta = np.abs(delta).max()
        # 如果超出步长限制，则按比例缩放，保证平滑过渡
        if max_joint_delta > max_delta:
            delta = delta / max_joint_delta * max_delta
        
            
        if flag:
            delta = delta[:-1]
            current_joints = current_joints[:-1]
        env.step(current_joints + delta) # 执行步进 ------------------------------

    # 初始化完成后的最终校验
    obs = env.get_obs()
    joints = obs["joint_positions"]
    if not isinstance(joints, np.ndarray):
        joints = np.array(joints)
    
    action = agent.act(obs)
    
    if action.shape[0] == 7 and joints.shape[0] == 6:
        joints = np.append(joints, action[-1])
    
    
    # if (action - joints > 0.5).any():
    #     print("Action is too big")

    #     # print which joints are too big
    #     joint_index = np.where(action - joints > 0.8)
    #     for j in joint_index:
    #         print(
    #             f"Joint [{j}], leader: {action[j]}, follower: {joints[j]}, diff: {action[j] - joints[j]}"
    #         )

    if args.use_save_interface:
        kb_interface = KBReset()

    print_color("\nStart 🚀🚀🚀", color="green", attrs=("bold",))

    # ==========================================
    # 4. 主控制循环 (Main Control Loop)
    # ==========================================
    save_path = None
    start_time = time.time()
    while True:
        loop_start = time.time()

        # 打印运行时间
        num = time.time() - start_time
        message = f"\rTime passed: {round(num, 2)}          "
        print_color(
            message,
            color="white",
            attrs=("bold",),
            end="",
            flush=True,
        )

        # 1. 代理根据环境观测给出动作
        action = agent.act(obs)
        dt = datetime.datetime.now()

        # 2. 如果开启了录制模式，监听键盘状态决定是否保存数据（用于模仿学习BC数据搜集）
        if args.use_save_interface:
            state = kb_interface.update()
            if state == "start":
                # 按下保存快捷键后创建保存路径
                dt_time = datetime.datetime.now()
                save_path = (
                    Path(args.data_dir).expanduser()
                    / args.agent
                    / dt_time.strftime("%m%d_%H%M%S")
                )
                save_path.mkdir(parents=True, exist_ok=True)
                print(f"Saving to {save_path}")
            elif state == "save":
                # 持续将当前的观测和动作存入硬盘
                assert save_path is not None, "something went wrong"
                #check whether each element of dict is not None
                if all(value is not None for value in obs.values()):
                    save_frame(save_path, dt, obs, action)
                    print('success')
    
            elif state == "normal":
                save_path = None
            else:
                raise ValueError(f"Invalid state {state}")
            
        if flag:
            action = action[:-1]
        
        # 3. 将动作下发给环境（该步骤会将请求发送给ZMQ Server，驱动仿真或真机，并返回新的观测数据）
        obs = env.step(action)

        # 4. (可选) 可视化腕部和基座相机的画面 (代码中 imshow 被注释掉了)
        for img_obs_name in ["wrist_rgb", "base_rgb"]:
            if img_obs_name not in obs or obs[img_obs_name] is None:
                continue
            frame = obs[img_obs_name]
            frame = np.transpose(frame.detach().cpu().numpy(), (1, 2, 0))  # CxHxW -> HxWxC
            frame = (frame * 255).astype(np.uint8)
            pass # cv2.imshow(img_obs_name, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            pass # cv2.waitKey(1)

        loop_end = time.time()
        loop_duration = loop_end - loop_start
        # Keep the time locked at a fixed rate
        
        # 5. 严格控制系统频率，锁定在 50Hz (即每帧 1/50=0.02秒)
        sleep_time = max(0, (1 / 50) - (loop_duration))
        if sleep_time > 0:
            time.sleep(sleep_time)


if __name__ == "__main__":
    main(tyro.cli(Args))
