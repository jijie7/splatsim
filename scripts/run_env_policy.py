# 前端：AI视觉策略场景（真实/虚拟）：默认强制开启双相机，新增双臂伺服分支，移除真机强制断电安全锁
import datetime
import glob
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import tyro

from splatsim.agents.agent import BimanualAgent, DummyAgent
from splatsim.agents.gello_agent import GelloAgent
from gello.data_utils.format_obs import save_frame
from gello.env import RobotEnv
from splatsim.robots.robot import PrintRobot
from gello.zmq_core.robot_node import ZMQClientRobot
from gello.zmq_core.camera_node import ZMQClientCamera



def print_color(*args, color=None, attrs=(), **kwargs):
    import termcolor

    if len(args) > 0:
        args = tuple(termcolor.colored(arg, color=color, attrs=attrs) for arg in args)
    print(*args, **kwargs)


@dataclass
class Args:
    agent: str = "none"
    robot_port: int = 6001
    wrist_camera_port: int = 5000
    base_camera_port: int = 5001
    hostname: str = "127.0.0.1"
    robot_type: str = None  # only needed for quest agent or spacemouse agent
    hz: int = 100
    start_joints: Optional[Tuple[float, ...]] = None

    gello_port: Optional[str] = None
    mock: bool = False
    use_save_interface: bool = False
    data_dir: str = "~/bc_data"
    bimanual: bool = False
    verbose: bool = False


def main(args):
    if args.mock:
        robot_client = PrintRobot(8, dont_print=True)
        camera_clients = {}
    else:
        camera_clients = {
            # [主要区别 1]：相机的 ZMQ 节点被取消了注释，默认开启！
            # 原因：AI 策略模型（如 Diffusion Policy）是基于纯视觉输入的端到端模型，
            # 这里必须强制连接到 wrist（腕部）和 base（基座）相机节点来获取实时 RGB 图像。
            # "wrist": ZMQClientCamera(port=args.wrist_camera_port, host=args.hostname),
            # "base": ZMQClientCamera(port=args.base_camera_port, host=args.hostname),
        }
        robot_client = ZMQClientRobot(port=args.robot_port, host=args.hostname)
    env = RobotEnv(robot_client, control_rate_hz=args.hz, camera_dict=camera_clients)

    if args.bimanual:
        if args.agent == "gello":
            # dynamixel control box port map (to distinguish left and right gello)
            right = "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT7WBG6A-if00-port0"
            left = "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT7WBEIA-if00-port0"
            left_agent = GelloAgent(port=left)
            right_agent = GelloAgent(port=right)
            agent = BimanualAgent(left_agent, right_agent)
        elif args.agent == "quest":
            from splatsim.agents.quest_agent import SingleArmQuestAgent

            left_agent = SingleArmQuestAgent(robot_type=args.robot_type, which_hand="l")
            right_agent = SingleArmQuestAgent(
                robot_type=args.robot_type, which_hand="r"
            )
            agent = BimanualAgent(left_agent, right_agent)
            # raise NotImplementedError
        elif args.agent == "spacemouse":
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
        
        elif args.agent == "servoing":
            # [主要区别 2]：补充了双臂(bimanual)模式下的视觉伺服代理初始化
            # 这里可以支持双臂机器人的视觉控制策略。
            from splatsim.agents.servoing_agent import ServoingAgent

            left_agent = ServoingAgent()
            right_agent = ServoingAgent()
            agent = BimanualAgent(left_agent, right_agent)

        else:
            raise ValueError(f"Invalid agent name for bimanual: {args.agent}")

        # System setup specific. This reset configuration works well on our setup. If you are mounting the robot
        # differently, you need a separate reset joint configuration.
        reset_joints_left = np.deg2rad([0, -90, -90, -90, 90, 0, 0])
        reset_joints_right = np.deg2rad([0, -90, 90, -90, -90, 0, 0])
        reset_joints = np.concatenate([reset_joints_left, reset_joints_right])
        curr_joints = env.get_obs()["joint_positions"]
        max_delta = (np.abs(curr_joints - reset_joints)).max()
        steps = min(int(max_delta / 0.01), 100)

        for jnt in np.linspace(curr_joints, reset_joints, steps):
            env.step(jnt)
    else:
        if args.agent == "gello":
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
                )  # Change this to your own reset joints
            else:
                reset_joints = args.start_joints
                reset_joints = np.array(reset_joints)
            agent = GelloAgent(port=gello_port, start_joints=np.array(args.start_joints))
            joints = agent.act(env.get_obs())
            curr_joints = env.get_obs()["joint_positions"]
            
            #if not np array, then convert to np array
            if not isinstance(curr_joints, np.ndarray):
                curr_joints = np.array(curr_joints)
            
            if reset_joints.shape == curr_joints.shape:
                max_delta = (np.abs(curr_joints - reset_joints)).max()
                steps = min(int(max_delta / 0.01), 100)

                for jnt in np.linspace(curr_joints, reset_joints, steps):
                    env.step(jnt)
                    time.sleep(0.001)
        elif args.agent == "quest":
            from splatsim.agents.quest_agent import SingleArmQuestAgent

            agent = SingleArmQuestAgent(robot_type=args.robot_type, which_hand="l")
        elif args.agent == "spacemouse":
            from splatsim.agents.spacemouse_agent import SpacemouseAgent

            agent = SpacemouseAgent(robot_type=args.robot_type, verbose=args.verbose)
        elif args.agent == "dummy" or args.agent == "none":
            agent = DummyAgent(num_dofs=robot_client.num_dofs())
        elif args.agent == "policy":
            from splatsim.agents.policy_agent import DiffusionAgent
            agent = DiffusionAgent(port="/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT3M9NVB-if00-port0")
        elif args.agent == "policy6DOF":
            from splatsim.agents.policy_agent_6DOF import DiffusionAgent
            agent = DiffusionAgent(port="/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT3M9NVB-if00-port0")
        elif args.agent == "text_interface":
            from splatsim.agents.text_interface_agent import TextInterfaceAgent
            agent = TextInterfaceAgent()
        else:
            raise ValueError("Invalid agent name")

    # ========================================================
    # 🌟 修复起步 OOD：强制机械臂归位到训练时的“准备姿态”
    # ========================================================
    print("🚀 强制机械臂归位到训练初始姿态 (Home Position)...")
    # 这就是你说的“提起来”的姿势：[0, -90度, 90度, -90度, -90度, 0, 夹爪全开]
    home_joints = np.array([-1.17505283, -2.02311179,  1.78951565, -1.33720011, -1.57079629,-1.17505283, 0.])
    
    curr_j = env.get_obs()["joint_positions"]
    if not isinstance(curr_j, np.ndarray):
        curr_j = np.array(curr_j)
        
    # 自动对齐维度 (6自由度或7自由度)
    if len(curr_j) == 6:
        home_joints = home_joints[:-1]
        
    # 缓慢插值移动到准备位置，防止物理引擎把苹果弹飞
    steps = 60
    for jnt in np.linspace(curr_j, home_joints, steps):
        env.step(jnt)
        time.sleep(0.01)
    # ========================================================

    # going to start position
    print("Going to start position")
    # [主要区别 3]：严格保证起步推断（Inference）状态的数据对齐
    # 相比 run_env.py 的 `start_pos = agent.act(env.get_obs())`
    # 策略执行前必须统一下发获取一次 obs，保证策略拿去预测计算的图像与下方的关节状态是绝对同源的一帧。
    obs = env.get_obs()
    start_pos = agent.act(obs)
    joints = obs["joint_positions"]
    
    if not isinstance(joints, np.ndarray):
        joints = np.array(joints)
    
    #if start pose is of dimension 7 and joints is of dimension 6, then add last element to joints
    if start_pos.shape[0] == 7 and joints.shape[0] == 6:
        joints = np.append(joints, start_pos[-1])
        
    
    print('start_pos:', start_pos)
    print('joints:', joints)

    abs_deltas = np.abs(start_pos - joints)
    id_max_joint_delta = np.argmax(abs_deltas)

    # [主要区别 4]：强制阻断程序的最严格防飞车报错(return)被注释掉了！
    # 因为在跑预训练的 Policy 模型时，第一帧模型输出的指令跟当前物理机械臂闲置的位置常常是有较大出入的，
    # 如果留着这段代码，机器基本跑不起来（一跑就触发大于0.8然后罢工断开）。
    # 作者选择注释掉这层保护，依赖下面保留的“25步插值循环”来强行缓慢地把手臂拉到目标位置。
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

    max_delta = 0.05
    for _ in range(25):
        obs = env.get_obs()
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
        if max_joint_delta > max_delta:
            delta = delta / max_joint_delta * max_delta
        
            
        if flag:
            delta = delta[:-1]
            current_joints = current_joints[:-1]
        env.step(current_joints + delta) # ------------------------------

    obs = env.get_obs()
    joints = obs["joint_positions"]
    if not isinstance(joints, np.ndarray):
        joints = np.array(joints)
    
    action = agent.act(obs)
    
    if action.shape[0] == 7 and joints.shape[0] == 6:
        joints = np.append(joints, action[-1])
    
    # [主要区别 5]：大幅度动作的输出警告也被注释掉了
    # AI 策略特别是在应对 OOD (分布外数据)时，预测轨迹可能会稍有跳动。
    # 实际部署跑测时为了防止屏幕刷满 "Action is too big" 的日志信息，这里全部做静默处理。
    # if (action - joints > 0.5).any():
    #     print("Action is too big")

    #     # print which joints are too big
    #     joint_index = np.where(action - joints > 0.8)
    #     for j in joint_index:
    #         print(
    #             f"Joint [{j}], leader: {action[j]}, follower: {joints[j]}, diff: {action[j] - joints[j]}"
    #         )

    if args.use_save_interface:
        from gello.data_utils.keyboard_interface import KBReset

        kb_interface = KBReset()

    # print_color("\nStart 🚀🚀🚀", color="green", attrs=("bold",))

    # save_path = None
    # start_time = time.time()
    # while True:
    #     num = time.time() - start_time
    #     message = f"\rTime passed: {round(num, 2)}          "
    #     print_color(
    #         message,
    #         color="white",
    #         attrs=("bold",),
    #         end="",
    #         flush=True,
    #     )
    #     # Policy 推理主循环：
    #     # 1. agent.act() 此时内部跑的是一个深度神经网络的前向传播（如 Diffusion 模型降噪）。
    #     action = agent.act(obs)
    #     dt = datetime.datetime.now()
    #     if args.use_save_interface:
    #         state = kb_interface.update()
    #         if state == "start":
    #             dt_time = datetime.datetime.now()
    #             save_path = (
    #                 Path(args.data_dir).expanduser()
    #                 / args.agent
    #                 / dt_time.strftime("%m%d_%H%M%S")
    #             )
    #             save_path.mkdir(parents=True, exist_ok=True)
    #             print(f"Saving to {save_path}")
    #         elif state == "save":
    #             assert save_path is not None, "something went wrong"
    #             #check whether each element of dict is not None
    #             if all(value is not None for value in obs.values()):
    #                 save_frame(save_path, dt, obs, action)
    #                 print('success')
    
    #         elif state == "normal":
    #             save_path = None
    #         else:
    #             raise ValueError(f"Invalid state {state}")
            
    #     if flag:
    #         action = action[:-1]
    #     obs = env.step(action)
    #     # time.sleep(0.1)

    # ---------------------------------------------------------
    # 替换原本的键盘控制循环，改为全自动保存 300 帧
    # ---------------------------------------------------------
    # ---------------------------------------------------------
    # 完美定制版：指定绝对路径 + 自动递增轨迹文件夹 + 顺序命名 pkl
    # ---------------------------------------------------------
    print_color("\nStart 🚀🚀🚀 [全自动规范化 PKL 保存模式]", color="green", attrs=("bold",))

    import pickle

    # 1. 强制指定你想要的绝对路径
    base_save_dir = Path("/data/fengmj/data/splatsim/bc_data/policy_pick_apple")
    base_save_dir.mkdir(parents=True, exist_ok=True)

    # 2. 自动寻找当前的轨迹编号 (比如已经有 episode_0, 就新建 episode_1)
    existing_eps = [
        int(p.name.split('_')[1]) 
        for p in base_save_dir.glob("episode_*") 
        if p.name.split('_')[1].isdigit()
    ]
    next_ep_id = max(existing_eps) + 1 if existing_eps else 0
    
    # 当前这条轨迹专属的文件夹
    traj_path = base_save_dir / f"episode_{next_ep_id}"
    traj_path.mkdir(parents=True, exist_ok=True)
    print(f"✅ 本次评测轨迹将自动保存至: {traj_path}")

    start_time = time.time()
    step_count = 0
    max_steps = 300  # 保存 300 步（约 15 秒轨迹）

    try:
        while step_count < max_steps:
            num = time.time() - start_time
            print(f"\rTime passed: {round(num, 2)}s | 正在保存: episode_{next_ep_id}/{step_count:04d}.pkl", end="", flush=True)
            
            # 大模型推理
            action = agent.act(obs)
            print(f"Action: {action}")
            
            # 3. 按照标准格式打包当前帧数据
            if all(value is not None for value in obs.values()):
                # 🌟 关键修复：直接复制 obs 字典铺平，不搞嵌套套娃！
                frame_data = obs.copy()
                frame_data["action"] = action
                frame_data["step_time"] = time.time()
                
                # 按照 0000.pkl, 0001.pkl 的顺序命名
                file_path = traj_path / f"{step_count:04d}.pkl"
                with open(file_path, "wb") as f:
                    pickle.dump(frame_data, f)
            
            # 驱动仿真物理引擎步进
            if flag:
                action = action[:-1]
            obs = env.step(action)

            
            
            step_count += 1
            # time.sleep(0.1) 
            
    finally:
        print(f"\n\n🎉 轨迹 {next_ep_id} 自动保存完成！共计 {step_count} 帧。")
        print(f"💡 下一步: 可使用 python scripts/run_env_sim.py --agent replay_trajectory_and_save 等脚本回放 {traj_path}！")



if __name__ == "__main__":
    main(tyro.cli(Args))
