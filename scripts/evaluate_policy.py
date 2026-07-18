# =========================================================================
# 脚本名称: evaluate_policy.py
# 描述: 用于对 Diffusion Policy 扩散策略模型进行自动化、定量的 Sim2Real 仿真测试
# 作者: 你自己 (可以写在周报里作为你的核心工具代码)
# =========================================================================

import time
import datetime
import numpy as np
import zmq
import pickle
import tyro
from dataclasses import dataclass
from pathlib import Path

# 导入你的机器人环境和策略智能体
from gello.env import RobotEnv
from gello.zmq_core.robot_node import ZMQClientRobot
from splatsim.agents.policy_agent import DiffusionAgent

@dataclass
class EvalArgs:
    agent: str = "policy"                # 智能体名称
    robot_port: int = 6001               # 物理引擎后端端口
    hostname: str = "127.0.0.1"          # IP
    num_episodes: int = 100              # 测试总局数 (论文中通常测 40-100 次)
    max_steps: int = 350                 # 每局允许机械臂操作的最大步数 (根据你的任务难度调整)
    success_threshold: float = 0.08      # 判定成功的距离阈值：苹果距离盘子中心小于 8 厘米
    model_path: str = "path/to/your/epoch_0100.ckpt" # 你的模型权重路径

def main(args: EvalArgs):
    print("🚀 正在初始化自动化定量评估系统...")

    # ==========================================
    # 1. 连接物理后端环境
    # ==========================================
    robot_client = ZMQClientRobot(port=args.robot_port, host=args.hostname)
    env = RobotEnv(robot_client, control_rate_hz=50)

    # 为了发送重置指令，我们这里额外建一个 ZMQ socket 直接和后端对话
    context = zmq.Context()
    reset_socket = context.socket(zmq.REQ)
    reset_socket.connect(f"tcp://{args.hostname}:{args.robot_port}")

    # ==========================================
    # 2. 加载你训练好的 Diffusion Policy 智能体
    # ==========================================
    # 注意：你需要确保 policy_agent.py 内部加载权重的代码已经改成了 args.model_path 或者它能接收这个参数
    agent = DiffusionAgent(port="dummy_port") 
    print(f"✅ 模型加载完毕！即将开始 {args.num_episodes} 局连续测试。")

    # 统计数据
    success_count = 0
    all_distances = []

    # ==========================================
    # 3. 自动化测试主循环
    # ==========================================
    for episode in range(1, args.num_episodes + 1):
        print(f"\n" + "="*40)
        print(f"🎬 开始第 [{episode}/{args.num_episodes}] 局测试...")
        
        # 步骤 A：重置仿真环境（把苹果和盘子随机放回初始位置）
        reset_socket.send(pickle.dumps({"method": "reset_env"}))
        reset_socket.recv() # 等待后端确认重置完成
        
        # 清理大模型的历史预测队列（Action Chunking 缓存）
        if hasattr(agent, 'cur_index'):
            agent.cur_index = -1
            agent.cur_joint_list = None
            agent.last_image_obs = None

        # 将机械臂移动到中立起始位置
        start_joints = np.array([0, -np.pi/2, np.pi/2, -np.pi/2, -np.pi/2, 0])
        env.step(start_joints)
        time.sleep(1.0) # 等待物理引擎稳定

        # 开始本局的动作循环
        for step in range(args.max_steps):
            obs = env.get_obs()
            
            # 【核心】：让大模型看着当前的 3DGS 画面，输出下一步动作
            action = agent.act(obs)
            
            # 让仿真环境执行动作
            env.step(action)
            
            # 可选：打印一下进度，避免以为卡死了
            if step % 50 == 0:
                print(f"   [运行中] 正在执行第 {step}/{args.max_steps} 步...")

        # 步骤 B：时间到！定量判定本局是否成功
        print("   ⏳ 本局步数已用尽，开始进行成功判定...")
        final_obs = env.get_obs()
        
        # 提取苹果和盘子的当前坐标
        # 注意：你需要确保你的 get_observations 字典里传了这两个位置
        apple_pos = final_obs.get("object_position", None) 
        plate_pos = final_obs.get("target_position", None)

        if apple_pos is not None and plate_pos is not None:
            # 计算二维平面 (X, Y) 上的欧氏距离
            # 取 [:2] 是因为我们只关心它有没有落入盘子，不管 Z 轴高度
            distance = np.linalg.norm(np.array(apple_pos)[:2] - np.array(plate_pos)[:2])
            all_distances.append(distance)

            # 判定标准：如果苹果离盘子中心的水平距离小于 8 厘米，算作成功落入盘子！
            if distance < args.success_threshold:
                success_count += 1
                print(f"   🟢 判定结果: 成功！(误差: {distance*100:.2f} 厘米)")
            else:
                print(f"   🔴 判定结果: 失败！(误差: {distance*100:.2f} 厘米)")
        else:
            print("   ⚠️ 警告: 未在环境观测中找到物体或目标位置，判定失败！")

    # ==========================================
    # 4. 打印最终期末考试成绩
    # ==========================================
    print("\n" + "🌟"*20)
    print("📈 定量测试全部结束，最终评估报告：")
    print(f"  - 测试总局数: {args.num_episodes}")
    print(f"  - 成功完成数: {success_count}")
    print(f"  - 平均成功率: {(success_count / args.num_episodes) * 100:.2f} %")
    if all_distances:
        print(f"  - 苹果最终落点平均误差: {np.mean(all_distances)*100:.2f} 厘米")
    print("🌟"*20)

if __name__ == "__main__":
    main(tyro.cli(EvalArgs))