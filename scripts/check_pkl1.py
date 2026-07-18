import pickle
import numpy as np

# ⚠️ 请把下面这个路径替换成你用来训练的一个真实的 pkl 文件路径
pkl_path = "/data/fengmj/data/splatsim/bc_data/apple_pick/0/00007.pkl" 

with open(pkl_path, 'rb') as f:
    data = pickle.load(f)

# 兼容不同的数据保存结构
obs = data if "observations" not in data else data["observations"]

print("==== 🕵️ 核心数据探查 ====")
print("字典里所有的 Key:", list(obs.keys()))

if "action" in obs:
    print(f"\n1. Action (你放到模型里训练的标签):")
    print(np.array(obs["action"]).round(4))

if "joint_positions" in obs:
    print(f"\n2. Joint Positions (真实的关节角度):")
    print(np.array(obs["joint_positions"]).round(4))

if "ee_pos_quat" in obs:
    print(f"\n3. EE Pos & Quat (真实的末端笛卡尔坐标 xyz+四元数):")
    print(np.array(obs["ee_pos_quat"]).round(4))
    
if "gripper_position" in obs:
    print(f"\n4. Gripper Position (夹爪位置):")
    print(np.array(obs["gripper_position"]).round(4))