import pickle
import numpy as np

# ⚠️ 换成你用来【训练】这个模型的专家数据集的绝对路径！
# 一定要是专家采集的正确数据，随便找一个 episode 的第一个帧即可
pkl_path = "/data/fengmj/data/splatsim/bc_data/apple_pick/0/00001.pkl" 

with open(pkl_path, "rb") as f:
    data = pickle.load(f)

# 打印出真实的初始位姿
print("\n🎯 专家数据的真实初始关节角度 (拷贝这行代码):")
if 'obs' in data:
    print(repr(data['obs']['joint_positions']))
else:
    print(repr(data['joint_positions']))