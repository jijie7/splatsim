import pickle
import numpy as np

pkl_path = "/data/fengmj/data/splatsim/bc_data/apple_pick/0/00001.pkl" 

with open(pkl_path, "rb") as f:
    data = pickle.load(f)

print("🎯 专家数据里，大模型训练时看到的【真实 State】是:")
if 'obs' in data and 'state' in data['obs']:
    expert_state = data['obs']['state']
    # 保留 3 位小数打印，方便对比
    print(np.round(expert_state, 3))
else:
    print("没找到 obs['state']，请检查 pkl 结构！")