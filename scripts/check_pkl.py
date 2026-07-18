import os
import pickle
import numpy as np

def inspect_directory(dir_path):
    print(f"📂 正在扫描目录: {dir_path}")
    
    if not os.path.exists(dir_path):
        print("❌ 目录不存在，请检查路径是否正确！")
        return

    # 获取所有 pkl 文件
    pkl_files = [f for f in os.listdir(dir_path) if f.endswith('.pkl')]
    
    if not pkl_files:
        print("⚠️ 该目录下没有找到 .pkl 文件。")
        return

    # 按照文件名中的数字进行严格排序 (例如 00000.pkl -> 0)
    pkl_files.sort(key=lambda x: int(x.split('.')[0]))

    print(f"🔢 共找到 {len(pkl_files)} 个 pkl 文件，开始按序解析...")
    print("-" * 90)
    print(f"{'文件名':<12} | {'Action [前6维 XYZ+RPY] (保留3位小数)':<50} | {'夹爪 (第7维)':<15}")
    print("-" * 90)

    for filename in pkl_files:
        filepath = os.path.join(dir_path, filename)
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)

            # 兼容处理：检查数据是否嵌套在 'observations' 里
            obs = data if "observations" not in data else data["observations"]

            if "action" in obs:
                action = obs["action"]
                
                # 尝试分离前 6 维和第 7 维
                if len(action) >= 7:
                    # 前 6 维正常转 float 并保留三位小数，方便查看
                    try:
                        xyz_rpy = np.round(np.array(action[:6], dtype=float), 3)
                        xyz_rpy_str = np.array2string(xyz_rpy, separator=', ', suppress_small=True)
                    except Exception:
                        xyz_rpy_str = str(action[:6])

                    # 单独提取第 7 维
                    gripper = action[6]
                    
                    # 使用 repr() 打印夹爪，这样如果是字符串 'G' 会带有引号，极其醒目！
                    print(f"{filename:<12} | {xyz_rpy_str:<50} | {repr(gripper):<15}")
                else:
                    print(f"{filename:<12} | ⚠️ Action 维度不足 7 维: {action}")
            else:
                print(f"{filename:<12} | ⚠️ 未找到 action 字段")

        except Exception as e:
            print(f"{filename:<12} | ❌ 解析失败: {e}")

    print("-" * 90)
    print("✅ 轨迹解析完毕！")

if __name__ == "__main__":
    # 你指定的目录路径
    # 💡 提示：如果你的文件夹其实是 0 而是不是 000，请在这里修改一下
    TARGET_DIR = "/data/fengmj/data/splatsim/bc_data/apple_pick/0/" 
    
    inspect_directory(TARGET_DIR)