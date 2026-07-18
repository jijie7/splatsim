import os
import cv2
import zarr
import pickle
import numpy as np
from tqdm import tqdm

def main():
    # ================= 配置参数 =================
    DATA_ROOT = "/data/fengmj/data/splatsim/bc_data/apple_pick"
    ZARR_PATH = "/data/fengmj/data/splatsim/bc_data/apple_pick.zarr"
    
    # DP 模型推理时所需的固定输入尺寸：宽度 320, 高度 240
    IMG_WIDTH = 320
    IMG_HEIGHT = 240
    # ============================================

    all_base_imgs = []
    all_wrist_imgs = []
    all_states = []
    all_actions = []
    episode_ends = []
    total_frames = 0

    # 过滤出纯数字的 episode 文件夹
    episodes = [d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d)) and d.isdigit()]
    episodes = sorted(episodes, key=lambda x: int(x))

    print(f"🔍 找到 {len(episodes)} 个轨迹文件夹，开始打包...")

    for ep in tqdm(episodes, desc="Processing Episodes"):
        ep_path = os.path.join(DATA_ROOT, ep)
        
        # 你的图像文件夹命名为 base 和 wrist
        base_dir = os.path.join(ep_path, "base") 
        wrist_dir = os.path.join(ep_path, "wrist")
        
        if not os.path.exists(base_dir) or not os.path.exists(wrist_dir):
            continue
            
        # 获取各自的文件列表并排序
        base_files = sorted([f for f in os.listdir(base_dir) if f.endswith(".png")])
        wrist_files = sorted([f for f in os.listdir(wrist_dir) if f.endswith(".png")])
        pkl_files = sorted([f for f in os.listdir(ep_path) if f.endswith(".pkl")])
        
        # 💡 核心对齐逻辑：
        # base_files[0] (00000.png) 将自然对齐 pkl_files[0] (00001.pkl)
        # 取三者最小值，防止因为异常中断导致某个文件夹多出一两帧
        num_frames = min(len(base_files), len(wrist_files), len(pkl_files))
        if num_frames == 0:
            continue

        valid_frames_in_ep = 0
        for i in range(num_frames):
            b_img_p = os.path.join(base_dir, base_files[i])
            w_img_p = os.path.join(wrist_dir, wrist_files[i])
            pkl_p = os.path.join(ep_path, pkl_files[i])

            with open(pkl_p, 'rb') as f:
                data = pickle.load(f)

            obs = data if "observations" not in data else data["observations"]

            b_img = cv2.imread(b_img_p, cv2.IMREAD_COLOR)
            w_img = cv2.imread(w_img_p, cv2.IMREAD_COLOR)

            if b_img is None or w_img is None:
                continue

            # BGR转RGB，并缩放
            b_img = cv2.resize(cv2.cvtColor(b_img, cv2.COLOR_BGR2RGB), (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
            w_img = cv2.resize(cv2.cvtColor(w_img, cv2.COLOR_BGR2RGB), (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)

            # 提取 7D 状态和动作 (x,y,z, r,p,y, gripper)
            # 提取 pkl 里的 action
            action = np.array(obs.get("action", [0]*7), dtype=np.float32)
            # 💡 核心修复：把这一帧的真实位姿（即 action）作为 state！
            state = action.copy()

            all_base_imgs.append(b_img)
            all_wrist_imgs.append(w_img)
            all_states.append(state)
            all_actions.append(action)
            
            total_frames += 1
            valid_frames_in_ep += 1

        if valid_frames_in_ep > 0:
            episode_ends.append(total_frames)

    print("\n📦 正在将数据合并为矩阵...")
    all_base_imgs = np.array(all_base_imgs, dtype=np.uint8)
    all_wrist_imgs = np.array(all_wrist_imgs, dtype=np.uint8)
    all_states = np.array(all_states, dtype=np.float32)
    all_actions = np.array(all_actions, dtype=np.float32)
    episode_ends = np.array(episode_ends, dtype=np.int64)

    print(f"📊 数据合并完成！总有效帧数: {total_frames}")
    print(f"  Base Image: {all_base_imgs.shape}  <-- (N, 240, 320, 3)")
    print(f"  Wrist Image: {all_wrist_imgs.shape} <-- (N, 240, 320, 3)")
    print(f"  State: {all_states.shape} <-- (N, 7)")
    print(f"  Action: {all_actions.shape} <-- (N, 7)")

    print("\n💾 正在写入 Zarr 数据集...")
    store = zarr.DirectoryStore(ZARR_PATH)
    root = zarr.group(store=store, overwrite=True)

    meta_group = root.create_group('meta')
    meta_group.create_dataset('episode_ends', data=episode_ends)

    data_group = root.create_group('data')
    data_group.create_dataset('base_image', data=all_base_imgs, chunks=(100, IMG_HEIGHT, IMG_WIDTH, 3), dtype='uint8')
    data_group.create_dataset('wrist_image', data=all_wrist_imgs, chunks=(100, IMG_HEIGHT, IMG_WIDTH, 3), dtype='uint8')
    data_group.create_dataset('state', data=all_states, chunks=(1000, 7), dtype='float32')
    data_group.create_dataset('action', data=all_actions, chunks=(1000, 7), dtype='float32')

    print(f"✅ 双机位 Zarr 数据集已成功生成并保存在：{ZARR_PATH}")

if __name__ == "__main__":
    main()