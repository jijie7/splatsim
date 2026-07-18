import os
import time
import pickle
from datetime import datetime
import zmq
import cv2
import numpy as np

def main():
    # 1. 连接到你的本地 PyBullet 后端
    context = zmq.Context()
    socket = context.socket(zmq.REQ)
    socket.connect("tcp://127.0.0.1:6001")

    print("🔌 已连接到物理后端！")
    print("👉 请选中弹出的状态控制面板")
    print("👉 按 's' 键：开始 / 停止录制")
    print("👉 按 'q' 键：退出")

    # 创建保存轨迹数据的文件夹
    save_dir = os.path.expanduser("data/bc_data/mouse_tpush")
    os.makedirs(save_dir, exist_ok=True)

    recording = False
    trajectory = []

    # 2. 创建一个极简的控制窗口，只为了捕获键盘焦点和显示状态
    control_window = np.zeros((100, 400, 3), dtype=np.uint8)
    cv2.putText(control_window, "IDLE (Press 's' to Record)", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("Keyboard Control Panel", control_window)

    try:
        while True:
            # 3. 仅索取物理状态（关节角、目标位置等），不发送动作干预物理引擎
            socket.send(pickle.dumps({"method": "get_observations"}))
            obs = pickle.loads(socket.recv())

            # 4. 监听键盘 (等待 20ms)
            key = cv2.waitKey(20) & 0xFF

            if key == ord('s'):
                if recording:
                    # 停止录制并保存纯轨迹数据
                    dt_str = datetime.now().strftime("%m%d_%H%M%S")
                    save_path = os.path.join(save_dir, f"demo_{dt_str}.pkl")
                    with open(save_path, "wb") as f:
                        pickle.dump(trajectory, f)

                    print(f"\n⏹️ 停止录制！共保存 {len(trajectory)} 帧物理数据，已存至: {save_path}")
                    recording = False
                    
                    # 更新 UI 为空闲状态
                    control_window[:] = (0, 0, 0)
                    cv2.putText(control_window, "IDLE (Press 's' to Record)", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.imshow("Keyboard Control Panel", control_window)
                    
                else:
                    # 开始录制
                    print("\n🔴 录制中！请切回 PyBullet 窗口，用鼠标拖动物体...")
                    trajectory = []
                    recording = True
                    
                    # 更新 UI 为录制状态
                    control_window[:] = (0, 0, 255) # 红色背景提示
                    cv2.putText(control_window, "RECORDING (Press 's' to Stop)", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.imshow("Keyboard Control Panel", control_window)

            elif key == ord('q'):
                print("🚪 退出前端。")
                break

            # 5. 打包每一帧的纯物理数据
            if recording:
                frame_data = {
                    "observations": obs,
                    "actions": obs["joint_positions"]  # 将当前关节角记录为行为克隆所需的动作指令
                }
                trajectory.append(frame_data)

    except KeyboardInterrupt:
        print("\n强制退出。")
    finally:
        cv2.destroyAllWindows()
        socket.close()
        context.term()

if __name__ == "__main__":
    main()