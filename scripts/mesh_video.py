import pybullet as p
import pybullet_data
import pickle
import glob
import cv2
import numpy as np
import os
from tqdm import tqdm

def main():
    # 1. 启动无头物理引擎
    physicsClient = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    
    # 加载地板和机器人 URDF
    planeId = p.loadURDF("plane.urdf")
    robot_path = "/data/fengmj/SplatSim/splatsim/robot_definitions/urdf/sisbot.urdf"
    robot_id = p.loadURDF(robot_path, basePosition=[0, 0, 0], useFixedBase=True)
    
    # 2. 配置虚拟相机的“第三人称上帝视角”
    # 【调整指南】：像在 3D 游戏里调视角一样！
    # - 觉得太高：把 pitch 的 -20 往 0 的方向调，或者降低 cameraTargetPosition 的 Z 值。
    # - 觉得太远/太近：修改 distance 参数（越小越近）。
    # - 觉得左右没对齐：微调 yaw 角度。
    width, height = 640, 480
    view_matrix = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=[0.0, 0.0, 0.18], 
        distance=1.2,                         
        yaw=45.0,                             
        pitch=-19.0,                          
        roll=0,
        upAxisIndex=2
    )
    
    proj_matrix = p.computeProjectionMatrixFOV(fov=60, aspect=float(width)/height, nearVal=0.01, farVal=100.0)

    # 3. 定位轨迹文件夹
    traj_dir = "/data/fengmj/data/splatsim/bc_data/assembly/004/"
    pkl_files = sorted(glob.glob(os.path.join(traj_dir, "*.pkl")))
    
    if not pkl_files:
        print(f"未在 {traj_dir} 找到 pkl 文件！")
        return

    # 4. 配置写入器，直接生成 MP4
    video_path = 'mesh_video.mp4'
    fps = 20.0
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))

    print(f"正在根据自由参数渲染 {len(pkl_files)} 帧网格动画...")
    
    # 5. 遍历渲染
    for f in tqdm(pkl_files):
        with open(f, 'rb') as file:
            data = pickle.load(file)
            
        joints = data['joint_positions']
        for j_index in range(1, 7):
            p.resetJointState(robot_id, j_index, joints[j_index-1])
            
        p.stepSimulation()
        
        _, _, rgbImg, _, _ = p.getCameraImage(
            width, height, view_matrix, proj_matrix, renderer=p.ER_BULLET_HARDWARE_OPENGL
        )
        
        rgbImg = np.array(rgbImg, dtype=np.uint8).reshape((height, width, 4))[:, :, :3]
        bgrImg = cv2.cvtColor(rgbImg, cv2.COLOR_RGB2BGR)
        video_writer.write(bgrImg)
        
    video_writer.release()
    p.disconnect()
    print(f"🎉 视频生成成功！提取路径: {video_path}")

if __name__ == "__main__":
    main()