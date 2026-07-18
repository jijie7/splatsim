import pygame
import numpy as np
from typing import Dict
import cv2
import open3d as o3d
import os
from datetime import datetime
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class InterfaceAgent:
    def __init__(self):
        # 初始化 Pygame 窗口，用于显示状态信息和接收按键事件
        pygame.init()
        self.screen = pygame.display.set_mode((400, 400))
        pygame.display.set_caption("6-DOF Camera Control Interface")
        
        # 跟踪 OpenCV 窗口中的鼠标状态
        self.cv2_mouse_down = False
        self.cv2_last_mouse_pos = None
        self.window_name = 'image'
        self.z_speed = 0
        
        # 控制参数（平移、旋转、Z轴缩放的灵敏度，已针对手感进行调整）
        self.position_sensitivity = 0.003  # For translation
        self.rotation_sensitivity = 0.009  # For rotation
        self.z_sensitivity = 0.01  # Increased for more noticeable effect
        
        # 初始化点击选点相关的变量
        self.clicked_points = []
        self.clicked_points_3d = []
        self.mouse_clicked = False
        
        # 移除已废弃的 z 轴动量参数
        # self.z_accumulated = 0
        # self.z_decay = 0.95
        
        # 新增图像保存相关属性（用于数据采集）
        self.is_saving = False
        self.save_counter = 0
        self.save_dir = None
        
        # 添加 matplotlib 3D 轨迹可视化设置
        plt.ion()  # 启用 matplotlib 的交互模式，允许动态更新
        self.fig = plt.figure(figsize=(8, 8))
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.camera_positions = []      # 存储相机位置历史
        self.camera_orientations = []   # 存储相机姿态历史
        
        # 初始化 3D 绘图界面
        self.setup_3d_plot()
        
    def setup_3d_plot(self):
        """初始化 3D 绘图窗口，设置格式和交互功能"""
        self.ax.clear()
        
        # 设置默认视角（仰角和方位角）
        self.ax.view_init(elev=30, azim=45)
        
        # 绘制世界坐标系的基准坐标帧
        self.plot_coordinate_frame(np.eye(3), np.zeros(3), scale=0.5, label='base')
        
        # 优化坐标轴的标签格式
        self.ax.set_xlabel('X', fontsize=12, labelpad=10)
        self.ax.set_ylabel('Y', fontsize=12, labelpad=10)
        self.ax.set_zlabel('Z', fontsize=12, labelpad=10)
        
        # 设置三个轴的比例一致，并固定显示范围，防止拖拽时画面跳动
        self.ax.set_box_aspect([1, 1, 1])
        self.ax.set_xlim([-2, 2])
        self.ax.set_ylim([-2, 2])
        self.ax.set_zlim([-2, 2])
        
        # 添加网格线、标题和图例
        self.ax.grid(True, linestyle='--', alpha=0.3)
        self.ax.set_title('Camera Trajectory Visualization', fontsize=14, pad=20)
        self.ax.tick_params(labelsize=10)
        self.ax.legend(['Trajectory'])
        
        # 绑定 matplotlib 窗口的鼠标交互事件（用于改变观察视角）
        self.fig.canvas.mpl_connect('button_press_event', self.on_mouse_click)
        self.fig.canvas.mpl_connect('scroll_event', self.on_scroll)
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        
        # 自动调整子图参数
        plt.tight_layout()

    def on_mouse_click(self, event):
        """处理 matplotlib 窗口中的鼠标点击事件（用于旋转视角）"""
        if event.inaxes == self.ax:
            self.last_mouse_pos = (event.xdata, event.ydata)

    def on_scroll(self, event):
        """处理 matplotlib 窗口中的滚轮事件（用于缩放）"""
        if event.inaxes == self.ax:
            # 获取当前坐标轴范围
            x_min, x_max = self.ax.get_xlim()
            y_min, y_max = self.ax.get_ylim()
            z_min, z_max = self.ax.get_zlim()
            
            # 设置缩放因子：向上滚缩小(0.9)，向下滚放大(1.1)
            zoom_factor = 0.9 if event.button == 'up' else 1.1
            
            # 应用缩放
            self.ax.set_xlim([x_min * zoom_factor, x_max * zoom_factor])
            self.ax.set_ylim([y_min * zoom_factor, y_max * zoom_factor])
            self.ax.set_zlim([z_min * zoom_factor, z_max * zoom_factor])
            
            plt.draw()

    def on_mouse_move(self, event):
        """处理 matplotlib 窗口中按住左键移动鼠标的事件（用于旋转视角）"""
        if event.inaxes == self.ax and hasattr(self, 'last_mouse_pos') and event.button == 1:
            if self.last_mouse_pos:
                dx = event.xdata - self.last_mouse_pos[0]
                dy = event.ydata - self.last_mouse_pos[1]
                
                # 根据鼠标移动距离更新仰角和方位角
                curr_elev = self.ax.elev
                curr_azim = self.ax.azim
                
                self.ax.view_init(elev=curr_elev - dy*0.5,
                                  azim=curr_azim - dx*0.5)
                
                plt.draw()
            
            self.last_mouse_pos = (event.xdata, event.ydata)

    def plot_coordinate_frame(self, R, t, scale=0.2, label=None):
        """在 3D 图中绘制由旋转矩阵 R 和平移向量 t 定义的坐标系"""
        colors = ['r', 'g', 'b']
        for i, color in enumerate(colors):
            axis = scale * R[:, i]
            # 绘制带有方向的箭头
            self.ax.quiver(t[0], t[1], t[2],
                         axis[0], axis[1], axis[2],
                         color=color, alpha=0.8)
        if label:
            self.ax.text(t[0], t[1], t[2], label)

    def update_trajectory_plot(self, camera_info):
        """更新轨迹图，添加最新的相机位姿并应用更好的样式"""
        T = camera_info["T"].detach().cpu().numpy()
        R = camera_info["R"].detach().cpu().numpy()
        
        # 记录最新的相机位姿
        self.camera_positions.append(T)
        self.camera_orientations.append(R)
        
        # 清空画布并重新初始化基础设置
        self.ax.clear()
        self.setup_3d_plot()
        
        # 绘制历史轨迹线和轨迹点
        positions = np.array(self.camera_positions)
        if len(positions) > 1:
            self.ax.plot3D(positions[:, 0], positions[:, 1], positions[:, 2], 
                          'k--', alpha=0.5, linewidth=2, label='Camera Path')
            
            # Add points along trajectory
            self.ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2], 
                           c='blue', s=30, alpha=0.5)
        
        # 绘制当前相机的局部坐标系
        self.plot_coordinate_frame(R, T, scale=0.2, label='camera')
        
        # 保持更新过程中的视角不变
        if hasattr(self, 'ax_elev') and hasattr(self, 'ax_azim'):
            self.ax.view_init(elev=self.ax_elev, azim=self.ax_azim)
        
        # Store current view angle
        self.ax_elev = self.ax.elev
        self.ax_azim = self.ax.azim
        
        plt.draw()
        plt.pause(0.001)  # 短暂暂停以刷新图像

    def act(self, obs_dict: Dict[str, np.ndarray]) -> np.ndarray:
        """核心交互函数：接收观测数据，处理输入，返回控制动作"""
        current_image = obs_dict["wrist_rgb"]
        depth_image = obs_dict["depth"]
        camera_info = obs_dict["camera_info"]

        # 优先处理 Pygame 窗口中的事件（主要用于键盘按键）
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                cv2.destroyAllWindows()
                exit()
            # Add specific key event handling
            elif event.type == pygame.KEYDOWN:
                print(f"Key pressed: {event.key}")  # 调试输出
                # 按 's' 键开始记录保存图像数据
                if event.key == pygame.K_s:
                    if not self.is_saving:
                        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                        self.save_dir = os.path.join('servoing_data', timestamp)
                        os.makedirs(self.save_dir, exist_ok=True)
                        print(f"Started saving images to {self.save_dir}")
                        self.is_saving = True
                        self.save_counter = 0
                # 按 'q' 键停止保存
                elif event.key == pygame.K_q:
                    if self.is_saving:
                        print(f"Stopped saving images. Saved {self.save_counter} images.")
                        self.is_saving = False

        # 下面两行由于某些原因被原作者注释掉了，原本用于在 OpenCV 中显示画面
        pass # cv2.imshow(self.window_name, cv2.cvtColor(current_image, cv2.COLOR_BGR2RGB))
        pass # cv2.waitKey(1)

        # 初始化本帧的平移速度和角速度
        vel = np.zeros(3)
        ang_vel = np.zeros(3)

        # 绑定 OpenCV 窗口的鼠标回调函数，并将当前帧的信息传入
        cv2.setMouseCallback(self.window_name, self.handle_cv2_mouse, 
                           param=(current_image, depth_image, camera_info))

        # 根据 OpenCV 窗口中的鼠标拖拽计算运动增量
        if self.cv2_mouse_down and self.cv2_last_mouse_pos is not None:
            current_pos = np.array([self.cv2_current_x, self.cv2_current_y])
            delta = current_pos - self.cv2_last_mouse_pos
            
            if hasattr(self, 'z_mode') and self.z_mode:
                # Z轴控制模式 (按住 Shift + 拖拽): 上下移动鼠标改变高度
                vel[2] = -delta[1] * self.z_sensitivity  # Direct z velocity instead of accumulation
            elif hasattr(self, 'rotation_mode') and self.rotation_mode:
                # 旋转控制模式 (按住 Ctrl + 拖拽)
                ang_vel[0] = -delta[1] * self.rotation_sensitivity
                ang_vel[1] = delta[0] * self.rotation_sensitivity
            else:
                # XY平面平移控制模式 (直接拖拽)
                vel[0] = delta[0] * self.position_sensitivity
                vel[1] = -delta[1] * self.position_sensitivity
            
            self.cv2_last_mouse_pos = current_pos

        # 更新 Pygame UI 面板的视觉显示
        self.screen.fill((200, 255, 200) if self.is_saving else (255, 255, 255))
        
        # 在 UI 上绘制当前的控制模式文本
        mode_text = "ROTATION" if pygame.key.get_mods() & pygame.KMOD_CTRL else "POSITION"
        if pygame.key.get_mods() & pygame.KMOD_ALT:
            mode_text = "POINT SELECT"
        if self.is_saving:
            mode_text += " (SAVING)"
        font = pygame.font.Font(None, 36)
        text = font.render(mode_text, True, (0, 0, 0))
        self.screen.blit(text, (10, 10))
        
        # 用矩形条来指示当前 Z 轴的速度大小和方向（绿正红负）
        z_color = (0, 255, 0) if vel[2] > 0 else (255, 0, 0)
        pygame.draw.rect(self.screen, z_color, (350, 200, 20, int(vel[2] * 1000)))
        
        # 将速度和角速度的数值渲染在 UI 上
        vel_text = f"Vel: {vel[0]:.3f}, {vel[1]:.3f}, {vel[2]:.3f}"
        ang_text = f"Ang: {ang_vel[0]:.3f}, {ang_vel[1]:.3f}, {ang_vel[2]:.3f}"
        vel_surface = font.render(vel_text, True, (0, 0, 0))
        ang_surface = font.render(ang_text, True, (0, 0, 0))
        self.screen.blit(vel_surface, (10, 50))
        self.screen.blit(ang_surface, (10, 90))

        # 更新相机 3D 轨迹图
        self.update_trajectory_plot(obs_dict["camera_info"])
        
        pygame.display.flip()  # 刷新 Pygame 窗口

        # 如果处于保存模式，将当前图像帧保存到磁盘
        if self.is_saving:
            img_path = os.path.join(self.save_dir, f'frame_{self.save_counter:06d}.png')
            cv2.imwrite(img_path, cv2.cvtColor(current_image, cv2.COLOR_BGR2RGB))
            self.save_counter += 1

        # 返回生成的 6DoF 动作命令（附带被点击的三维点数据）
        return [vel[0], -vel[1], -vel[2], 
                        ang_vel[0], ang_vel[1], ang_vel[2], self.clicked_points_3d]
        # return [0.0, 0.0, 0.0, 0.0, 0.0, 0.05, self.clicked_points_3d]

    def handle_cv2_mouse(self, event, x, y, flags, param):
        """统一处理 OpenCV 图像窗口中的鼠标事件（包括移动控制和像素点选择）"""
        self.cv2_current_x = x
        self.cv2_current_y = y
        
        # 提取 OpenCV 鼠标事件的修饰键状态
        ctrl_pressed = flags & cv2.EVENT_FLAG_CTRLKEY
        alt_pressed = flags & cv2.EVENT_FLAG_ALTKEY
        shift_pressed = flags & cv2.EVENT_FLAG_SHIFTKEY
        
        if event == cv2.EVENT_LBUTTONDOWN:
            if alt_pressed:
                # Alt + 单击：进入点选模式，选择图像中的某个像素并计算其 3D 坐标
                print(f"Selected point at: {x}, {y}")
                self.clicked_points.append((x, y))
                self.mouse_clicked = True
                current_image, depth_image, camera_info = param
                self.get_point_cloud(depth_image, current_image, camera_info, self.clicked_points)
            else:
                # 否则进入运动控制模式（记录按下时的起始坐标和模式）
                self.cv2_mouse_down = True
                self.cv2_last_mouse_pos = np.array([x, y])
                self.rotation_mode = ctrl_pressed
                self.z_mode = shift_pressed
        
        elif event == cv2.EVENT_LBUTTONUP:
            # 松开鼠标左键，结束运动控制
            self.cv2_mouse_down = False
            self.cv2_last_mouse_pos = None

    def get_point_cloud(self, depth_image, current_image, camera_info, clicked_points):
        """利用深度图和相机内外参，将 2D 图像反投影(Unproject)重建为 3D 点云，并在 3D 空间标记用户点击的点"""

        print('in get_point_cloud function')
        # Unproject the image to 3D space
        depth = depth_image.squeeze(0)
        # depth = depth.detach().cpu().numpy()

        # 获取相机的外参（T, R）和内参（FoV, 分辨率）以及世界到视图的变换矩阵
        T = camera_info["T"].detach().cpu().numpy()  # Translation vector
        R = camera_info["R"].detach().cpu().numpy()  # Rotation matrix
        FoVx = camera_info["FoVx"]
        FoVy = camera_info["FoVy"]
        image_width = camera_info["image_width"]
        image_height = camera_info["image_height"]
        camera_center = camera_info["camera_center"].detach().cpu().numpy()
        world_view_transform = camera_info["world_view_transform"].detach().cpu().numpy()

        # 数据类型统一转换为 float32
        T = T.astype(np.float32)
        R = R.astype(np.float32)
        camera_center = camera_center.astype(np.float32)
        world_view_transform = world_view_transform.astype(np.float32)

        # 根据视场角(FOV)计算相机的焦距 (fx, fy) 和光心 (cx, cy)
        fx = (image_width / 2) / np.tan(FoVx / 2)
        fy = (image_height / 2) / np.tan(FoVy / 2)
        cx = image_width / 2
        cy = image_height / 2

        # 创建基于像素坐标系的网格 (Grid)
        y, x = np.meshgrid(np.arange(image_height), np.arange(image_width), indexing='ij')
        
        # 【反投影】利用针孔相机模型，将 2D 像素坐标和深度(Z)转换为相机坐标系下的 3D 坐标
        z = depth
        x = (x - cx) * z / fx
        y = (y - cy) * z / fy

        # 将 x, y, z 堆叠为坐标点集
        points = np.stack([x, y, z], axis=-1)
        points = points.reshape(-1, 3)

        # 转换为齐次坐标系 (X, Y, Z, 1)，通过世界-视图逆矩阵变换到【世界坐标系】
        homogeneous_points = np.concatenate([points, np.ones((points.shape[0], 1))], axis=1)
        print('world_view_transform', world_view_transform.shape)
        print('np.linalg.inv(world_view_transform)', np.linalg.inv(world_view_transform))
        points = (homogeneous_points @ np.linalg.inv(world_view_transform))[:, :3]

        # 实例化 Open3D 的 PointCloud 对象并导入点坐标
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        # 如果提供了 RGB 图像，将其映射为点云的颜色
        if current_image is not None:
            colors = current_image.reshape(-1, 3) / 255.0  # 归一化到 [0, 1] 范围
            pcd.colors = o3d.utility.Vector3dVector(colors)

        # 处理用户鼠标点击的最后一个特定点位
        if self.mouse_clicked:
            x, y = clicked_points[-1]  # 获取最新的 2D 像素点
            depth_val = depth[y, x]
            
            # 单独计算该点击点在相机坐标系中的 3D 坐标
            X = (x - cx) * depth_val / fx
            Y = (y - cy) * depth_val / fy
            Z = depth_val
            
            # 同样转换到世界坐标系并记录
            click_point = np.array([X, Y, Z, 1])  # Make homogeneous
            world_point = (click_point @ np.linalg.inv(world_view_transform))[:3]  # Transform and get xyz
            self.clicked_points_3d.append(world_point)  # Store the world coordinates


        # 数据清洗：过滤掉深度绝对值过大（Z > 10 或 Z < -10）的异常点/噪点
        points = pcd.points
        colors = pcd.colors
        points = np.array(points)
        colors = np.array(colors)
        colors = colors[(points[:, 2] < 10) & (points[:, 2] > -10)]
        points = points[(points[:, 2] < 10) & (points[:, 2] > -10)]
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)


        # 为所有被用户记录的点击点创建红色的球体模型以便于可视化
        geometries = [pcd]
        for world_point in self.clicked_points_3d:
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.1)
            sphere.translate(world_point)
            sphere.paint_uniform_color([1, 0, 0])
            geometries.append(sphere)

        # 弹出 Open3D 窗口渲染带标记点的高保真 3D 点云
        o3d.visualization.draw_geometries(geometries)

        return pcd


if __name__ == "__main__":
    demo_agent = InterfaceAgent()
    obs = {"wrist_rgb": np.zeros((1, 1, 3, 240, 320))}  # 用于测试的虚拟图像数据

    running = True
    while running:
        action = demo_agent.act(obs)
        print("Action:", action)
