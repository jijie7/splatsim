# 对齐、分割、绑定高斯与CAD模型

# 输入：
#   训练好的高斯模型（model_path 下的 .ply）
#   机械臂 CAD 模型（urdf_path 下的 .urdf）
#   预先算好的对齐矩阵（transformation_matrix，yaml 里）
#   拍照时的初始姿态（joint_states，yaml 里）
# 输出：
#   .npy 标签文件：高斯球与连杆的绑定关系（存入 data/labels_path/）。
#   （更新）objects.yaml：物理边界
#   _pcd.ply 骨架点云文件：代码把 URDF 的深度点云也保存成了一个文件（存入 data/pcds_path/），但这仅仅是为了让你用 MeshLab 看看 KNN 学的骨架对不对，后续仿真完全用不到它。
import os
from argparse import ArgumentParser, Namespace

import pybullet as p
import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
from sklearn.neighbors import KNeighborsClassifier
import argparse
import torch
import yaml
# 下面这些是 3DGS 官方库中的模块，用于加载和解析 .ply 高斯模型
from gaussian_splatting.scene import Scene
from gaussian_splatting.arguments import ModelParams, Namespace
from gaussian_splatting.gaussian_renderer import GaussianModel
# 自定义的相机工具，用于从 PyBullet 渲染深度并转换成点云
from splatsim.utils.cameras import get_overall_pcd

# ==========================================
# 辅助类：用于美化 YAML 文件的输出格式（保持矩阵的可读性）
# ==========================================
class FlowStyleMatrixDumper(yaml.SafeDumper):
    def represent_sequence(self, tag, sequence, flow_style=None):
        """
        如果 sequence 里的每个元素都是列表，我们将其视为矩阵，
        外部列表使用 block 格式，内部列表使用 flow (同行) 格式。
        """
        if all(isinstance(item, list) for item in sequence) and len(sequence) > 0:
            # Outer list in block style
            node = super(FlowStyleMatrixDumper, self).represent_sequence(
                tag, sequence, flow_style=False
            )
            # Force each child (inner list) to be flow-style
            for child in node.value:
                child.flow_style = True
            return node
        else:
            return super(FlowStyleMatrixDumper, self).represent_sequence(
                tag, sequence, flow_style=flow_style
            )

# ==========================================
# 辅助函数：在 Open3D 中创建可视化窗口
# ==========================================
def create_window(app, title, geometry_list, x, y):
    w = app.create_window(title, 800, 600, x, y)
    scene = gui.SceneWidget()
    scene.scene = rendering.Open3DScene(w.renderer)
    for i, geometry in enumerate(geometry_list):
        scene.scene.add_geometry(f"geometry_{i}", geometry, rendering.MaterialRecord())
    bounds = geometry_list[0].get_axis_aligned_bounding_box()
    scene.setup_camera(60, bounds, bounds.get_center())
    w.add_child(scene)

def main(args):

    # 加载机器人的配置文件 (包含了 URDF 路径、对齐矩阵、包围盒等)
    with open("./configs/object_configs/objects.yaml", "r") as file:
        object_configs = yaml.safe_load(file)

    # 输出文件夹
    if not os.path.exists("data/labels_path"):
        os.makedirs("data/labels_path", exist_ok=True)
    if not os.path.exists("data/pcds_path"):
        os.makedirs("data/pcds_path", exist_ok=True)

    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)

    # 获取 3DGS 模型(.ply)的路径
    source_path = object_configs[args.robot_name]["source_path"]
    if not os.path.exists(source_path):
        raise FileNotFoundError(f"Source path not found: {source_path}")
    model_path = object_configs[args.robot_name]["model_path"] # 只用到了这个高斯模型
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model path not found: {model_path}")
    
    # 配置并加载 3DGS 模型
    dataset = model.extract(
        Namespace(
            sh_degree=3,
            # TODO get these from the object config
            source_path=source_path,
            model_path=model_path,
            images="images",
            depths="",
            resolution=-1,
            white_background=False,
            train_test_exp=False,
            data_device="cuda",
            eval=False,
        )
    )
    gaussians = GaussianModel(dataset.sh_degree)
    # 【第一步：提取高斯点云】
    # 这会把 .ply 文件加载到内存中
    scene = Scene(
        dataset, gaussians, load_iteration=-1, shuffle=False, train_cam_indices=[0], test_cam_indices=[0],
    )
    # 提取高斯模型的 XYZ 坐标，转换成 numpy 数组和 Open3D 点云格式
    robot_xyz = gaussians.get_xyz.cpu().detach().numpy()
    pcd_splat = o3d.geometry.PointCloud()
    pcd_splat.points = o3d.utility.Vector3dVector(robot_xyz)

    # 获取机器人的 URDF 路径和初始关节角度
    robot_path = object_configs[args.robot_name]["urdf_path"][0]
    initial_joint_positions = object_configs[args.robot_name]['joint_states'][0]

    # 连接 PyBullet 引擎
    physicsClient = p.connect(p.GUI)
    p.setGravity(0, 0, -9.8)
    p.setRealTimeSimulation(1)

    # 加载机器人的 URDF 模型到指定位置
    base_position = object_configs[args.robot_name]["base_position"][0]
    robot_id = p.loadURDF(robot_path, useFixedBase=True, basePosition=base_position)

    # 【第二步：重置机器人的各个关节到初始状态 (与 3DGS 模型的姿态一致)】
    joint_states = initial_joint_positions
    num_joints = p.getNumJoints(robot_id)
    for joint_index, joint_state in enumerate(joint_states):
        if joint_index >= num_joints:
            print(f"Warning: More joint indexes provided ({joint_index + 1}) than available joints ({num_joints}). Skipping excess joint states.")
            break
        # Set the joint state for the robot
        p.resetJointState(robot_id, joint_index, joint_state)

    #get number of links in the object
    num_links = p.getNumJoints(robot_id)

    link_pcds = []
    link_labels = []

    # 【第三步：在仿真中生成真实的连杆深度点云】
    # 先把机器人的所有连杆变成全透明 (不可见)
    for link_index in range(-1, num_links):
        p.changeVisualShape(robot_id, link_index, rgbaColor=[1, 1, 1, 0])

    # 遍历机器人的每一个连杆 (-1 代表 Base 连杆)
    for link_index in range(-1, num_links):

        for link_index_1 in range(-1, num_links):
            if link_index_1 == link_index:
                # 轮到当前连杆时，让它变得可见
                p.changeVisualShape(robot_id, link_index_1, rgbaColor=[1, 1, 1, 1])
            else:
                p.changeVisualShape(robot_id, link_index_1, rgbaColor=[1, 1, 1, 0])

        # 在 PyBullet 中拍摄此刻的画面并获取深度点云（之后让高斯点云与深度点云进行距离计算）。
        # 因为此时画面里只有这一个连杆，所以得到的点云必然 100% 属于当前连杆。
        pcd = get_overall_pcd(imgx = 1000, imgy = 1000)
        link_pcds.append(pcd)
        link_labels.append(link_index) # 打上标签



    # 准备 KNN 训练数据
    segmented_points = []
    segmented_labels = []

    for pcd, label in zip(link_pcds, link_labels):
        segmented_points.append(np.asarray(pcd.points))
        segmented_labels.append(np.ones(len(pcd.points)) * label)

    # 把所有连杆的点云和标签拼成一个大的数据集 (X 为坐标，y 为标签)
    X = np.vstack(segmented_points)
    y = np.hstack(segmented_labels)

    # 【第四步：训练 KNN 分类器】
    print('fitting the knn model')
    # 使用 10 个最近邻来训练，这个 KNN 记住了 URDF 在 3D 空间里的骨架分布
    knn = KNeighborsClassifier(n_neighbors=10)
    knn.fit(X, y)
    print('Done fitting the knn model')

    # 可视化 URDF 的点云分割情况并保存
    predictions = knn.predict(X)
    #assign colors to the predictions
    colors = [(np.random.rand(), np.random.rand(), np.random.rand()) for _ in range(num_links)]
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(X)
    pcd_colors = np.array([colors[int(label)] for label in predictions])
    pcd.colors = o3d.utility.Vector3dVector(pcd_colors)
    #save the pcd
    o3d.io.write_point_cloud("data/pcds_path/" + args.robot_name + '_pcd.ply', pcd)
    #visualize the knn predictions
    o3d.visualization.draw_geometries([pcd])

    # 【第五步：根据ICP算好的矩阵，将高斯模型对齐到坐标原点】
    if args.robot_name not in object_configs:
        raise ValueError(f"Robot name {args.robot_name} not found in object_configs, please find the transformation matrix and update the configs/object_configs/objects.yaml file")
    
    # 取出 yaml 中的变换矩阵，将高斯点云移动、旋转，使其与 URDF 的基座坐标系重合
    transformation_matrix = np.array(object_configs[args.robot_name]["transformation"]['matrix'])
    splat_points = np.asarray(pcd_splat.points)
    rotation_matrix = transformation_matrix[0:3, 0:3] # ICP算出的矩阵
    translation_matrix = transformation_matrix[0:3, 3]
    splat_points = np.dot(rotation_matrix, splat_points.T).T + translation_matrix

    # 【第六步：根据 URDF 的最大边界（+容差），把这个包围盒以外的错误高斯点云全部扔掉】
    aabb = (
        (
            np.min(X[:, 0]) + urdf_bbox_adjustment[0][0], # x min
            np.min(X[:, 1]) + urdf_bbox_adjustment[1][0], # y min
            np.min(X[:, 2]) + urdf_bbox_adjustment[2][0], # z min
        ),
        (
            np.max(X[:, 0]) + urdf_bbox_adjustment[0][1], # x max
            np.max(X[:, 1]) + urdf_bbox_adjustment[1][1], # y max
            np.max(X[:, 2]) + urdf_bbox_adjustment[2][1], # z max
        )
    )


    aabb_list = [[float(val) for val in point] for point in aabb]
    #make the aabb_list upto 4 decimal places
    aabb_list = [[round(val, 4) for val in point] for point in aabb_list]

    # 将动态算出的 AABB 回写保存到 YAML 中
    object_configs[args.robot_name]["aabb"]['bounding_box'] = aabb_list
    #properly save the object_configs
    with open("./configs/object_configs/objects.yaml", "w") as file:
        yaml.dump(
            object_configs,
            file,
            Dumper=FlowStyleMatrixDumper,
            sort_keys=False,
            default_flow_style=False
        )

    print('aabb of the robot', aabb_list)
    print('splat points', splat_points.shape)

    # 根据 AABB 裁剪高斯点云
    splat_points = torch.from_numpy(splat_points).to(device='cuda')
    condition = (splat_points[:, 0] > aabb_list[0][0]) & (splat_points[:, 0] < aabb_list[1][0]) & (splat_points[:, 1] > aabb_list[0][1]) & (splat_points[:, 1] < aabb_list[1][1]) & (splat_points[:, 2] > aabb_list[0][2]) & (splat_points[:, 2] < aabb_list[1][2])
    condition = torch.where(condition)[0]
    splat_points = splat_points[condition]
    print('splat points', splat_points.shape)
    splat_points = splat_points.cpu().numpy()

    # 【第七步：3DGS 绑定连杆】
    # 让之前训练好的 KNN 来看现在的 3DGS 点云。
    # 根据空间位置，判断每一个高斯点离 URDF 的哪一个连杆最近，就把它归属于哪个连杆。
    splat_labels = knn.predict(splat_points)

    # ==========================================
    # 可视化与保存结果
    # ==========================================
    pcd_colors = np.array([colors[int(label)] for label in splat_labels])
    #create new pcd with the splat points and colors
    new_pcd = o3d.geometry.PointCloud()
    new_pcd.points = o3d.utility.Vector3dVector(splat_points)
    new_pcd.colors = o3d.utility.Vector3dVector(pcd_colors)

    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)

    # 弹窗显示并排对比：左边是 URDF 的点，右边是被切分上色的 3DGS 的点
    gui.Application.instance.initialize()
    # Combine geometries
    pcd_with_frame = [pcd, coordinate_frame]
    new_pcd_with_frame = [new_pcd, coordinate_frame]
    # Register windows
    create_window(gui.Application.instance, "Original Point Cloud", pcd_with_frame, 50, 50)
    create_window(gui.Application.instance, "New Point Cloud", new_pcd_with_frame, 900, 50)
    # Run app (blocks until all windows closed)
    gui.Application.instance.run()

    # 【最重要的一步】：把每个高斯点对应的连杆标签，存为 .npy 文件。
    # 以后每次渲染，代码都会读这个文件来让高斯点和关节绑定。
    labels_fn = f"data/labels_path/{args.robot_name}_labels.npy"
    print(f"Saving labels to numpy file {labels_fn}...")
    np.save(labels_fn, splat_labels)

    # #run the simulation
    # print("Running simulation...")
    # while True:
    #     p.stepSimulation()  

    

if __name__ == '__main__':
    #argument parser
    parser = argparse.ArgumentParser()
    parser.add_argument('--robot_name', type=str, default='robot_iphone')

    #parse the arguments
    args = parser.parse_args()

    main(args=args)
