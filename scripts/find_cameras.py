# 视角扫描器：遍历 3DGS 模型的所有训练相机视角，并渲染出图像供挑选
import os
import torch
import cv2
import numpy as np
from argparse import ArgumentParser, Namespace

# 导入 3DGS 核心组件
from gaussian_splatting.gaussian_renderer import GaussianModel, render
from gaussian_splatting.arguments import ModelParams, PipelineParams
from gaussian_splatting.scene import Scene

def main():
    print("🚀 开始初始化 3DGS 模型，准备扫描相机视角...")
    
    # 1. 强制使用第一张显卡，防止显存冲突
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    
    # 2. 从你的 objects.yaml 中提取的路径配置
    source_path = "/data/fengmj/data/splatsim/test_data/robot_iphone"
    model_path = "/data/fengmj/data/splatsim/output/robot_iphone"
    
    # 创建输出文件夹
    output_dir = "camera_sweep_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # 3. 设置 3DGS 参数 (完全复刻 sim_robot_pybullet_base.py 的底层逻辑)
    parser = ArgumentParser(description="Camera Sweep Parameters")
    pipeline = PipelineParams(parser)
    model = ModelParams(parser, sentinel=True)
    
    # 伪造一个配置空间
    dataset = model.extract(
        Namespace(
            sh_degree=3,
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
    
    # 4. 加载高斯模型 (这一步会自动读取 point_cloud.ply)
    gaussians = GaussianModel(dataset.sh_degree)
    
    # 5. 加载场景 (不传入 train_cam_indices，强迫它加载所有的 COLMAP 真实相机！)
    print(f"📂 正在读取 {source_path} 下的所有相机位姿，这可能需要几十秒...")
    cam_scale = 2  # 保持和原代码一致的缩放比例
    scene = Scene(
        dataset,
        gaussians,
        load_iteration=-1,
        shuffle=False,
        resolution_scales=[cam_scale],
    )
    
    # 设置白色背景
    background = torch.tensor([1, 1, 1], dtype=torch.float32, device="cuda")
    
    # 6. 获取所有加载的相机
    all_cameras = scene.getTrainCameras(scale=cam_scale)
    total_cams = len(all_cameras)
    print(f"\n✅ 成功加载了 {total_cams} 个相机视角！")
    
    # 7. 开始遍历渲染（为了省时间，我们每隔 5 个相机抽查一张）
    step = 5
    print(f"📸 开始渲染，每隔 {step} 帧保存一张，请稍候...")
    
    for i in range(0, total_cams, step):
        camera = all_cameras[i]
        
        # 渲染图像
        with torch.no_grad():
            rendering = render(camera, gaussians, pipeline, background)["render"]
        
        # 转换为 OpenCV 格式并保存
        frame = np.transpose(rendering.detach().cpu().numpy(), (1, 2, 0))
        frame = (frame * 255).astype(np.uint8)
        
        # 保存图片，文件名直接就是它的专属 cam_i 数字！
        save_path = os.path.join(output_dir, f"cam_{i:03d}.png")
        cv2.imwrite(save_path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        print(f"  -> 已保存视角: {save_path}")

    print(f"\n🎉 扫描完成！快去打开 {output_dir} 文件夹，挑选你心仪的正前方和正右方图片吧！")
    print("挑选出两张图片后，记住它们文件名上的数字 (比如 125 和 340)！")

if __name__ == "__main__":
    main()