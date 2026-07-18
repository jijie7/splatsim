import torch
import torchvision.transforms as T
from PIL import Image
import os

def apply_2d_augmentations(image_path, output_path, noise_std=0.1, erase_prob=1.0):
    """
    读取原始渲染图像，依次叠加高斯噪声和随机擦除，并保存结果。
    """
    if not os.path.exists(image_path):
        print(f"错误: 找不到文件 {image_path}")
        return

    # 1. 读取原图并转换为 PyTorch Tensor (数值范围自动归一化到 0.0 - 1.0)
    img = Image.open(image_path).convert('RGB')
    to_tensor = T.ToTensor()
    tensor_img = to_tensor(img)

    # 2. 添加高斯噪声 (Gaussian Noise)
    # 模拟真实相机传感器在复杂光影下的噪点
    noise = torch.randn_like(tensor_img) * noise_std
    noisy_tensor = tensor_img + noise
    
    # 必须将像素值限制回 0.0 到 1.0 的合法区间，防止溢出导致图像失真
    noisy_tensor = torch.clamp(noisy_tensor, 0.0, 1.0)

    # 3. 随机擦除 (Random Erasing)
    # 模拟机器人在操作时，机械臂或外界物体带来的视线遮挡
    # p=erase_prob: 触发概率，这里设为1.0以确保生成展示图时必定触发
    # scale=(0.02, 0.15): 擦除面积占全图的比例范围
    # value=0: 用黑色块进行遮挡（也可填入随机RGB值）
    random_eraser = T.RandomErasing(p=erase_prob, scale=(0.05, 0.2), ratio=(0.3, 3.3), value=0)
    
    # RandomErasing 默认期望输入形状为 (B, C, H, W)，所以我们需要增加一个 Batch 维度再压缩掉
    noisy_tensor = noisy_tensor.unsqueeze(0) 
    augmented_tensor = random_eraser(noisy_tensor)
    augmented_tensor = augmented_tensor.squeeze(0)

    # 4. 将处理后的 Tensor 转回 PIL Image 并保存
    to_image = T.ToPILImage()
    final_img = to_image(augmented_tensor)
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    final_img.save(output_path)
    print(f"✅ 成功生成增强图像并保存至: {output_path}")

if __name__ == "__main__":
    # ================= 使用示例 =================
    # 请将下面的路径替换为你实际跑通的高斯渲染回放图片的路径
    
    input = "/data/fengmj/data/splatsim/bc_data/banana_gello/000/images_1/base_rgb_00001.png"
    output = "augmented.png"
    apply_2d_augmentations(input, output, noise_std=0.15)
