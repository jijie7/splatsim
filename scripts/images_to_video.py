import cv2
import os
import glob

def main():
    # 1. 设定高斯图片所在的文件夹路径
    image_folder = '/data/fengmj/data/splatsim/bc_data/orange_on_plate/007/wrist' # 替换为实际高斯图片路径
    video_name = 'base_video.mp4'

    images = sorted(glob.glob(os.path.join(image_folder, "*.png")))
    if not images:
        print(f"在文件夹 '{image_folder}' 中未找到图片！请检查路径。")
        return

    # 2. 强制指定输出为标准的 640x480 分辨率，绝不依赖原始照片大小
    target_w, target_h = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(video_name, fourcc, 20.0, (target_w, target_h))

    print(f"正在将 {len(images)} 张高斯图片标准化并合成 {target_w}x{target_h} 视频...")
    
    # 3. 将图片逐帧强行 resize 并写入视频
    for image in images:
        frame = cv2.imread(image)
        frame_resized = cv2.resize(frame, (target_w, target_h))
        video.write(frame_resized)

    video.release()
    print(f"🎉 视频合成完毕！已保存为: {video_name}")

if __name__ == "__main__":
    main()