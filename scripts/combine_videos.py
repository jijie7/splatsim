import cv2

def main():
    video1_path = 'image_video.mp4'  # 高斯视频 (640x480)
    video2_path = 'mesh_video.mp4'   # 网格视频 (640x480)
    output_path = 'combined_video.mp4' 

    cap1 = cv2.VideoCapture(video1_path)
    cap2 = cv2.VideoCapture(video2_path)

    if not cap1.isOpened() or not cap2.isOpened():
        print("错误：无法打开其中一个视频文件。")
        return

    fps = cap1.get(cv2.CAP_PROP_FPS)
    
    # 强制将左右画面的单侧标准尺寸设为 640x480
    target_w, target_h = 640, 480
    # 合成后的分辨率严格锁定为 1280x480
    out_w = target_w * 2
    out_h = target_h

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (out_w, out_h))
    
    if not out.isOpened():
        print("\n致命错误：初始化 VideoWriter 失败，请检查写入权限。")
        return

    print(f"正在合成左右对比视频... 输出分辨率将严格保持为: {out_w}x{out_h}")
    frame_count = 0

    while True:
        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()

        if not ret1 or not ret2:
            break

        # 为确保万无一失，哪怕视频读取存在轻微解码偏差，也强行对齐尺寸
        frame1 = cv2.resize(frame1, (target_w, target_h))
        frame2 = cv2.resize(frame2, (target_w, target_h))

        # 水平拼接: 640 + 640 = 1280 宽度
        combined_frame = cv2.hconcat([frame1, frame2])
        out.write(combined_frame)
        frame_count += 1

    cap1.release()
    cap2.release()
    out.release()
    print(f"🎉 完美 1280x480 左右对比视频合成完毕！共处理 {frame_count} 帧，保存为: {output_path}")

if __name__ == "__main__":
    main()
