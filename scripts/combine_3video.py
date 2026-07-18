import cv2

def main():
    # 1. 设置三个视频的路径
    video1_path = 'wrist_video.mp4'  # 左侧视频 (需要旋转并保持比例)
    video2_path = 'base_video.mp4'   # 中间视频 (640x480)
    video3_path = 'mesh_video.mp4'   # 右侧视频 (640x480)
    output_path = 'combined_3_videos.mp4' 

    cap1 = cv2.VideoCapture(video1_path)
    cap2 = cv2.VideoCapture(video2_path)
    cap3 = cv2.VideoCapture(video3_path)

    if not all([cap1.isOpened(), cap2.isOpened(), cap3.isOpened()]):
        print("错误：无法打开视频文件。")
        return

    fps = cap1.get(cv2.CAP_PROP_FPS)
    
    # --- 关键尺寸计算 ---
    target_h = 480  # 统一高度
    standard_w = 640 # 中间和右侧视频的宽度
    
    # 视频1旋转后的计算：
    # 旋转后是 480w x 640h，缩放到高度480，则宽度 = 480 * (480/640) = 360
    v1_new_w = 360 
    
    # 最终视频总宽度 = 360 + 640 + 640 = 1640
    out_w = v1_new_w + standard_w + standard_w
    out_h = target_h

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (out_w, out_h))
    
    print(f"正在合成视频... 视频1旋转后宽度缩减为 {v1_new_w}")
    print(f"输出总分辨率: {out_w}x{out_h}")

    frame_count = 0
    while True:
        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()
        ret3, frame3 = cap3.read()

        if not all([ret1, ret2, ret3]):
            break

        # --- 处理视频 1：旋转并等比例缩放 ---
        # 旋转 90 度：变为 480x640
        frame1 = cv2.rotate(frame1, cv2.ROTATE_90_CLOCKWISE)
        # 缩放到 360x480 (保持了旋转后的比例)
        frame1 = cv2.resize(frame1, (v1_new_w, target_h))

        # --- 处理视频 2 和 3：标准缩放 ---
        frame2 = cv2.resize(frame2, (standard_w, target_h))
        frame3 = cv2.resize(frame3, (standard_w, target_h))

        # 水平拼接：OpenCV 的 hconcat 支持宽度不同的图片，只要高度一致即可
        combined_frame = cv2.hconcat([frame1, frame2, frame3])
        
        out.write(combined_frame)
        frame_count += 1

        if frame_count % 30 == 0:
            print(f"已处理 {frame_count} 帧...")

    cap1.release()
    cap2.release()
    cap3.release()
    out.release()
    print(f"🎉 合成完毕！左侧视频已旋转且未变形。保存为: {output_path}")

if __name__ == "__main__":
    main()