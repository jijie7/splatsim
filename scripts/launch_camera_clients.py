# 测试相机是否正常工作的排障工具
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import tyro

from gello.zmq_core.camera_node import ZMQClientCamera


@dataclass
class Args:
    ports: Tuple[int, ...] = (5000,) # 要监听的端口，默认看 5000 端口（通常是第一个相机）
    hostname: str = "127.0.0.1"
    # hostname: str = "128.32.175.167"


def main(args):
    cameras = []
    import cv2

    images_display_names = []
    # 根据传入的端口列表，初始化对应的 ZMQ 客户端去连接相机后端
    for port in args.ports:
        cameras.append(ZMQClientCamera(port=port, host=args.hostname))
        images_display_names.append(f"image_{port}")
        # 创建 OpenCV 图像显示窗口
        cv2.namedWindow(images_display_names[-1], cv2.WINDOW_NORMAL)

    # 开启无限循环，实时获取画面
    while True:
        
        for display_name, camera in zip(images_display_names, cameras):
            # 从 ZMQ 客户端读取最新一帧的 彩色图 (image) 和 深度图 (depth)
            image, depth = camera.read()
            # BGR 转 RGB (OpenCV 默认读入是 BGR，为了正常显示色彩需要转换)
            image =cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            # 将单通道的深度图堆叠成 3 通道，为了能和彩色图拼在一起显示
            stacked_depth = np.dstack([depth, depth, depth]).astype(np.uint8)

        # 水平拼接彩色图和深度图 (左边彩色，右边深度)
        image_depth = cv2.hconcat([image[:, :, ::-1], stacked_depth])
        pass # cv2.imshow(display_name, image)
        pass # cv2.waitKey(1)


if __name__ == "__main__":
    main(tyro.cli(Args))
