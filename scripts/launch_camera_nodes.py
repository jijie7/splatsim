# 启动机器人的物理相机
from dataclasses import dataclass
from multiprocessing import Process

import tyro

# 导入 RealSense 相机驱动接口和 ZMQ 相机服务端
from gello.cameras.realsense_camera import RealSenseCamera, get_device_ids
from gello.zmq_core.camera_node import ZMQServerCamera


@dataclass
class Args:
    hostname: str = "127.0.0.1"
    # hostname: str = "128.32.175.167"

# 启动单个相机后端的函数
def launch_server(port: int, camera_id: int, args: Args):
    # 初始化指定 ID 的物理相机
    camera = RealSenseCamera(camera_id)
    # 将相机数据封装进 ZMQ 服务端，对外通过指定端口广播画面
    server = ZMQServerCamera(camera, port=port, host=args.hostname)
    print(f"Starting camera server on port {port}")
    server.serve()  # 启动持续监听和广播数据的服务


def main(args):
    import sys
    # 获取命令行传入的特定设备 ID (如果有的话)
    if len(sys.argv) > 1:
        device_id = int(sys.argv[1])
    else :
        device_id = 0
    
    # 自动获取当前电脑上插着的所有 RealSense 相机 ID
    ids = get_device_ids()
    camera_port = 5000
    camera_servers = []
    # 为每一个插在电脑上的物理相机，单独开一个 Python 进程 (Process)
    for camera_id in ids:
        # start a python process for each camera
        print(f"Launching camera {camera_id} on port {camera_port}")
        # 将不同的相机分配到递增的端口上，例如：腕部相机=5000，基座相机=5001
        camera_servers.append(
            Process(target=launch_server, args=(camera_port, camera_id, args))
        )
        camera_port += 1

    # 启动所有相机后台进程
    for server in camera_servers:
        server.start()


if __name__ == "__main__":
    main(tyro.cli(Args))
