import argparse
import copy
import os
import pickle
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from gello.env import RobotEnv
from gello.zmq_core.robot_node import ZMQClientRobot
from splatsim.agents.policy_agent_6DOF import DiffusionAgent


def to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value.copy()
    return copy.deepcopy(value)


def to_rgb_uint8(image):
    if image is None:
        raise RuntimeError("Received None image")

    if torch.is_tensor(image):
        image = image.detach().cpu().numpy()
    else:
        image = np.asarray(image)

    # CHW -> HWC
    if (
        image.ndim == 3
        and image.shape[0] in (1, 3, 4)
        and image.shape[-1] not in (1, 3, 4)
    ):
        image = np.transpose(image, (1, 2, 0))

    if image.ndim != 3:
        raise RuntimeError(
            f"Expected 3D image, got shape {image.shape}"
        )

    if image.shape[-1] == 4:
        image = image[:, :, :3]

    if image.shape[-1] != 3:
        raise RuntimeError(
            f"Expected RGB image, got shape {image.shape}"
        )

    if np.issubdtype(image.dtype, np.floating):
        if image.size and image.max() <= 1.0:
            image = image * 255.0

    image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def next_episode_directory(output_root):
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    existing_indices = []

    for path in output_root.iterdir():
        if path.is_dir() and path.name.isdigit():
            existing_indices.append(int(path.name))

    episode_index = (
        max(existing_indices) + 1
        if existing_indices
        else 0
    )

    episode_dir = output_root / f"{episode_index:03d}"

    # 绝不覆盖已有 episode。
    episode_dir.mkdir(parents=False, exist_ok=False)

    (episode_dir / "images_1").mkdir()
    (episode_dir / "images_2").mkdir()

    return episode_index, episode_dir


def save_step(
    episode_dir,
    frame_index,
    obs,
    policy_command,
):
    # 和作者 save_frame 的目录约定保持一致：
    # images_1 = wrist
    # images_2 = base
    wrist_rgb = to_rgb_uint8(obs["wrist_rgb"])
    base_rgb = to_rgb_uint8(obs["base_rgb"])

    filename = f"{frame_index:05d}"

    wrist_path = (
        episode_dir
        / "images_1"
        / f"{filename}.png"
    )
    base_path = (
        episode_dir
        / "images_2"
        / f"{filename}.png"
    )

    cv2.imwrite(
        str(wrist_path),
        cv2.cvtColor(
            wrist_rgb,
            cv2.COLOR_RGB2BGR,
        ),
    )

    cv2.imwrite(
        str(base_path),
        cv2.cvtColor(
            base_rgb,
            cv2.COLOR_RGB2BGR,
        ),
    )

    # PKL 不保存图像本体，保持和原始数据结构一致。
    payload = {}

    for key, value in obs.items():
        if key in ("wrist_rgb", "base_rgb"):
            continue
        if value is None:
            continue
        payload[key] = to_numpy(value)

    # 保留服务器给出的 action。
    # 另外保存策略下发的关节命令，避免覆盖原字段。
    payload["policy_joint_command"] = np.asarray(
        policy_command,
        dtype=np.float64,
    )
    payload["frame_index"] = frame_index
    payload["wall_time"] = time.time()

    pkl_path = episode_dir / f"{filename}.pkl"

    with open(pkl_path, "wb") as file:
        pickle.dump(payload, file)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-root",
        default=(
            "/data/fengmj/data/splatsim/bc_data/"
            "policy_pick_apple_debug"
        ),
    )
    parser.add_argument("--hostname", default="127.0.0.1")
    parser.add_argument("--robot-port", type=int, default=6001)
    parser.add_argument("--hz", type=float, default=5.0)
    parser.add_argument("--max-steps", type=int, default=300)

    args = parser.parse_args()

    robot_client = ZMQClientRobot(
        port=args.robot_port,
        host=args.hostname,
    )

    env = RobotEnv(
        robot_client,
        control_rate_hz=args.hz,
        camera_dict={},
    )

    agent = DiffusionAgent(
        port=(
            "/dev/serial/by-id/"
            "usb-FTDI_USB__-__Serial_Converter_"
            "FT3M9NVB-if00-port0"
        )
    )

    episode_index, episode_dir = next_episode_directory(
        args.output_root
    )

    print("=" * 80)
    print("Saving policy rollout")
    print("episode index:", episode_index)
    print("episode dir:", episode_dir)
    print("max steps:", args.max_steps)
    print("control hz:", args.hz)
    print("=" * 80)

    obs = env.get_obs()
    saved_steps = 0

    try:
        for step in range(1, args.max_steps + 1):
            policy_command = agent.act(obs)

            save_step(
                episode_dir=episode_dir,
                frame_index=step,
                obs=obs,
                policy_command=policy_command,
            )

            saved_steps = step

            print(
                f"saved step {step}/{args.max_steps}: "
                f"{episode_dir}"
            )

            obs = env.step(policy_command)

    except KeyboardInterrupt:
        print("\nStopped by user.")

    finally:
        print("=" * 80)
        print("Saved frames:", saved_steps)
        print("Episode directory:", episode_dir)
        print(
            "PKL count:",
            len(list(episode_dir.glob("*.pkl"))),
        )
        print(
            "wrist count:",
            len(list(
                (episode_dir / "images_1").glob("*.png")
            )),
        )
        print(
            "base count:",
            len(list(
                (episode_dir / "images_2").glob("*.png")
            )),
        )
        print("=" * 80)


if __name__ == "__main__":
    main()
