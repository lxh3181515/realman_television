"""Teleoperation demo that streams VR input to a RealMan robot backend."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from teleop import OpenTeleVision, VuerPreprocessor, constants_vuer, TeleVisionWrapper
tip_indices = constants_vuer.tip_indices
from dex_retargeting.retargeting_config import RetargetingConfig
from pytransform3d import rotations
from scipy.spatial.transform import Rotation as R
from multiprocessing import Array, Process, shared_memory, Queue, Manager, Event, Semaphore

from real.realman_interface import ArmEndpoint, ImageStream, RealManInterface

import time

BINOCULAR = False

class VuerTeleop:
    def __init__(self, config_file_path):
        self.resolution = (480, 640)
        self.img_shape = (self.resolution[0], self.resolution[1], 3)

        self.shm = shared_memory.SharedMemory(create=True, size=np.prod(self.img_shape) * np.uint8().itemsize)
        self.tv_wrapper = TeleVisionWrapper(BINOCULAR, self.img_shape, self.shm.name)

        RetargetingConfig.set_default_urdf_dir('./assets')
        with Path(config_file_path).open('r') as f:
            cfg = yaml.safe_load(f)
        left_retargeting_config = RetargetingConfig.from_dict(cfg['left'])
        right_retargeting_config = RetargetingConfig.from_dict(cfg['right'])
        self.left_retargeting = left_retargeting_config.build()
        self.right_retargeting = right_retargeting_config.build()

        self.left_retargeting_joint_names = self.left_retargeting.optimizer.target_joint_names
        self.right_retargeting_joint_names = self.right_retargeting.optimizer.target_joint_names

        self.left_retargeting_active_joint_names = [ 'L_thumb_proximal_yaw_joint', 'L_thumb_proximal_pitch_joint', 'L_index_proximal_joint', 
                                                    'L_middle_proximal_joint', 'L_ring_proximal_joint', 'L_pinky_proximal_joint' ]
        self.right_retargeting_active_joint_names = [ 'R_thumb_proximal_yaw_joint', 'R_thumb_proximal_pitch_joint', 'R_index_proximal_joint', 
                                                    'R_middle_proximal_joint', 'R_ring_proximal_joint', 'R_pinky_proximal_joint' ]

        self.left_inspire_api_joint_names  = [ 'L_pinky_proximal_joint', 'L_ring_proximal_joint', 'L_middle_proximal_joint',
                                                'L_index_proximal_joint', 'L_thumb_proximal_pitch_joint', 'L_thumb_proximal_yaw_joint' ]
        self.right_inspire_api_joint_names = [ 'R_pinky_proximal_joint', 'R_ring_proximal_joint', 'R_middle_proximal_joint',
                                                'R_index_proximal_joint', 'R_thumb_proximal_pitch_joint', 'R_thumb_proximal_yaw_joint' ]
        self.left_retargeting_to_hardware = [ self.left_retargeting_joint_names.index(name) for name in self.left_inspire_api_joint_names 
                                             if name in self.left_retargeting_active_joint_names]
        self.right_retargeting_to_hardware = [ self.right_retargeting_joint_names.index(name) for name in self.right_inspire_api_joint_names 
                                              if name in self.right_retargeting_active_joint_names]

    def step(self):
        head_rmat, left_wrist_mat, right_wrist_mat, left_hand_mat, right_hand_mat = self.tv_wrapper.get_data()

        left_pose = np.concatenate([left_wrist_mat[:3, 3],
                                    rotations.quaternion_from_matrix(left_wrist_mat[:3, :3])[[1, 2, 3, 0]]])
        right_pose = np.concatenate([right_wrist_mat[:3, 3],
                                     rotations.quaternion_from_matrix(right_wrist_mat[:3, :3])[[1, 2, 3, 0]]])
        

        # print(f"left_wrist_mat: {left_wrist_mat}")
        # print(f"right_wrist_mat: {right_wrist_mat}")
        
        
        if not np.all(left_hand_mat[0] == left_hand_mat[4]) and not np.all(right_hand_mat[0] == right_hand_mat[4]):
            left_qpos = self.left_retargeting.retarget(left_hand_mat[tip_indices])[self.left_retargeting_to_hardware]
            right_qpos = self.right_retargeting.retarget(right_hand_mat[tip_indices])[self.right_retargeting_to_hardware]

            def normalize(val, min_val, max_val):
                return np.clip((max_val - val) / (max_val - min_val), 0.0, 1.0)

            for idx in range(len(left_qpos)):
                if idx <= 3:
                    left_qpos[idx]  = normalize(left_qpos[idx], 0.0, 1.7)
                    right_qpos[idx] = normalize(right_qpos[idx], 0.0, 1.7)
                elif idx == 4:
                    left_qpos[idx]  = normalize(left_qpos[idx], 0.0, 0.5)
                    right_qpos[idx] = normalize(right_qpos[idx], 0.0, 0.5)
                elif idx == 5:
                    left_qpos[idx]  = normalize(left_qpos[idx], -0.1, 1.3)
                    right_qpos[idx] = normalize(right_qpos[idx], -0.1, 1.3)
        else:
            left_qpos = np.ones(len(self.left_retargeting_to_hardware), dtype=np.float32)
            right_qpos = np.ones(len(self.right_retargeting_to_hardware), dtype=np.float32)

        # print(f"Left qpos: {left_qpos}, Right qpos: {right_qpos}")

        return head_rmat, left_pose, right_pose, left_qpos, right_qpos



def parse_host_port(value: Optional[str]) -> Optional[Tuple[str, int]]:
    if not value:
        return None
    try:
        host, port = value.rsplit(":", 1)
        return host, int(port)
    except ValueError as exc:
        raise ValueError(f"invalid host:port string: {value}") from exc


def build_arm_endpoint(arg: Optional[str]) -> Optional[ArmEndpoint]:
    host_port = parse_host_port(arg)
    if host_port is None:
        return None
    host, port = host_port
    return ArmEndpoint(host=host, port=port)


def build_image_stream(arg: Optional[str], shape : tuple, shm : shared_memory.SharedMemory) -> Optional[ImageStream]:
    if not arg:
        return None
    if "#" in arg:
        address, topic = arg.split("#", 1)
    else:
        address, topic = arg, None
    return ImageStream(address=address, topic=topic, shape=shape, shm=shm)


def load_config(path: str) -> Dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="RealMan teleoperation demo")
    parser.add_argument("--config", default="real/config.yml", help="connection config path")
    parser.add_argument("--retarget-config", default="teleop/inspire_hand.yml", help="retargeting config path")
    parser.add_argument("--print-freq", action="store_true", help="print loop frequency")

    args = parser.parse_args(argv)
    settings = load_config(args.config)

    teleoperator = VuerTeleop(args.retarget_config)

    arms_cfg = settings.get("arms", {})
    streams_cfg = settings.get("streams", {})
    motion_cfg = settings.get("motion", {})
    hand_cfg = settings.get("hand", {})
    transform_cfg = settings.get("camera_to_arm_base")

    left_endpoint = build_arm_endpoint(arms_cfg.get("left"))
    right_endpoint = build_arm_endpoint(arms_cfg.get("right"))

    # left_stream = build_image_stream(streams_cfg.get("left"), img_width, img_height)
    # right_stream = build_image_stream(streams_cfg.get("right"), img_width, img_height)
    head_stream = build_image_stream(streams_cfg.get("head"), teleoperator.img_shape, teleoperator.shm)

    realman = RealManInterface(
        left_arm=left_endpoint,
        right_arm=right_endpoint,
        # left_stream=left_stream,
        # right_stream=right_stream,
        head_stream=head_stream,
        print_freq=args.print_freq,
        linear_speed=motion_cfg.get("linear_speed", 10),
        blend_radius=motion_cfg.get("blend_radius", 0),
        trajectory_connect=motion_cfg.get("trajectory_connect", 0),
        enable_hands=hand_cfg.get("enable", False),
        hand_scale=hand_cfg.get("scale", 1000),
        camera_to_arm_base=transform_cfg,
    )

    try:
        while True:
            start_time = time.time()
            head_rmat, left_pose, right_pose, left_qpos, right_qpos = teleoperator.step()
            realman.step(head_rmat, left_pose, right_pose, left_qpos, right_qpos)

            # current_time = time.time()
            # time_elapsed = current_time - start_time
            # sleep_time = max(0, (1 / 10.0) - time_elapsed) # 10Hz
            # time.sleep(sleep_time)
    except KeyboardInterrupt:
        pass
    finally:
        realman.end()
        teleoperator.shm.unlink()
        teleoperator.shm.close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
