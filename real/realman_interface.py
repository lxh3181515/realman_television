"""Interface helpers for driving the RealMan robot from the TeleVision teleoperation loop.

This module mirrors the public API of :class:`Sim` in ``teleop/teleop_hand.py`` so that the
main teleoperation script can switch between Isaac Gym simulation and the real robot by just
changing the instantiated backend. Only the hardware-specific plumbing needs to be filled in
for a particular RealMan deployment.
"""

from __future__ import annotations

import json
import socket
import time
from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

import cv2
import numpy as np
import zmq
from scipy.spatial.transform import Rotation

from real.hand_controller import ArmModbusGateway
from teleop.image_server.image_client import ImageClient

from multiprocessing import shared_memory
import threading

@dataclass
class ArmEndpoint:
    """Connection information for a single RealMan arm controller."""

    host: str
    port: int
    timeout: float = 0.1


@dataclass
class ImageStream:
    """Descriptor for a JPEG-over-TCP feed published by ``image_send_process``."""

    address: str
    shape: Tuple[int, int, int]  # (height, width, channels)
    topic: Optional[str] = None
    shm : shared_memory.SharedMemory = None


class RealManInterface:
    """Minimal RealMan teleoperation adapter with the same surface as ``Sim``.

    Parameters
    ----------
    left_arm : ArmEndpoint | None
        IPv4/IPv6 endpoint for the left arm controller. ``None`` disables that arm.
    right_arm : ArmEndpoint | None
        Endpoint for the right arm controller. ``None`` disables that arm.
    left_stream : ImageStream | None
        ZMQ SUB endpoint that delivers JPEG frames for the left eye. ``None`` yields blank frames.
    right_stream : ImageStream | None
        ZMQ SUB endpoint for the right eye. ``None`` yields blank frames.
    head_stream : ImageStream | None
        ZMQ SUB endpoint for the head camera feed; frames are stored on ``latest_head_frame``.
    print_freq : bool
        When ``True`` the loop prints the achieved command frequency.
    command_rate_hz : float
        Target rate for command dispatch; used to throttle network sends.
    linear_speed : int
        Velocity coefficient in the RealMan ``movej-p`` payload. Clamped to ``0..100``.
    blend_radius : int
        Blend radius ``r`` for ``movej-p`` per RealMan JSON API.
    trajectory_connect : int
        ``trajectory_connect`` flag for ``movej-p``.
    reconnect_attempts : int
        Number of times to try reconnecting a dropped arm socket before giving up.
    reconnect_backoff : float
        Seconds to wait between reconnect attempts.
    enable_hands : bool
        When ``True`` also drives the In-Spire hands via the Modbus gateway.
    hand_scale : int
        Scale factor used when mapping normalized joint targets to Modbus registers.
    """

    def __init__(
        self,
        left_arm: Optional[ArmEndpoint] = None,
        right_arm: Optional[ArmEndpoint] = None,
        left_stream: Optional[ImageStream] = None,
        right_stream: Optional[ImageStream] = None,
        head_stream: Optional[ImageStream] = None,
        *,
        print_freq: bool = False,
        command_rate_hz: float = 50.0,
        linear_speed: int = 10,
        blend_radius: int = 0,
        trajectory_connect: int = 0,
        reconnect_attempts: int = 3,
        reconnect_backoff: float = 0.3,
        enable_hands: bool = False,
        hand_scale: int = 1000,
        camera_to_arm_base: Optional[np.ndarray] = None,
    ) -> None:
        self.print_freq = print_freq
        self.command_interval = 1.0 / command_rate_hz if command_rate_hz > 0 else 0.0

        self.linear_speed = max(0, min(linear_speed, 100))
        self.blend_radius = max(0, blend_radius)
        self.trajectory_connect = max(0, trajectory_connect)
        self.reconnect_attempts = max(0, reconnect_attempts)
        self.reconnect_backoff = max(0.0, reconnect_backoff)
        self.enable_hands = enable_hands
        self.hand_scale = max(1, hand_scale)
        self._camera_to_arm: dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._configure_camera_transform(camera_to_arm_base)

        self._arm_endpoints = {"left": left_arm, "right": right_arm}
        self._clients = {
            "left": self._connect("left"),
            "right": self._connect("right"),
        }
        # self._clients = {
        #     "left": None,
        #     "right": None,
        # }

        self._hand_gateways = {
            "left": self._init_hand_gateway("left"),
            "right": self._init_hand_gateway("right"),
        } if enable_hands else {"left": None, "right": None}

        self.img_client = ImageClient(tv_img_shape = head_stream.shape, tv_img_shm_name = head_stream.shm.name,
                                           server_address=head_stream.address)
        
        self.image_receive_thread = threading.Thread(target = self.img_client.receive_process, daemon = True)
        self.image_receive_thread.start()

        self._last_dispatch = 0.0

    def step(
        self,
        head_rmat: np.ndarray,
        left_pose: np.ndarray,
        right_pose: np.ndarray,
        left_qpos: np.ndarray,
        right_qpos: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        loop_start = time.time()
        self._maybe_throttle(loop_start)

        if self._camera_to_arm:
            if "left" in self._camera_to_arm:
                left_pose = self._transform_camera_pose("left", left_pose)
            if "right" in self._camera_to_arm:
                right_pose = self._transform_camera_pose("right", right_pose)

        self._dispatch("left", left_pose, left_qpos)
        self._dispatch("right", right_pose, right_qpos)

        if self.print_freq:
            loop_end = time.time()
            print("RealMan loop frequency:", 1.0 / max(loop_end - loop_start, 1e-6))

        return

    def end(self) -> None:
        for arm, client in self._clients.items():
            if client is not None:
                try:
                    client.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                finally:
                    client.close()
                self._clients[arm] = None

        for arm, gateway in self._hand_gateways.items():
            if gateway is not None:
                try:
                    gateway.close_tool_modbus()
                finally:
                    gateway.disconnect()
                self._hand_gateways[arm] = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _configure_camera_transform(self, transform: Optional[Mapping[str, np.ndarray] | np.ndarray]) -> None:
        self._camera_to_arm.clear()

        if transform is None:
            return

        def register(arm: str, value: Optional[np.ndarray]) -> None:
            if value is None:
                return
            parsed = self._parse_camera_transform(value)
            if parsed is not None:
                self._camera_to_arm[arm] = parsed

        if isinstance(transform, Mapping):
            register("left", transform.get("left"))
            register("right", transform.get("right"))
        else:
            register("left", transform)
            register("right", transform)

    def _transform_camera_pose(self, arm: str, pose: np.ndarray) -> np.ndarray:
        mapping = self._camera_to_arm.get(arm)
        if mapping is None:
            return np.asarray(pose, dtype=float)

        rotation, translation, quat = mapping

        pose_arr = np.asarray(pose, dtype=float)
        if pose_arr.ndim != 1 or pose_arr.size < 7:
            return pose_arr.copy()

        result = pose_arr.copy()
        result[:3] = rotation @ pose_arr[:3] + translation

        new_quat = self._quat_multiply(quat, pose_arr[3:7])
        norm = np.linalg.norm(new_quat)
        if norm > 0.0:
            new_quat /= norm
        result[3:7] = new_quat
        return result

    @staticmethod
    def _parse_camera_transform(value: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        matrix = np.asarray(value, dtype=float)

        if matrix.shape == (4, 4):
            rotation = matrix[:3, :3]
            translation = matrix[:3, 3]
        elif matrix.shape == (7,):
            rotation = Rotation.from_quat(matrix[3:7]).as_matrix()
            translation = matrix[:3]
        else:
            return None

        rotation_copy = np.array(rotation, dtype=float, copy=True)
        translation_copy = np.array(translation, dtype=float, copy=True)
        quat = Rotation.from_matrix(rotation_copy).as_quat()

        return rotation_copy, translation_copy, quat

    @staticmethod
    def _quat_multiply(q_left: np.ndarray, q_right: np.ndarray) -> np.ndarray:
        ql = np.asarray(q_left, dtype=float)
        qr = np.asarray(q_right, dtype=float)
        if ql.shape[0] != 4 or qr.shape[0] != 4:
            raise ValueError("quaternion inputs must have length 4")

        x1, y1, z1, w1 = ql
        x2, y2, z2, w2 = qr

        return np.array([
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ])

    def _maybe_throttle(self, now: float) -> None:
        if self.command_interval <= 0:
            return
        elapsed = now - self._last_dispatch
        if elapsed < self.command_interval:
            time.sleep(self.command_interval - elapsed)
        self._last_dispatch = time.time()

    def _connect(self, arm: str) -> Optional[socket.socket]:
        endpoint = self._arm_endpoints.get(arm)
        if endpoint is None:
            return None
        sock = socket.socket(socket.AF_INET6 if ":" in endpoint.host else socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(endpoint.timeout)
        sock.connect((endpoint.host, endpoint.port))
        return sock

    def _init_hand_gateway(self, arm: str) -> Optional[ArmModbusGateway]:
        endpoint = self._arm_endpoints.get(arm)
        if endpoint is None:
            return None
        gateway = ArmModbusGateway(endpoint.host, endpoint.port)
        if not gateway.connect():
            print(f"[RealManInterface] Failed to connect {arm} hand Modbus gateway")
            return None
        if not gateway.setup_tool_modbus():
            print(f"[RealManInterface] Failed to setup Modbus mode for {arm} hand")
            gateway.disconnect()
            return None
        if not gateway.apply_default_hand_profile():
            print(f"[RealManInterface] Warning: failed to apply default profile for {arm} hand")
        return gateway

    def _dispatch(self, arm: str, pose: np.ndarray, qpos: np.ndarray) -> None:
        client = self._clients.get(arm)
        if client is not None:
            payload = self._build_movej_payload(pose)
            message = (json.dumps(payload) + "\r\n").encode("utf-8")
            try:
                client.sendall(message)
            except (OSError, ConnectionError) as exc:
                print(f"[RealManInterface] Failed to send command to {arm} arm: {exc}")
                self._handle_send_failure(arm)

            # print(f"[RealManInterface] Sending to {arm} arm: {payload}")  # Debug print instead of sending

        self._send_hand_command(arm, qpos)

    def _send_hand_command(self, arm: str, qpos: np.ndarray) -> None:
        gateway = self._hand_gateways.get(arm)
        if gateway is None or qpos is None:
            return
        registers = self._qpos_to_registers(qpos, self.hand_scale)
        if not registers:
            return
        success = gateway.set_joint_angles(registers)
        if not success:
            print(f"[RealManInterface] Failed to send hand command for {arm}")

    def _handle_send_failure(self, arm: str) -> None:
        client = self._clients.get(arm)
        if client is not None:
            try:
                client.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            finally:
                client.close()
        self._clients[arm] = None

        if self.reconnect_attempts <= 0:
            return

        for attempt in range(1, self.reconnect_attempts + 1):
            try:
                time.sleep(self.reconnect_backoff)
                client = self._connect(arm)
            except OSError as exc:
                print(f"[RealManInterface] Reconnect attempt {attempt} for {arm} failed: {exc}")
                continue
            self._clients[arm] = client
            print(f"[RealManInterface] Reconnected {arm} arm after {attempt} attempts")
            break

    def _build_movej_payload(self, pose: np.ndarray) -> dict:
        position = np.asarray(pose[:3], dtype=float)
        if pose.shape[0] >= 7:
            quat = np.asarray(pose[3:7], dtype=float)
        else:
            quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)

        try:
            rpy = Rotation.from_quat(quat).as_euler("xyz", degrees=False)
        except ValueError:
            rpy = np.zeros(3, dtype=float)

        pose_fields = [
            int(position[0] * 1_000_000),
            int(position[1] * 1_000_000),
            int(position[2] * 1_000_000),
            int(rpy[0] * 1_000),
            int(rpy[1] * 1_000),
            int(rpy[2] * 1_000),
        ]

        # return {
        #     "command": "movej_p",
        #     "pose": pose_fields,
        #     "v": self.linear_speed,
        #     "r": self.blend_radius,
        #     "trajectory_connect": self.trajectory_connect,
        # }

        return {
            "command": "movep_canfd",
            "pose": pose_fields,
            "follow": False,
            "trajectory_mode": 1,
            "radio": 50
        }
    
        # return {
        #     "command": "movep_follow",
        #     "pose": pose_fields
        # }

    def _open_stream(self, stream: Optional[ImageStream]) -> Optional[zmq.Socket]:
        if stream is None or self._zmq_context is None:
            return None
        socket_ = self._zmq_context.socket(zmq.SUB)
        socket_.connect(stream.address)
        topic = stream.topic or ""
        socket_.setsockopt_string(zmq.SUBSCRIBE, topic)
        socket_.RCVTIMEO = 50
        return socket_

    @staticmethod
    def _create_blank_frame(stream: Optional[ImageStream]) -> np.ndarray:
        height = stream.height if stream else 480
        width = stream.width if stream else 640
        return np.zeros((height, width, 3), dtype=np.uint8)

    @staticmethod
    def _decode_frame(buffer: bytes, fallback: np.ndarray) -> np.ndarray:
        if not buffer:
            return fallback.copy()
        array = np.frombuffer(buffer, dtype=np.uint8)
        frame = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if frame is None:
            return fallback.copy()
        if frame.shape[:2] != fallback.shape[:2]:
            frame = cv2.resize(frame, (fallback.shape[1], fallback.shape[0]))
        return frame

    def _recv_frame(self, socket_: Optional[zmq.Socket], fallback: np.ndarray) -> np.ndarray:
        if socket_ is None:
            return fallback.copy()
        try:
            message = socket_.recv(flags=zmq.NOBLOCK)
        except zmq.Again:
            return fallback.copy()
        except zmq.ZMQError as exc:
            print(f"[RealManInterface] Failed to receive image: {exc}")
            return fallback.copy()
        return self._decode_frame(message, fallback)

    @staticmethod
    def _qpos_to_registers(qpos: np.ndarray, scale: int) -> list[int]:
        registers: list[int] = []
        for value in np.asarray(qpos).flatten():
            try:
                fv = float(value)
            except (TypeError, ValueError):
                fv = 0.0
            fv_clip = max(0.0, min(1.0, fv))
            registers.append(int(round(fv_clip * scale)))
        return registers
