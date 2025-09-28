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
from typing import Optional, Tuple

import cv2
import numpy as np
import zmq
from scipy.spatial.transform import Rotation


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
    width: int = 640
    height: int = 480
    topic: Optional[str] = None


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
        command_rate_hz: float = 60.0,
        linear_speed: int = 30,
        blend_radius: int = 0,
        trajectory_connect: int = 0,
        reconnect_attempts: int = 3,
        reconnect_backoff: float = 0.3,
    ) -> None:
        self.print_freq = print_freq
        self.command_interval = 1.0 / command_rate_hz if command_rate_hz > 0 else 0.0

        self.linear_speed = max(0, min(linear_speed, 100))
        self.blend_radius = max(0, blend_radius)
        self.trajectory_connect = max(0, trajectory_connect)
        self.reconnect_attempts = max(0, reconnect_attempts)
        self.reconnect_backoff = max(0.0, reconnect_backoff)

        self._arm_endpoints = {"left": left_arm, "right": right_arm}
        self._clients = {
            "left": self._connect("left"),
            "right": self._connect("right"),
        }

        self._zmq_context = zmq.Context() if (left_stream or right_stream or head_stream) else None
        self._left_socket = self._open_stream(left_stream)
        self._right_socket = self._open_stream(right_stream)
        self._head_socket = self._open_stream(head_stream)
        self._left_blank = self._create_blank_frame(left_stream)
        self._right_blank = self._create_blank_frame(right_stream)
        self._head_blank = self._create_blank_frame(head_stream)
        self.latest_head_frame = self._head_blank.copy()

        self._last_dispatch = 0.0

    def step(
        self,
        head_rmat: np.ndarray,
        left_pose: np.ndarray,
        right_pose: np.ndarray,
        left_qpos: np.ndarray,
        right_qpos: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Send commands to RealMan and fetch stereo frames.

        The signature matches ``Sim.step`` so that the outer teleoperation loop stays unchanged.
        ``head_rmat`` can be used to steer external sensors (e.g. a pan-tilt camera) if desired.
        """

        start = time.time() if self.print_freq else 0.0
        self._maybe_throttle(start)

        self._dispatch("left", left_pose, left_qpos)
        self._dispatch("right", right_pose, right_qpos)

        left_frame = self._recv_frame(self._left_socket, self._left_blank)
        right_frame = self._recv_frame(self._right_socket, self._right_blank)
        self.latest_head_frame = self._recv_frame(self._head_socket, self._head_blank)

        if self.print_freq:
            end = time.time()
            print("RealMan loop frequency:", 1.0 / max(end - start, 1e-6))

        return left_frame, right_frame

    def end(self) -> None:
        """Release network and camera resources."""

        for arm, client in self._clients.items():
            if client is not None:
                try:
                    client.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                finally:
                    client.close()
                self._clients[arm] = None

        for socket_ in (self._left_socket, self._right_socket, self._head_socket):
            if socket_ is not None:
                socket_.close(0)

        if self._zmq_context is not None and not self._zmq_context.closed:
            self._zmq_context.term()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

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

    def _dispatch(self, arm: str, pose: np.ndarray, qpos: np.ndarray) -> None:
        client = self._clients.get(arm)
        if client is None:
            return

        payload = self._build_movej_payload(pose)
        message = (json.dumps(payload) + "\r\n").encode("utf-8")

        try:
            client.sendall(message)
        except (OSError, ConnectionError) as exc:
            print(f"[RealManInterface] Failed to send command to {arm} arm: {exc}")
            self._handle_send_failure(arm)

        # TODO: Route ``qpos`` to the RealMan dexterous hand controller when available.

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
            # Fallback to identity orientation if quaternion invalid
            rpy = np.zeros(3, dtype=float)

        # Encode according to RealMan movej-p spec (meters -> 1e-3 mm units, radians -> milli-radians)
        pose_fields = [
            int(position[0] * 1_000_000),
            int(position[1] * 1_000_000),
            int(position[2] * 1_000_000),
            int(rpy[0] * 1_000),
            int(rpy[1] * 1_000),
            int(rpy[2] * 1_000),
        ]

        return {
            "command": "movej_p",
            "pose": pose_fields,
            "v": self.linear_speed,
            "r": self.blend_radius,
            "trajectory_connect": self.trajectory_connect,
        }

    def _open_stream(self, stream: Optional[ImageStream]) -> Optional[zmq.Socket]:
        if stream is None or self._zmq_context is None:
            return None
        socket_ = self._zmq_context.socket(zmq.SUB)
        socket_.connect(stream.address)
        topic = stream.topic or ""
        socket_.setsockopt_string(zmq.SUBSCRIBE, topic)
        socket_.RCVTIMEO = 50  # milliseconds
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
