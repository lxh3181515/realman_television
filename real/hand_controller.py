"""Utilities for driving the RealMan dexterous hand via the arm Modbus gateway."""

from __future__ import annotations

import json
import socket
import sys
import time
from typing import Iterable, Sequence


class ArmModbusGateway:
    """Thin wrapper over the RealMan Modbus JSON bridge exposed on the arm controller."""

    TOOL_PORT_ID = 1
    HAND_MODBUS_ID = 1
    HAND_BAUDRATE = 115200
    REG_ADDR = {
        "angleSet": 1486,
        "forceSet": 1498,
        "speedSet": 1522,
        "angleAct": 1546,
    }

    def __init__(
        self,
        arm_ip: str,
        arm_port: int = 8080,
        *,
        default_speeds: Sequence[int] | None = None,
        default_forces: Sequence[int] | None = None,
    ) -> None:
        self.arm_ip = arm_ip
        self.arm_port = arm_port
        self.sock: socket.socket | None = None
        self.default_speeds = tuple(default_speeds or (800,) * 6)
        self.default_forces = tuple(default_forces or (800,) * 6)

    # ------------------------------------------------------------------
    # Connection helpers
    # ------------------------------------------------------------------

    def connect(self) -> bool:
        if self.sock is not None:
            return True
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(10)
            sock.connect((self.arm_ip, self.arm_port))
        except socket.error as exc:
            print(f"[ArmModbusGateway] connect failed: {exc}")
            return False
        self.sock = sock
        return True

    def disconnect(self) -> None:
        if self.sock:
            try:
                self.sock.close()
            finally:
                self.sock = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def setup_tool_modbus(self, timeout_ms: int = 500) -> bool:
        command = {
            "command": "set_modbus_mode",
            "port": self.TOOL_PORT_ID,
            "baudrate": self.HAND_BAUDRATE,
            "timeout": max(1, timeout_ms // 100),
        }
        response = self._send_and_receive(command)
        return bool(response and response.get("set_state"))

    def close_tool_modbus(self) -> None:
        command = {
            "command": "close_modbus_mode",
            "port": self.TOOL_PORT_ID,
        }
        self._send_and_receive(command)

    def apply_default_hand_profile(self) -> bool:
        ok_speed = self.set_joint_speed(self.default_speeds)
        time.sleep(0.1)
        ok_force = self.set_joint_force(self.default_forces)
        return ok_speed and ok_force

    def set_joint_speed(self, speeds: Sequence[int]) -> bool:
        return self.write_registers("speedSet", speeds)

    def set_joint_force(self, forces: Sequence[int]) -> bool:
        return self.write_registers("forceSet", forces)

    def set_joint_angles(self, angles: Sequence[int]) -> bool:
        return self.write_registers("angleSet", angles)

    def read_joint_angles(self, count: int = 6) -> Sequence[int] | None:
        return self.read_registers("angleAct", count)

    # ------------------------------------------------------------------
    # Modbus primitives
    # ------------------------------------------------------------------

    def write_registers(self, reg_name: str, values: Sequence[int]) -> bool:
        if reg_name not in self.REG_ADDR:
            print(f"[ArmModbusGateway] unknown register: {reg_name}")
            return False

        byte_data = []
        for value in values:
            clamped = max(0, min(0xFFFF, int(value)))
            byte_data.append((clamped >> 8) & 0xFF)
            byte_data.append(clamped & 0xFF)

        command = {
            "command": "write_registers",
            "port": self.TOOL_PORT_ID,
            "device": self.HAND_MODBUS_ID,
            "address": self.REG_ADDR[reg_name],
            "num": len(values),
            "data": byte_data,
        }
        self._send(command)
        return True

    def read_registers(self, reg_name: str, num_regs: int = 6) -> Sequence[int] | None:
        if reg_name not in self.REG_ADDR:
            print(f"[ArmModbusGateway] unknown register: {reg_name}")
            return None

        command = {
            "command": "read_multiple_holding_registers",
            "port": self.TOOL_PORT_ID,
            "device": self.HAND_MODBUS_ID,
            "address": self.REG_ADDR[reg_name],
            "num": num_regs,
        }
        response = self._send_and_receive(command)
        if not response or "data" not in response:
            return None

        data = response["data"]
        if len(data) % 2:
            print("[ArmModbusGateway] invalid payload length from controller")
            return None

        result = []
        for i in range(0, len(data), 2):
            result.append((data[i] << 8) + data[i + 1])
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _send_and_receive(self, command_dict: dict) -> dict | None:
        if not self.sock:
            print("[ArmModbusGateway] controller not connected")
            return None
        try:
            payload = json.dumps(command_dict) + "\r\n"
            self.sock.sendall(payload.encode("utf-8"))
            response_raw = self.sock.recv(1024)
        except socket.timeout:
            print("[ArmModbusGateway] controller response timeout")
            return None
        except socket.error as exc:
            print(f"[ArmModbusGateway] socket error: {exc}")
            return None

        response_str = response_raw.decode("utf-8").strip()
        if not response_str:
            print("[ArmModbusGateway] empty response from controller")
            return None

        decoder = json.JSONDecoder()
        try:
            response_obj, index = decoder.raw_decode(response_str)
        except json.JSONDecodeError:
            print(f"[ArmModbusGateway] invalid JSON: {response_str}")
            return None

        trailing = response_str[index:].strip()
        if trailing:
            print(f"[ArmModbusGateway] dropping trailing payload: {trailing}")

        return response_obj
    
    def _send(self, command_dict: dict) -> dict | None:
        if not self.sock:
            print("[ArmModbusGateway] controller not connected")
            return None
        try:
            payload = json.dumps(command_dict) + "\r\n"
            self.sock.sendall(payload.encode("utf-8"))
        except socket.timeout:
            print("[ArmModbusGateway] controller response timeout")
            return None
        except socket.error as exc:
            print(f"[ArmModbusGateway] socket error: {exc}")
            return None

        return 


# ----------------------------------------------------------------------
# CLI helper
# ----------------------------------------------------------------------

def _prompt_joint_targets(count: int) -> Sequence[int] | None:
    raw = input("Targets (0-1000, 6 values) > ").strip()
    if raw.lower() == "exit":
        return None
    if raw.lower() == "read":
        return "read"
    try:
        parts = raw.replace(",", " ").split()
        values = [int(part) for part in parts]
    except ValueError:
        print("请输入有效整数。")
        return []
    if len(values) != count:
        print(f"需要输入 {count} 个值。")
        return []
    return values


def main() -> int:
    if len(sys.argv) > 1:
        arm_ip = sys.argv[1]
    else:
        arm_ip = "169.254.128.19"

    gateway = ArmModbusGateway(arm_ip)
    if not gateway.connect():
        return 1

    try:
        if not gateway.setup_tool_modbus():
            print("配置 Modbus 模式失败。")
            return 1
        if not gateway.apply_default_hand_profile():
            print("默认速度或力度设置失败。")

        print("输入 'read' 读取角度, 'exit' 退出")
        while True:
            targets = _prompt_joint_targets(6)
            if targets is None:
                break
            if targets == "read":
                print(gateway.read_joint_angles() or "读取失败")
                continue
            if not targets:
                continue
            if gateway.set_joint_angles(targets):
                time.sleep(1.0)
                print(gateway.read_joint_angles() or "读取失败")
            else:
                print("写入失败。")
    except KeyboardInterrupt:
        pass
    finally:
        gateway.close_tool_modbus()
        gateway.disconnect()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
