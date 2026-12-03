# Author: Codex (IIC)
"""Python client for the running local G1 MuJoCo simulator."""

import json
import os
import socket
from pathlib import Path


class SimError(RuntimeError):
    """The simulator rejected a command, could not be reached, or supplied an invalid reply."""


def socket_path():
    override = os.environ.get("G1_SIM_SOCKET")
    return Path(override) if override else Path("/tmp") / f"g1-sim-{os.getuid()}" / "control.sock"


class SimClient:
    """Independent calls share one running world; creating a client does not change it."""

    def __init__(self, path=None, timeout=30.0):
        self.path = Path(path) if path is not None else socket_path()
        self.timeout = timeout

    def request(self, command, **fields):
        packet = json.dumps({"command": command, **fields}, allow_nan=False).encode("utf-8") + b"\n"
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                conn.settimeout(self.timeout)
                conn.connect(str(self.path))
                conn.sendall(packet)
                with conn.makefile("rb") as reader:
                    line = reader.readline()
        except OSError as exc:
            raise SimError(f"시뮬레이터 연결 오류 ({self.path}): {exc}") from exc
        if not line.endswith(b"\n"):
            raise SimError("시뮬레이터가 응답을 완료하기 전에 연결이 닫혔습니다.")
        try:
            reply = json.loads(line)
        except (UnicodeDecodeError, ValueError) as exc:
            raise SimError("시뮬레이터 응답을 JSON으로 읽을 수 없습니다.") from exc
        if not isinstance(reply, dict):
            raise SimError("시뮬레이터 응답 형식이 올바르지 않습니다.")
        if reply.get("ok") is False:
            raise SimError(str(reply.get("error", "시뮬레이터 명령 실패")))
        if reply.get("ok") is not True or "result" not in reply:
            raise SimError("시뮬레이터 응답에 결과가 없습니다.")
        return reply["result"]

    def status(self):
        return self.request("status")

    def fsm(self):
        """Read the current simulated FSM ID without changing the robot or its clock."""
        return self.status()["fsm_id"]

    def terrain(self, terrain, *, steps=None, step_height=None, step_depth=None, slope_deg=None):
        """Select a course. Heights/depths are metres and slope is in degrees."""
        settings = {"steps": steps, "step_height": step_height, "step_depth": step_depth, "slope_deg": slope_deg}
        return self.request("terrain", terrain=terrain, **{key: value for key, value in settings.items() if value is not None})

    def mode(self, mode):
        """Select scene, walk or policy in the running viewer."""
        return self.request("mode", mode=mode)

    def move(self, vx, vy=0.0, yaw=0.0):
        """Command forward/left velocity (m/s) and left yaw (rad/s) in walk mode for one second."""
        return self.request("move", vx=vx, vy=vy, yaw=yaw)

    def key(self, key):
        """Send one key. Select a mode and confirm separately with key("\\r")."""
        return self.request("key", key=key)

    def stop(self):
        return self.request("stop")

    def pause(self):
        return self.request("pause")

    def resume(self):
        return self.request("resume")

    def health(self):
        return self.request("health")

    def waist(self, yaw, roll, pitch):
        """Set the three standing waist targets in radians in the Isaac Gym G1."""
        return self.request("waist", yaw=yaw, roll=roll, pitch=pitch)

    def capture_camera(self, name):
        """Save RGB, metric-encoded depth and any last sampled policy input in this world."""
        return self.request("camera", action="capture", name=name)

    def idle(self, method):
        """Choose joint-controlled stand or the walking policy at zero velocity."""
        return self.request("idle", method=method)

    def start_recording(self, name):
        return self.request("record", action="start", name=name)

    def stop_recording(self):
        return self.request("record", action="stop")
