# Author: Codex (IIC)
"""One private, single-flight B0 inference process. No DDS or motor access."""
from contextlib import contextmanager
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np


# q, dq, torso quaternion, gyro, previous accepted SDK goal, speed, age, scale.
INPUTS = 29 + 29 + 4 + 3 + 29 + 3
PIXELS = 18 * 32
REQUEST = INPUTS * 8 + PIXELS * 2


class Predictor:
    """One request at a time. There is no backlog of motor targets to replay."""

    def __init__(self, channel):
        self.channel = channel
        self.pending = False

    def submit(self, q, dq, quat, gyro, previous, speed, age, z16, scale):
        if self.pending or z16.shape != (18, 32) or z16.dtype != np.uint16:
            raise ValueError("B0 중복 요청 또는 깊이 형식 오류")
        state = np.concatenate((q, dq, quat, gyro, previous, [speed, age, scale]))
        packet = state.astype(np.float64, copy=False).tobytes() + z16.tobytes()
        if len(packet) != REQUEST or self.channel.send(packet) != REQUEST:
            raise RuntimeError("B0 관측 전송 실패")
        self.pending = True

    def poll(self):
        if not self.pending:
            return None
        try:
            data = self.channel.recv(2048)
        except BlockingIOError:
            return None
        self.pending = False
        if data.startswith(b"error "):
            raise RuntimeError(data[6:].decode())
        if len(data) != 1 + 29*8 or data[:1] != b"T":
            raise RuntimeError("B0 추론 프로세스 종료 또는 응답 오류")
        return np.frombuffer(data[1:], np.float64)


def infer(channel, policy):
    first = None
    channel.send(b"ready")
    while True:
        data = channel.recv(REQUEST+1)
        if not data:
            return
        if len(data) != REQUEST:
            raise ValueError("B0 관측 크기 오류")
        values = np.frombuffer(data, np.float64, INPUTS)
        q, dq, quat, gyro, previous, args = np.split(values, [29, 58, 62, 65, 94])
        speed, age, scale = args
        pixels = np.frombuffer(data, np.uint16, PIXELS, INPUTS*8).reshape(1, 18, 32)
        image = policy.normalize(pixels, scale)[0]
        if (not np.isfinite(image).all() or not 0. < image.min() <= image.max() <= 1.):
            raise ValueError("깊이 입력 범위 오류")
        if age == 0:
            first = image.mean()
        target = policy.step(q, dq, quat, gyro, image, first, speed, age, previous_goal=previous)
        channel.send(b"T" + np.asarray(target, dtype=np.float64).tobytes())


@contextmanager
def cuda_predictor():
    # Never fork a live CUDA graph or share the writer's file descriptors.
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with parent:
        with child:
            proc = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), str(child.fileno())],
                                    pass_fds=(child.fileno(),), stdin=subprocess.DEVNULL)
        try:
            parent.settimeout(28.)
            status = parent.recv(2048)
            if status != b"ready":
                raise RuntimeError(status.decode() or "B0 CUDA 초기화 중 종료")
            parent.setblocking(False)
            yield Predictor(parent)
        finally:
            parent.close()
            try:
                proc.wait(timeout=.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    import pc2_stairs as pc

    with socket.socket(fileno=int(sys.argv[1])) as sock:
        try:
            model = pc.B0(pc.bundle(pc.BUNDLE), "cuda")
            pc.check_mapping(model)
            infer(sock, model)
        except Exception as exc:
            try:
                sock.send(("error " + str(exc)[:400]).encode())
            except OSError:
                pass
            sys.exit(1)
