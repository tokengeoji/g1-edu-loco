# Author: Codex (IIC)
"""Read the Unitree front camera in a separate SDK process, one frame at a time."""

from contextlib import contextmanager, ExitStack
import ctypes
import mmap
import os
import signal
import socket
import subprocess
import sys
import time

import numpy as np


WIDTH, HEIGHT = 640, 360
FRAME_BYTES = WIDTH * HEIGHT * 3
PERIOD = 0.2


def _sample(client, cv2, previous=None):
    code, jpeg = client.GetImageSample()
    if code != 0:
        raise RuntimeError(f"GetImageSample: {code}")
    jpeg = bytes(jpeg)
    if jpeg == previous:
        return previous, None
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("invalid JPEG")
    return jpeg, cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


def _run(channel, buffer):
    import cv2
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.go2.video.video_client import VideoClient

    cv2.setNumThreads(1)
    ChannelFactoryInitialize(0, "eth0")
    client = VideoClient()
    client.SetTimeout(1.0)
    client.Init()
    previous = None
    while True:
        started = time.monotonic()
        previous, image = _sample(client, cv2, previous)
        if image is not None:
            buffer[:] = image.tobytes()
            channel.send(str(time.monotonic()).encode("ascii"))
            # Do not overwrite the single image slot until the parent has copied it.
            if not channel.recv(1):
                return
        time.sleep(max(0., started + PERIOD - time.monotonic()))


def _worker(parent_pid, channel_fd, buffer_fd):
    # Linux PR_SET_PDEATHSIG also handles a parent killed during a blocking SDK call.
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent_pid:
        return
    with socket.socket(fileno=channel_fd) as channel, mmap.mmap(buffer_fd, FRAME_BYTES) as buffer:
        try:
            _run(channel, buffer)
        except Exception as exc:
            channel.send(b"!" + str(exc).encode("utf-8", "replace")[:500])


class _Reader:
    def __init__(self):
        self.resources = ExitStack()
        self.worker = None
        self.error = ""
        self._connect()

    def _connect(self):
        self.retry_at = 0.
        try:
            self._start()
        except (OSError, ValueError) as exc:
            self._retry(exc)

    def _retry(self, error):
        self.error = str(error)
        self.resources.close()
        if self.worker is not None and self.worker.poll() is None:
            self.worker.kill()
        self.retry_at = time.monotonic() + 2.

    def _start(self):
        with os.fdopen(os.memfd_create("g1-front"), "w+b") as memory:
            memory.truncate(FRAME_BYTES)
            self.buffer = self.resources.enter_context(mmap.mmap(memory.fileno(), FRAME_BYTES))
            self.channel, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            self.resources.enter_context(self.channel)
            self.channel.setblocking(False)
            with child:
                fds = (child.fileno(), memory.fileno())
                self.worker = subprocess.Popen(
                    [sys.executable, "-B", __file__, str(os.getpid()), *map(str, fds)],
                    pass_fds=fds, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        self.deadline = time.monotonic() + 10.

    def latest(self):
        now = time.monotonic()
        if self.retry_at:
            if now >= self.retry_at and (self.worker is None or self.worker.poll() is not None):
                self._connect()
            return None
        try:
            packet = self.channel.recv(512)
        except BlockingIOError:
            if now >= self.deadline:
                self._retry("videohub timeout")
            return None
        except OSError as exc:
            self._retry(exc)
            return None
        try:
            if not packet:
                raise RuntimeError("videohub disconnected")
            if packet.startswith(b"!"):
                raise RuntimeError(packet[1:].decode("utf-8", "replace"))
            self.deadline = now + 5.
            pixels = self.buffer[:] if now - float(packet) < 1. else None
            self.channel.send(b"+")
            if pixels is not None:
                self.error = ""
                return np.frombuffer(pixels, np.uint8).reshape(HEIGHT, WIDTH, 3)
        except (OSError, RuntimeError, ValueError) as exc:
            self._retry(exc)
        return None

    def close(self):
        self.resources.close()
        if self.worker is not None:
            if self.worker.poll() is None:
                self.worker.kill()
            self.worker.wait()
            self.worker = None


@contextmanager
def reader():
    """Poll latest() from the depth loop, without waiting for a front video sample."""
    front = _Reader()
    try:
        yield front
    finally:
        front.close()


if __name__ == "__main__":
    _worker(*map(int, sys.argv[1:]))
