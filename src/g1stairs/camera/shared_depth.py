# Author: Codex (IIC)
"""Share the camera owner's latest native depth frame inside its container."""

import fcntl
import json
import math
import os
from pathlib import Path
import select
import socket
import socketserver
import threading
import time

import numpy as np

from .realsense import CameraError, G1_DEPTH_PROFILE, _is_g1_head_camera


SOCKET_PATH = Path("/run/g1-tools/depth.sock")
WIDTH, HEIGHT, FPS = G1_DEPTH_PROFILE
HEADER_LIMIT = 4096


class _Reader(socketserver.BaseRequestHandler):
    """Each reader requests one fresh frame at a time, with no delivery backlog."""

    def handle(self):
        previous = None
        self.request.settimeout(.25)
        try:
            while not self.server.closing:
                try:
                    if self.request.recv(1) != b"D":
                        return
                except socket.timeout:
                    continue
                with self.server.changed:
                    if self.server.latest is not None and time.monotonic_ns() - self.server.latest[2] > 1_000_000_000:
                        previous = self.server.latest
                    self.server.changed.wait_for(
                        lambda: self.server.closing or self.server.latest is not previous)
                    if self.server.closing:
                        return
                    previous = self.server.latest
                header, pixels, _ = previous
                self.request.sendall(header)
                self.request.sendall(pixels)
        except OSError:
            # Disconnected or slow readers never stall SDK acquisition.
            return


class DepthServer(socketserver.ThreadingUnixStreamServer):
    def __init__(self, path=None):
        self.path = Path(path or SOCKET_PATH)
        super().__init__(str(self.path), _Reader, bind_and_activate=False)
        self.changed = threading.Condition()
        self.latest = None
        self.closing = False

    def __enter__(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Serialize stale-socket recovery and bind/listen across simultaneous starts.
            directory = os.open(self.path.parent, os.O_DIRECTORY)
            try:
                fcntl.flock(directory, fcntl.LOCK_EX)
                if self.path.is_socket() and not self.path.is_symlink():
                    with socket.socket(socket.AF_UNIX) as probe:
                        probe.settimeout(.25)
                        try:
                            probe.connect(str(self.path))
                        except ConnectionRefusedError:
                            self.path.unlink()
                        else:
                            raise CameraError("DEVICE_BUSY: a depth server is already active")
                self.server_bind()
                self.path.chmod(0o600)
                self.identity = self.path.stat()
                self.server_activate()
            finally:
                os.close(directory)
            self.thread = threading.Thread(target=self.serve_forever, args=(.05,), daemon=True)
            self.thread.start()
            return self
        except (OSError, RuntimeError) as error:
            self.server_close()
            raise CameraError(f"DEPTH_SERVER_START_FAILED: {error}") from error

    def publish(self, image, sample, metadata):
        if image.shape != (HEIGHT, WIDTH) or image.dtype != np.uint16 or metadata["fps"] != FPS:
            raise CameraError("DEPTH_PROFILE_MISMATCH: sharing requires 640x480 Z16 at 60 Hz")
        header = json.dumps([metadata, sample], allow_nan=False).encode("utf8") + b"\n"
        if len(header) > HEADER_LIMIT:
            raise CameraError("DEPTH_HEADER_TOO_LARGE: unexpected SDK frame metadata")
        # A RealSense buffer may be recycled as soon as the publishing callback returns.
        snapshot = header, image.tobytes(), sample["host_rx_monotonic_ns"]
        with self.changed:
            self.latest = snapshot
            self.changed.notify_all()

    def __exit__(self, *exc):
        with self.changed:
            self.closing = True
            self.changed.notify_all()
        self.shutdown()
        self.thread.join()
        self.server_close()
        self.latest = None
        try:
            if os.path.samestat(self.identity, self.path.lstat()):
                self.path.unlink()
        except FileNotFoundError:
            pass


def _read_frame(stream):
    header = stream.readline(HEADER_LIMIT)
    if not header.endswith(b"\n"):
        raise CameraError("STREAM_READ_FAILED: missing or truncated shared depth header")
    try:
        meta, sample = json.loads(header)
        intr = meta["intrinsics"]
        scale = meta["depth_scale_m"]
        if (not _is_g1_head_camera(meta["model"])
                or (intr["width"], intr["height"], meta["fps"]) != G1_DEPTH_PROFILE
                or not math.isfinite(scale) or scale <= 0
                or type(sample["host_rx_monotonic_ns"]) is not int
                or type(sample["frame_number"]) is not int):
            raise ValueError("invalid D435i profile, units or timing")
    except (KeyError, TypeError, ValueError) as error:
        raise CameraError(f"STREAM_READ_FAILED: invalid shared depth header: {error}") from error
    image = np.empty((HEIGHT, WIDTH), dtype=np.uint16)
    if stream.readinto(image) != image.nbytes:
        raise CameraError("STREAM_READ_FAILED: truncated shared depth frame")
    return image, sample, meta


def _frames(channel, seconds):
    deadline = None if seconds is None else time.monotonic() + seconds
    try:
        with channel.makefile("rb") as stream:
            while deadline is None or time.monotonic() < deadline:
                channel.sendall(b"D")
                while True:
                    timeout = 1. if deadline is None else min(1., max(0., deadline - time.monotonic()))
                    if select.select([channel], [], [], timeout)[0]:
                        yield _read_frame(stream)
                        break
                    if deadline is None:
                        raise CameraError("NO_DEPTH_FRAMES: continuous shared Z16 stream interrupted")
                    yield None
                    if time.monotonic() >= deadline:
                        return
    except OSError as error:
        raise CameraError(f"STREAM_READ_FAILED: shared depth: {error}") from error


def record_if_available(seconds, profile, device_index, write_frame, metadata):
    """Return False only if there is no local camera owner to contend with."""
    with socket.socket(socket.AF_UNIX) as channel:
        channel.settimeout(1.)
        try:
            channel.connect(str(SOCKET_PATH))
        except (FileNotFoundError, ConnectionRefusedError):
            from .keepalive import active
            if active():
                raise CameraError("DEVICE_BUSY: camera owner has no shared depth. Check g1 camera status")
            return False
        except OSError as error:
            raise CameraError(f"STREAM_OPEN_FAILED: shared depth: {error}") from error
        if profile != G1_DEPTH_PROFILE or device_index is not None:
            raise CameraError("DEVICE_BUSY: shared camera requires 640x480 Z16 at 60 Hz and no device index")
        calibration = None
        timeouts = 0
        for item in _frames(channel, seconds):
            if item is None:
                timeouts += 1
                continue
            image, sample, current = item
            if calibration is None:
                calibration = current
                metadata.update(current)
                metadata["depth_source"] = "shared_z16"
            elif current != calibration:
                raise CameraError("CALIBRATION_CHANGED: shared SDK depth metadata changed")
            write_frame(image, sample)
        if calibration is None:
            raise CameraError("NO_DEPTH_FRAMES: no valid Z16 frame arrived within the recording window")
        metadata.update(empty_polls=timeouts, requested_seconds=seconds)
        return True
