# Author: Codex (IIC)
"""Run an independently started sensor on poses from the active MuJoCo instance."""
import argparse
from contextlib import ExitStack, nullcontext
import errno
import hashlib
import io
import json
import socket
import socketserver
import sys
import threading
import time

import mujoco
import numpy as np

from g1_sensors import CAMERA_RANGE_M, HEIGHT, WIDTH, read_camera, read_lidar, save_frame


RATE_HZ = 10


def address(sensor, model_path):
    # The frozen MJB has a unique path for each simulation session.
    session = hashlib.sha256(str(model_path).encode()).hexdigest()[:32]
    return "\0g1-edu-" + session + "-" + sensor


def is_running(sensor, model_path):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
        peer.setblocking(False)
        return peer.connect_ex(address(sensor, model_path)) == 0


class FrameRequest(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(2)
        try:
            action = self.request.recv(1)
            if not action:  # A readiness probe.
                return
            meta, arrays, published = self.server.latest
            age = time.monotonic() - published
            if action == b"S":
                self.request.sendall(json.dumps({
                    "running": True, "frame": meta["sequence"], "sim_time_s": meta["sim_time_s"],
                    "age_s": round(age, 3), "target_hz": RATE_HZ,
                }).encode())
            elif action == b"F" and age < 2:
                packet = io.BytesIO()
                np.savez(packet, metadata=json.dumps(meta), **arrays)
                self.request.sendall(packet.getbuffer())
        except OSError:
            return  # The reader closed or stopped consuming frames.


class FrameServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True


def start(sensor, pose, fetch_pose):
    from ros_sensors import sensor_publisher

    path = pose["model"]
    model = mujoco.MjModel.from_binary_path(str(path))
    data = mujoco.MjData(model)
    endpoint = address(sensor, path)
    with FrameServer(endpoint, FrameRequest, bind_and_activate=False) as server, ExitStack() as resources:
        try:
            server.server_bind()
        except OSError as error:
            if error.errno == errno.EADDRINUSE:
                raise RuntimeError(f"g1 {sensor} 이미 실행 중입니다.") from error
            raise
        if sensor == "camera":
            renderer_context = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
        else:
            renderer_context = nullcontext()
        with renderer_context as renderer, sensor_publisher(sensor) as publish:
            sequence = 0
            deadline = time.monotonic()
            while True:
                if pose["model"] != path:
                    raise RuntimeError("시뮬레이터가 재시작되었습니다. 센서 모듈을 다시 시작하세요.")
                data.qpos[:] = pose["qpos"]
                if model.nmocap:
                    data.mocap_pos[:] = pose["mocap_pos"]
                    data.mocap_quat[:] = pose["mocap_quat"]
                data.time = pose["time_s"]
                mujoco.mj_fwdPosition(model, data)
                if sensor == "camera":
                    rgb, depth, info = read_camera(model, data, renderer)
                    arrays = {"rgb": rgb, "depth_m": depth}
                else:
                    xyz, info = read_lidar(model, data)
                    arrays = {"lidar_xyz_m": xyz}
                sequence += 1
                stamp_ns = pose["stamp_ns"]
                publish(arrays, info, stamp_ns)
                frame = {sensor: info, "sim_time_s": float(data.time), "stamp_ns": stamp_ns, "sequence": sequence}
                frame.update(pose.get("scene_info", {}))
                server.latest = (frame, arrays, time.monotonic())
                if sequence == 1:
                    server.server_activate()
                    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
                    resources.callback(server.shutdown)
                    print(f"g1 {sensor} · {RATE_HZ} Hz · Ctrl+C로 종료", flush=True)
                deadline = max(deadline + 1 / RATE_HZ, time.monotonic())
                time.sleep(max(0, deadline - time.monotonic()))
                pose = fetch_pose("pose")


def request(sensor, model_path, action):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
        peer.settimeout(3)
        try:
            peer.connect(address(sensor, model_path))
        except ConnectionRefusedError:
            if action == b"S":
                return {"running": False}
            raise RuntimeError(f"먼저 별도 터미널에서 g1 {sensor} start를 실행하세요.") from None
        peer.sendall(action)
        with peer.makefile("rb") as stream:
            payload = stream.read()
    if action == b"S":
        return json.loads(payload)
    if not payload:
        raise RuntimeError(f"g1 {sensor}의 새 측정값을 받을 수 없습니다.")
    with np.load(io.BytesIO(payload), allow_pickle=False) as packet:
        return json.loads(str(packet["metadata"])), {
            key: packet[key] for key in packet.files if key != "metadata"
        }


def view_camera(model_path):
    import glfw
    from OpenGL import GL

    # Read one frame before opening a window so an inactive camera shows a CLI error.
    meta, arrays = request("camera", model_path, b"F")
    if not glfw.init():
        raise RuntimeError("카메라 창을 열 수 없습니다. Ubuntu 데스크톱에서 실행하세요.")
    try:
        window = glfw.create_window(WIDTH * 2, HEIGHT, "G1 RGB | Depth", None, None)
        if not window:
            raise RuntimeError("카메라 표시 창을 만들 수 없습니다.")
        glfw.make_context_current(window)
        while not glfw.window_should_close(window):
            low, high = CAMERA_RANGE_M
            depth = np.nan_to_num(arrays["depth_m"], nan=high)
            gray = (255 * (1 - np.clip((depth - low) / (high - low), 0, 1))).astype(np.uint8)
            preview = np.hstack((arrays["rgb"], np.repeat(gray[:, :, None], 3, axis=2)))
            width, height = glfw.get_framebuffer_size(window)
            GL.glViewport(0, 0, width, height)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT)
            zoom = min(width / (WIDTH * 2), height / HEIGHT)
            GL.glWindowPos2i(int((width - WIDTH * 2 * zoom) / 2), int((height - HEIGHT * zoom) / 2))
            GL.glPixelZoom(zoom, zoom)
            GL.glDrawPixels(WIDTH * 2, HEIGHT, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, np.ascontiguousarray(preview[::-1]))
            glfw.set_window_title(window, f'G1 RGB | Depth (0.2-5 m)  {meta["sim_time_s"]:.2f} s')
            glfw.swap_buffers(window)
            glfw.wait_events_timeout(1 / RATE_HZ)
            if not glfw.window_should_close(window):
                meta, arrays = request("camera", model_path, b"F")
    finally:
        glfw.terminate()


def main():
    from g1_walk import CAPTURE_DIR, client

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sensor", choices=["camera", "lidar"])
    parser.add_argument("action", choices=["start", "status", "capture", "view"])
    args = parser.parse_args()
    if args.action == "view" and args.sensor != "camera":
        parser.error("view is available for the camera")
    pose = client("pose")
    if args.action == "start":
        start(args.sensor, pose, client)
    elif args.action == "status":
        print(json.dumps(request(args.sensor, pose["model"], b"S")))
    elif args.action == "view":
        view_camera(pose["model"])
    else:
        meta, arrays = request(args.sensor, pose["model"], b"F")
        print(save_frame(CAPTURE_DIR, meta, **arrays))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"g1: {error}")
