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


CAMERA_RATE_HZ = 30
LIDAR_RATE_HZ = 10
MAX_FRAME_AGE_S = 0.3  # Wall-clock freshness cutoff for live acquisition.


def frame_due(stamp_ns, last_stamp_ns, rate_hz):
    return last_stamp_ns is None or (stamp_ns - last_stamp_ns) * rate_hz >= 1_000_000_000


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
                    "age_s": round(age, 3), "target_hz": meta["target_hz"], "stamp_ns": meta["stamp_ns"], "fresh": age <= MAX_FRAME_AGE_S,
                    "max_age_s": MAX_FRAME_AGE_S, "generation": meta["generation"],
                    "profile": meta[self.server.sensor],
                }).encode())
            elif action == b"F" and age <= MAX_FRAME_AGE_S:
                packet = io.BytesIO()
                np.savez(packet, metadata=json.dumps(meta), **arrays)
                self.request.sendall(packet.getbuffer())
        except OSError:
            return  # The reader closed or stopped consuming frames.


class FrameServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True


def start(sensor, pose, fetch_pose, *, stream="both"):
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
        server.sensor = sensor
        rate_hz = CAMERA_RATE_HZ if sensor == "camera" else LIDAR_RATE_HZ
        with renderer_context as renderer, sensor_publisher(sensor, stream=stream) as publish:
            sequence = 0
            last_stamp_ns, generation = None, None
            deadline = time.monotonic()
            while True:
                # Poll in wall time and gate actual exposure in simulation time.
                # A stalled world produces no new frames; it cannot refresh a stale sample.
                time.sleep(max(0, deadline - time.monotonic()))
                pose_time = time.monotonic()
                deadline = pose_time + 1 / rate_hz
                pose = fetch_pose("pose")
                if pose["model"] != path:
                    raise RuntimeError("시뮬레이터가 재시작되었습니다. 센서 모듈을 다시 시작하세요.")
                if pose["generation"] != generation:
                    generation, last_stamp_ns = pose["generation"], None
                stamp_ns = pose["stamp_ns"]
                if not frame_due(stamp_ns, last_stamp_ns, rate_hz):
                    # If the simulator is a few ms behind real time, retry the
                    # remaining interval rather than dropping an entire exposure.
                    remaining = 1 / rate_hz - (stamp_ns - last_stamp_ns) / 1e9
                    deadline = pose_time + max(.002, min(remaining, 1 / rate_hz))
                    continue
                data.qpos[:] = pose["qpos"]
                if model.nmocap:
                    data.mocap_pos[:] = pose["mocap_pos"]
                    data.mocap_quat[:] = pose["mocap_quat"]
                data.time = pose["time_s"]
                mujoco.mj_fwdPosition(model, data)
                if sensor == "camera":
                    rgb, depth, info = read_camera(model, data, renderer, stream=stream)
                    arrays = {key: value for key, value in (("rgb", rgb), ("depth_m", depth)) if value is not None}
                else:
                    xyz, info = read_lidar(model, data)
                    arrays = {"lidar_xyz_m": xyz}
                sequence += 1
                last_stamp_ns = stamp_ns
                publish(arrays, info, stamp_ns)
                frame = {sensor: info, "sim_time_s": float(data.time), "stamp_ns": stamp_ns, "sequence": sequence,
                         "generation": generation, "target_hz": rate_hz}
                frame.update(pose.get("scene_info", {}))
                server.latest = (frame, arrays, pose_time)
                if sequence == 1:
                    server.server_activate()
                    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
                    resources.callback(server.shutdown)
                    print(f"g1 {sensor} · {rate_hz} Hz · Ctrl+C로 종료", flush=True)


def request(sensor, model_path, action, generation=None):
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
        status = json.loads(payload)
        if generation is not None and generation != status.get("generation"):
            status["fresh"] = False
        return status
    if not payload:
        raise RuntimeError(f"g1 {sensor}의 새 측정값을 받을 수 없습니다.")
    with np.load(io.BytesIO(payload), allow_pickle=False) as packet:
        meta = json.loads(str(packet["metadata"]))
        if generation is not None and generation != meta["generation"]:
            raise RuntimeError(f"g1 {sensor} 재설정 후 첫 프레임 대기 중입니다.")
        return meta, {
            key: packet[key] for key in packet.files if key != "metadata"
        }


def view_camera(model_path, fetch_pose):
    import glfw
    from OpenGL import GL

    # Read one frame before opening a window so an inactive camera shows a CLI error.
    def frame():
        pose = fetch_pose("pose")
        if pose["model"] != model_path:
            raise RuntimeError("시뮬레이터가 재시작되었습니다.")
        meta, arrays = request("camera", model_path, b"F", pose["generation"])
        if "rgb" not in arrays or "depth_m" not in arrays:
            raise RuntimeError("RGB와 깊이를 함께 보려면 g1 camera start --stream both 로 카메라를 켜세요.")
        return meta, arrays

    meta, arrays = frame()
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
            glfw.set_window_title(window, f'G1 RGB | Depth ({low:g}-{high:g} m)  {meta["sim_time_s"]:.2f} s')
            glfw.swap_buffers(window)
            glfw.wait_events_timeout(1 / CAMERA_RATE_HZ)
            if not glfw.window_should_close(window):
                meta, arrays = frame()
    finally:
        glfw.terminate()


def main():
    from g1_walk import CAPTURE_DIR, client

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sensor", choices=["camera", "lidar"])
    parser.add_argument("action", choices=["start", "status", "capture", "view"])
    parser.add_argument("--stream", choices=["depth", "color", "both"],
                        help="select streams for camera start (default: both)")
    args = parser.parse_args()
    if args.stream and (args.sensor, args.action) != ("camera", "start"):
        parser.error("--stream is available for camera start")
    if args.action == "view" and args.sensor != "camera":
        parser.error("view is available for the camera")
    pose = client("pose")
    if args.action == "start":
        start(args.sensor, pose, client, stream=args.stream or "both")
    elif args.action == "status":
        print(json.dumps(request(args.sensor, pose["model"], b"S", pose["generation"])))
    elif args.action == "view":
        view_camera(pose["model"], client)
    else:
        meta, arrays = request(args.sensor, pose["model"], b"F", pose["generation"])
        print(save_frame(CAPTURE_DIR, meta, **arrays))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"g1: {error}")
