# Author: Codex (IIC)
"""One persistent D435i publisher per operator container, with local health checks."""

import fcntl
import json
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace


RUNTIME = Path("/run/g1-tools")
RETRY_SECONDS = 5
STALE_SECONDS = 3
STARTUP_SECONDS = 20


def active():
    """The lock includes the interval between successive SDK sessions."""
    try:
        with (RUNTIME / "camera.lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        pass
    return False


def mapping_error(sysfs=Path("/sys"), devices=Path("/dev"), *, strict=False):
    """Check Docker's video devices against the USB parent before opening the SDK."""
    cameras = []
    for usb in (sysfs / "bus/usb/devices").glob("*"):
        if not (usb / "idVendor").is_file():
            continue
        if ((usb / "idVendor").read_text().strip().lower() == "8086" and
                (usb / "idProduct").read_text().strip().lower() == "0b3a"):
            cameras.append(usb.resolve())
    if len(cameras) != 1:
        return f"D435i USB 장치 {len(cameras)}대 감지 · 한 대 필요"
    nodes = [node for node in (sysfs / "class/video4linux").glob("video*")
             if cameras[0] in (node / "device").resolve().parents]
    if not nodes:
        return "D435i 영상 장치가 아직 등록되지 않았습니다."
    missing = []
    available = set()
    for node in sorted(nodes):
        device = devices / node.name
        if not device.is_char_device():
            missing.append(node)
            continue
        number = device.stat().st_rdev
        if (node / "dev").read_text().strip() != f"{os.major(number)}:{os.minor(number)}":
            missing.append(node)
        else:
            available.add((node / "device").resolve())
    # A capture node can still stream if a sibling metadata node changed
    # number. Let librealsense enumerate and verify the actual stream profile.
    if not strict:
        missing = [node for node in missing if (node / "device").resolve() not in available]
    if missing:
        return "D435i 영상 장치 매핑 누락 · " + ", ".join(str(devices / node.name) for node in missing)
    return None


def _stream(fd):
    # A new process gives each retry a clean ROS context and SDK/CUDA lifetime.
    from . import publish, realsense
    width, height, fps = realsense.G1_DEPTH_PROFILE
    preference = RUNTIME / "prefer-videohub"
    depth_only = preference.exists()
    args = SimpleNamespace(stream="depth" if depth_only else "both", width=width, height=height, fps=fps,
                           device_index=None, timeout_s=5.,
                           color_backend=os.environ.get("G1_CAMERA_COLOR_BACKEND", "cpu"))
    with socket.socket(fileno=fd) as channel, (RUNTIME / "camera-usb.lock").open("a") as usb:
        def report(values):
            channel.send(json.dumps(values, ensure_ascii=False).encode())

        try:
            fcntl.flock(usb, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            report({"error": "D435i 기존 작업자 실행 중"})
            return 1
        try:
            publish.start(args, shared=True, heartbeat=report)
        except Exception as error:
            if (not depth_only and isinstance(error, realsense.CameraError)
                    and str(error).startswith("DEVICE_BUSY:")):
                # Exit fully. A failed SDK open can leave inheritable V4L2
                # descriptors, even across exec. The supervisor waits for exit.
                preference.touch()
                report({"error": "USB 동시 연결 사용 중 · 다음 실행부터 깊이 단독 및 Unitree 전방 컬러"})
                return 1
            detail = ("D435i 깊이 단독 연결 실패 · " if depth_only else "") + str(error)
            report({"error": detail[:500]})
            return 1
    return 0


def _start():
    channel, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
        with child:
            fd = child.fileno()
            worker = subprocess.Popen(
                [sys.executable, "-B", "-m", __name__, str(fd)],
                pass_fds=(fd,), stdin=subprocess.DEVNULL)
    except OSError:
        channel.close()
        raise
    return worker, channel


def _stop(worker):
    if worker.poll() is None:
        worker.terminate()
        try:
            worker.wait(timeout=2)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()


def _supervise(listener, stopping):
    state = {"error": "D435i 시작 중"}
    next_try = 0.
    worker = channel = None
    try:
        while not stopping():
            now = time.monotonic()
            if worker is None and now >= next_try:
                next_try = now + RETRY_SECONDS
                try:
                    error = mapping_error()
                    if error:
                        state = {"error": error}
                    else:
                        worker, channel = _start()
                        state = {"error": "D435i 스트림 시작 중"}
                        deadline = now + STARTUP_SECONDS
                except OSError as exc:
                    state = {"error": str(exc)}
            ready, _, _ = select.select([listener, channel] if channel else [listener], [], [], .25)
            if channel in ready:
                try:
                    packet = channel.recv(4096)
                except ConnectionResetError:
                    packet = b""
                if packet:
                    state = json.loads(packet)
                    deadline = time.monotonic() + STALE_SECONDS
                else:
                    deadline = 0.
            if worker and time.monotonic() >= deadline:
                if deadline:
                    state = {"error": "D435i 유효한 컬러·깊이 수신 시간 초과"}
                elif "error" not in state:
                    state = {"error": "D435i 스트림 종료"}
                _stop(worker)
                worker = None
                channel.close()
                channel = None
                next_try = time.monotonic() + RETRY_SECONDS
            if listener in ready:
                with listener.accept()[0] as client:
                    try:
                        client.send(json.dumps(state, ensure_ascii=False).encode(), socket.MSG_DONTWAIT)
                    except (BrokenPipeError, ConnectionResetError, BlockingIOError):
                        pass
    finally:
        if worker:
            _stop(worker)
        if channel:
            channel.close()


def run(recovery=False):
    RUNTIME.mkdir(parents=True, exist_ok=True)
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    name = "camera-setup" if recovery else "camera"
    with (RUNTIME / (name + ".lock")).open("a") as lock, socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("D435i 상시 실행 중 · g1 camera status로 확인하세요.")
        address = RUNTIME / (name + ".sock")
        if address.is_socket():
            address.unlink()
        listener.bind(str(address))
        listener.listen()
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        try:
            # Hand back to a pre-update supervisor if its mapping becomes valid.
            def stopping():
                return stopped or (recovery and (not active() or mapping_error(strict=True) is None))
            _supervise(listener, stopping)
        finally:
            address.unlink(missing_ok=True)


def _query(name):
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
        client.settimeout(.05)
        try:
            client.connect(str(RUNTIME / (name + ".sock")))
            state = json.loads(client.recv(4096))
        except (OSError, ValueError):
            return None
    if "error" not in state:
        age = time.monotonic_ns() - state["monotonic_ns"]
        if not 0 <= age <= STALE_SECONDS * 1_000_000_000:
            return {"error": "D435i 수신 시각 만료"}
    return state


def status():
    return _query("camera-setup") or _query("camera") or {"error": "D435i 상시 실행 상태를 확인할 수 없습니다."}


def setup(wait=20):
    """Start once, including when an older supervisor rejects a missing sibling."""
    RUNTIME.mkdir(parents=True, exist_ok=True)
    state = status()
    recovery = active()
    if recovery and not (state.get("error", "").startswith("D435i 영상 장치 매핑 누락")
                         and mapping_error() is None and mapping_error(strict=True)):
        return check(wait)
    if _query("camera-setup") is None:
        subprocess.Popen([sys.executable, "-B", "-m", __name__, "recover" if recovery else "run"],
                         start_new_session=True, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return check(wait)


def describe(state):
    if "error" in state:
        return "카메라 미수신 · " + state["error"]
    if state.get("color_source") == "videohub":
        front = state.get("color_error") or f"640×360 유효 프레임 {state['valid_color_frames']}"
        if state.get("depth_error"):
            return f"Unitree videohub 전방 컬러 {front} · D435i 깊이 미수신 · {state['depth_error']}"
        return (f"{state['model']} · 깊이 {state['width']}×{state['height']} "
                f"{state['depth_fps']} Hz 설정 · 유효 프레임 {state['valid_depth_frames']} · "
                f"Unitree videohub 전방 컬러 {front}")
    return (f"{state['model']} · {state['width']}×{state['height']} · "
            f"컬러 {state['color_fps']} Hz / 깊이 {state['depth_fps']} Hz 설정 · "
            f"유효 프레임 {state['valid_color_frames']} / {state['valid_depth_frames']}")


def check(wait=0):
    end = time.monotonic() + wait
    while True:
        state = status()
        if ("error" not in state and not state.get("color_error") and not state.get("depth_error")
                and (not wait or min(state["valid_color_frames"], state["valid_depth_frames"]) >= 30)):
            print(describe(state))
            return 0
        if time.monotonic() >= end:
            print(describe(state), file=sys.stderr)
            return 1
        time.sleep(min(.25, max(0., end - time.monotonic())))


if __name__ == "__main__":
    if sys.argv[1] in ("recover", "run"):
        from . import keepalive
        raise SystemExit(keepalive.run(recovery=sys.argv[1] == "recover"))
    raise SystemExit(_stream(int(sys.argv[1])))
