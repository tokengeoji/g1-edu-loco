# Author: Codex (IIC)
"""Read-only browser view of the RGB camera in a running Isaac simulation."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import ipaddress
import json
import queue
import threading
import time
from urllib.parse import urlsplit


PAGE = """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>G1 계단 학습 실시간 영상</title>
<style>
:root{color-scheme:dark;font-family:system-ui,sans-serif;background:#101722;color:#edf3f9}
*{box-sizing:border-box}
body{margin:0;padding:clamp(16px,3vw,42px)}
main{max-width:1360px;margin:auto}
header{display:flex;justify-content:space-between;align-items:center;gap:1rem;margin-bottom:16px}
h1,p{margin:0}
h1{font-size:clamp(1.25rem,2.5vw,2rem);font-weight:650}
#connection{color:#a5bccf;font-size:.92rem;white-space:nowrap}
#connection.live{color:#7cddb9}
figure{margin:0;background:#1c2635;aspect-ratio:16 / 9;display:grid;place-items:center;overflow:hidden;border-radius:12px}
figure img{display:block;width:100%;height:100%;object-fit:contain;grid-area:1/1}
#waiting{grid-area:1/1;color:#b9cbdc;padding:1rem;text-align:center}
img[hidden],#waiting[hidden]{display:none}
dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(112px,1fr));gap:1rem;margin:16px 0}
dt{color:#a5bccf;font-size:.83rem;margin-bottom:4px}
dd{margin:0;font-size:1.1rem;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
#detail{color:#a5bccf;line-height:1.35;font-size:.88rem}
</style>
</head>
<body>
<main>
<header><h1>G1 계단 학습</h1><p id="connection">영상 연결 중</p></header>
<figure><img id="live" hidden alt="학습 중인 G1과 계단의 실시간 Isaac Sim 영상"><p id="waiting">첫 카메라 프레임을 기다리고 있습니다.</p></figure>
<dl>
<div><dt>학습 갱신</dt><dd id="update">—</dd></div>
<div><dt>관찰 환경</dt><dd id="course">—</dd></div>
<div><dt>시뮬레이션 시간</dt><dd id="sim">—</dd></div>
<div><dt>시뮬레이션 수</dt><dd id="envs">—</dd></div>
</dl>
<p id="detail"></p>
</main>
<script>
const el = id => document.getElementById(id);
const live = el('live');
const courseNames = {up:'상승', down:'하강', continuous:'연속'};
const finite = value => typeof value === 'number' && Number.isFinite(value);
let streamLoaded = false;
const connect = () => { live.src = '/live.mjpeg'; };
live.addEventListener('error', () => { streamLoaded = false; setTimeout(connect, 2000); });
connect();
async function refresh() {
  try {
    const reply = await fetch('/status.json', {cache:'no-store'});
    if (!reply.ok) throw new Error('status unavailable');
    const s = await reply.json();
    const hasFrame = s.frame_id > 0;
    if (hasFrame && !streamLoaded) { live.hidden = false; el('waiting').hidden = true; streamLoaded = true; }
    const fresh = hasFrame && finite(s.frame_age_s) && s.frame_age_s < 3;
    el('connection').classList.toggle('live', fresh);
    el('connection').textContent = fresh ? '실시간 RGB' : hasFrame ? '최근 영상 · 새 프레임 대기' : '첫 프레임 대기';
    const update = s.ppo_updates ?? '—';
    el('update').textContent = finite(s.target_updates) ? update + ' / ' + s.target_updates : update;
    const frame = Object.assign({}, s, s.frame_status);
    const kind = frame.course ?? frame.kind;
    const height = finite(frame.rise_m) ? ' ' + (frame.rise_m * 100).toFixed(1) + ' cm' : '';
    const shownSlot = frame.shown_slot ?? frame.slot;
    const fallback = finite(shownSlot) ? '환경 ' + (shownSlot + 1) : '—';
    el('course').textContent = (courseNames[kind] ?? kind ?? fallback) + height;
    const simTime = frame.sim_s ?? frame.sim_time_s ?? frame.simulation_time_s;
    el('sim').textContent = finite(simTime) ? simTime.toFixed(2) + ' s' : '—';
    el('envs').textContent = finite(s.active_envs) && finite(s.physical_envs)
      ? s.active_envs + ' / ' + s.physical_envs : s.physical_envs ?? '—';
    el('detail').textContent = s.camera_error ?? (s.run_id ?? '');
  } catch {
    el('connection').classList.remove('live');
    el('connection').textContent = '연결 다시 시도 중';
  }
  setTimeout(refresh, 1000);
}
refresh();
</script>
</body>
</html>
""".encode()


class _LiveHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class _ViewerHandler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(5.)

    def log_message(self, *_):
        pass

    def _headers(self, status, content_type, length=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                         "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def _respond(self, status, content_type, body):
        self._headers(status, content_type, len(body))
        self.wfile.write(body)

    def do_GET(self):
        viewer = self.server.viewer
        path = urlsplit(self.path).path
        try:
            if path == "/":
                self._respond(200, "text/html; charset=utf-8", PAGE)
            elif path == "/status.json":
                payload = json.dumps(viewer.status(), allow_nan=False).encode()
                self._respond(200, "application/json", payload)
            elif path == "/frame.jpg":
                with viewer.condition:
                    frame = viewer.frame
                if frame is not None:
                    self._respond(200, "image/jpeg", frame)
                else:
                    self._respond(503, "text/plain", b"Waiting for the first RGB frame\n")
            elif path == "/live.mjpeg":
                self._stream(viewer)
            else:
                self._respond(404, "text/plain", b"Not found\n")
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def _stream(self, viewer):
        self._headers(200, "multipart/x-mixed-replace; boundary=frame")
        previous = 0
        while True:
            with viewer.condition:
                viewer.condition.wait_for(lambda: viewer.closed or viewer.frame_id != previous, timeout=10.)
                if viewer.closed:
                    return
                if viewer.frame_id == previous:
                    continue
                previous, image = viewer.frame_id, viewer.frame
            header = (f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(image)}\r\n"
                      f"X-Frame-Id: {previous}\r\n\r\n").encode()
            self.wfile.write(header + image + b"\r\n")


class LiveView:
    """Camera work stays on the simulator thread; JPEG and HTTP use CPU threads."""

    def __init__(self, *, bind="127.0.0.1", port=8765, width=1280, height=720, fps=10., run_id="",
                 allow_nonlocal=False):
        address = ipaddress.IPv4Address(bind)
        if not address.is_loopback and not allow_nonlocal:
            raise ValueError("A non-loopback viewer bind must be explicitly enabled")
        if not (320 <= width <= 1920 and 180 <= height <= 1080 and 0 < fps <= 30):
            raise ValueError("Choose a supported RGB resolution and frame rate")
        self.width, self.height, self.period = width, height, 1. / fps
        self.condition = threading.Condition()
        self.closed, self.frame_id, self.frame, self.frame_time = False, 0, None, None
        self._status = dict(run_id=run_id, width=width, height=height, frame_source="isaac_sim_rtx_rgb")
        self._pending = queue.Queue(maxsize=1)
        self._camera = None
        self._capture = False
        self._next_frame = 0.
        self._server = _LiveHTTPServer((str(address), port), _ViewerHandler)
        self._server.viewer = self
        self.url = f"http://{address}:{self._server.server_address[1]}"
        self._http_thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": .1}, daemon=True)
        self._encode_thread = threading.Thread(target=self._encode_loop, daemon=True)
        self._http_thread.start()
        self._encode_thread.start()

    def update_status(self, **fields):
        with self.condition:
            self._status.update(fields)

    def status(self):
        with self.condition:
            age = None if self.frame_time is None else time.monotonic() - self.frame_time
            return dict(self._status, frame_id=self.frame_id, frame_age_s=age)

    def attach_camera(self, device):
        """Create an optional RTX render product before the simulation reset."""
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom, UsdLux

        stage = omni.usd.get_context().get_stage()
        path = "/World/StairLiveCamera"
        camera = UsdGeom.Camera.Define(stage, path)
        camera.CreateFocalLengthAttr(24.)
        camera.CreateHorizontalApertureAttr(26.)
        camera.CreateVerticalApertureAttr(26. * self.height / self.width)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.05, 60.))
        self._pose_op = UsdGeom.Xformable(camera.GetPrim()).AddTransformOp()
        self._gf = Gf
        key = UsdLux.DistantLight.Define(stage, "/World/StairLiveKey")
        key.CreateIntensityAttr(2200.)
        key.CreateAngleAttr(15.)
        UsdGeom.Xformable(key.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(45., -22., -36.))
        fill = UsdLux.DistantLight.Define(stage, "/World/StairLiveFill")
        fill.CreateIntensityAttr(850.)
        fill.CreateAngleAttr(40.)
        UsdGeom.Xformable(fill.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-62., 15., 25.))
        self._camera = rep.create.render_product(path, resolution=(self.width, self.height))
        self._rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        self._rgb.attach(self._camera.path)
        self._params = rep.AnnotatorRegistry.get_annotator("camera_params")
        self._params.attach(self._camera.path)
        self.update_status(camera_device=str(device))

    def prepare(self, torso_pose):
        """Set the orbit camera before the already-scheduled stereo render."""
        self._capture = self._camera is not None and time.monotonic() >= self._next_frame
        if not self._capture:
            return
        self._next_frame = time.monotonic() + self.period
        x, y, z = torso_pose[:3].detach().cpu().tolist()
        gf = self._gf
        target = gf.Vec3d(x + .40, y, z - .06)
        eye = target + gf.Vec3d(1.60, -2.90, 1.25)
        self._expected_pose = gf.Matrix4d(1.0).SetLookAt(eye, target, gf.Vec3d(0., 0., 1.)).GetInverse()
        self._pose_op.Set(self._expected_pose)

    def capture(self):
        """Read genuine RGB pixels and verify the render used the live camera pose."""
        if not self._capture:
            return
        import numpy as np

        self._capture = False
        try:
            view = np.asarray(self._params.get_data()["cameraViewTransform"]).reshape(4, 4)
            actual_pose = np.linalg.inv(view)
            if not np.allclose(actual_pose, np.asarray(self._expected_pose), rtol=0., atol=2e-4):
                raise ValueError("RTX RGB camera pose is awaiting the current render")
            data = self._rgb.get_data()
            if isinstance(data, dict):
                data = data["data"]
            rgb = np.asarray(data)
            if rgb.shape not in ((self.height, self.width, 3), (self.height, self.width, 4)):
                raise ValueError(f"Unexpected RGB frame shape {rgb.shape}")
            self.publish_rgb(rgb[:, :, :3].copy())
            self.update_status(camera_error=None)
        except (KeyError, TypeError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            self.update_status(camera_error=str(exc))

    def publish_rgb(self, rgb):
        """Keep the newest CPU RGB frame without delaying physics to JPEG-encode."""
        if self.closed:
            return
        with self.condition:
            metadata = {key: self._status[key] for key in (
                        "slot", "shown_slot", "course", "rise_m", "sim_s", "sim_time_s", "simulation_time_s")
                        if key in self._status}
        try:
            self._pending.put_nowait((rgb, time.monotonic(), metadata))
        except queue.Full:
            try:
                self._pending.get_nowait()
            except queue.Empty:
                pass
            self._pending.put_nowait((rgb, time.monotonic(), metadata))

    def _encode_loop(self):
        from PIL import Image

        while not self.closed:
            try:
                rgb, captured, metadata = self._pending.get(timeout=.15)
            except queue.Empty:
                continue
            image = BytesIO()
            Image.fromarray(rgb).save(image, "JPEG", quality=86, subsampling=1)
            with self.condition:
                self.frame, self.frame_time = image.getvalue(), captured
                self.frame_id += 1
                self._status["frame_status"] = metadata
                self.condition.notify_all()

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self._server.shutdown()
        self._server.server_close()
        self._http_thread.join()
        self._encode_thread.join(timeout=1.)


_RELAY_PATHS = frozenset(("/", "/status.json", "/live.mjpeg", "/frame.jpg"))


def _pipe_to_container(port):
    """Relay one fixed viewer GET over SSH stdio into container loopback."""
    import socket
    import sys

    path = sys.stdin.buffer.read(100).decode("ascii").strip()
    if path not in _RELAY_PATHS:
        raise ValueError("Unknown viewer route")
    request = f"GET {path} HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n".encode()
    with socket.create_connection(("127.0.0.1", port), timeout=15.) as connection:
        connection.sendall(request)
        while chunk := connection.recv(65536):
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()


def _serve_ssh_tunnel(args):
    """Bind on the browser's local machine and forward to the remote Docker viewer."""
    import re
    import shlex
    import shutil
    import subprocess

    if (args.ssh_host.startswith("-")
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.container)):
        raise ValueError("Expected an SSH host and a Docker container name")
    remote = shlex.join([
        "docker", "exec", "-i", "-w", "/workspace/g1-stair-isaac", args.container,
        "/isaac-sim/kit/python/bin/python3", "-m", "simulation.isaaclab.stair_live", "stdio",
        "--remote-port", str(args.remote_port),
    ])
    ssh = shutil.which("ssh")
    if ssh is None:
        raise RuntimeError("OpenSSH is required on the computer running the browser")
    ssh_command = [ssh, "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", args.ssh_host, remote]

    class RelayHandler(_ViewerHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                self._respond(200, "text/html; charset=utf-8", PAGE)
                return
            if path not in _RELAY_PATHS:
                self.send_error(404)
                return
            with subprocess.Popen(ssh_command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as tunnel:
                try:
                    tunnel.stdin.write(path.encode("ascii"))
                    tunnel.stdin.close()
                    data = tunnel.stdout.read1(65536)
                    if not data:
                        self.send_error(502, "SSH transport could not reach the viewer")
                        return
                    while data:
                        self.wfile.write(data)
                        data = tunnel.stdout.read1(65536)
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    pass
                finally:
                    if tunnel.poll() is None:
                        tunnel.terminate()

    with _LiveHTTPServer(("127.0.0.1", args.local_port), RelayHandler) as server:
        print(f"Open http://127.0.0.1:{server.server_address[1]} on this computer.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    tunnel = commands.add_parser("tunnel", help="Open the viewer from a computer with SSH access")
    tunnel.add_argument("ssh_host", help="Existing SSH destination, e.g. user@server")
    tunnel.add_argument("container", help="Name of the already-running Isaac container")
    tunnel.add_argument("--local-port", type=int, default=8765)
    tunnel.add_argument("--remote-port", type=int, default=8765)
    origin = commands.add_parser("stdio", help=argparse.SUPPRESS)
    origin.add_argument("--remote-port", type=int, default=8765)
    args = parser.parse_args()
    if args.command == "tunnel":
        _serve_ssh_tunnel(args)
    else:
        _pipe_to_container(args.remote_port)


if __name__ == "__main__":
    main()
