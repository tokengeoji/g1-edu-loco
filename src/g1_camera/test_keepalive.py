# Author: Codex (IIC)
"""Test camera lifecycle without opening USB, ROS or robot connections."""

import contextlib
import io
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from . import __main__ as cli, keepalive, realsense


class CameraServiceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        runtime = patch.object(keepalive, "RUNTIME", self.root)
        runtime.start()
        self.addCleanup(runtime.stop)

    def test_mapping_uses_usb_ancestry_and_actual_device_numbers(self):
        camera = self.root / "bus/usb/devices/2-2.1"
        camera.mkdir(parents=True)
        (camera / "idVendor").write_text("8086")
        (camera / "idProduct").write_text("0b3a")
        video = self.root / "class/video4linux/video4"
        video.mkdir(parents=True)
        (video / "device").symlink_to(camera / "2-2.1:1.3")
        (video / "dev").write_text("81:4")
        self.assertIn("video4", keepalive.mapping_error(self.root, self.root))
        (self.root / "video4").symlink_to("/dev/null")
        self.assertIn("video4", keepalive.mapping_error(self.root, self.root))
        (video / "dev").write_text("1:3")
        self.assertIsNone(keepalive.mapping_error(self.root, self.root))
        other = video.with_name("video18")
        other.mkdir()
        (other / "device").symlink_to(camera / "2-2.1:1.3")
        self.assertIn("video18", keepalive.mapping_error(self.root, self.root, strict=True))
        self.assertIsNone(keepalive.mapping_error(self.root, self.root))
        (other / "device").unlink()
        (other / "device").symlink_to(camera / "2-2.1:1.0")
        self.assertIn("video18", keepalive.mapping_error(self.root, self.root))

    def test_setup_recovers_only_blocked_old_supervisor(self):
        with patch.object(keepalive, "active", return_value=True), \
                patch.object(keepalive, "check", return_value=0), \
                patch.object(keepalive, "_query", return_value=None), \
                patch.object(keepalive, "status", return_value={}) as state, \
                patch.object(keepalive, "mapping_error", side_effect=[None, "video18"]), \
                patch.object(keepalive.subprocess, "Popen") as spawn:
            self.assertEqual(cli.main(["setup"]), 0)
            spawn.assert_not_called()
            state.return_value = {"error": "D435i 영상 장치 매핑 누락 · /dev/video18"}
            self.assertEqual(cli.main(["setup"]), 0)
            self.assertEqual(spawn.call_args.args[0][-1], "recover")

    def test_worker_never_reopens_usb_when_another_supervisor_owns_it(self):
        import fcntl
        channel, worker = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        with channel, (self.root / "camera-usb.lock").open("a") as lock, patch.object(cli.publish, "start") as start:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assertEqual(keepalive._stream(worker.detach()), 1)
            self.assertIn("기존 작업자", json.loads(channel.recv(4096))["error"])
            start.assert_not_called()

    def test_active_service_prevents_a_second_camera_start(self):
        with patch.object(keepalive, "active", return_value=True), \
                patch.object(keepalive, "check", return_value=0) as check, \
                patch.object(cli.publish, "start") as start:
            self.assertEqual(cli.main(["start"]), 0)
        check.assert_called_once()
        start.assert_not_called()

    def test_busy_retries_depth_in_fresh_process_only_once(self):
        busy = realsense._classify(RuntimeError("xioctl(VIDIOC_S_FMT) failed, errno=16"), "OPEN_FAILED")
        with patch.object(cli.publish, "start", side_effect=busy) as start:
            for expected in ("both", "depth", "depth"):
                channel, worker = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
                with channel:
                    self.assertEqual(keepalive._stream(worker.detach()), 1)
                    error = json.loads(channel.recv(4096))["error"]
                    self.assertIn("동시 연결" if expected == "both" else "깊이 단독 연결 실패", error)
                self.assertEqual(start.call_args.args[0].stream, expected)

    def test_partial_camera_never_marks_depth_healthy(self):
        state = dict(color_source="videohub", valid_color_frames=92, valid_depth_frames=0,
                     depth_error="DEVICE_BUSY")
        with patch.object(keepalive, "status", return_value=state), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(keepalive.check(), 1)
            self.assertIn("깊이 미수신", keepalive.describe(state))
            self.assertIn("92", keepalive.describe(state))

    def test_front_timeout_does_not_report_a_healthy_pair(self):
        state = dict(model="D435i", width=640, height=480, color_source="videohub", depth_fps=60,
                     valid_color_frames=0, valid_depth_frames=90, color_error="미수신")
        with patch.object(keepalive, "status", return_value=state), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(keepalive.check(), 1)
            self.assertIn("깊이 640×480", keepalive.describe(state))
            self.assertIn("컬러 미수신", keepalive.describe(state))
            state.pop("color_error")
            state["valid_color_frames"] = 35
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(keepalive.check(.1), 0)

    def test_status_requires_current_frames_and_minimum_counts_when_waiting(self):
        state = dict(model="test", width=640, height=480, color_fps=30, depth_fps=60,
                     valid_color_frames=30, valid_depth_frames=61)
        with patch.object(keepalive.socket, "socket") as socket_type:
            client = socket_type.return_value.__enter__.return_value
            old = dict(state, monotonic_ns=time.monotonic_ns() - 5_000_000_000)
            client.recv.return_value = json.dumps(old).encode()
            self.assertIn("error", keepalive.status())
        with patch.object(keepalive, "status", return_value=state), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["status", "--wait", "1"]), 0)
        state["valid_color_frames"] = 1
        with patch.object(keepalive, "status", return_value=state), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(keepalive.check(.001), 1)

    def test_retry_after_missing_mapping_and_worker_exit(self):
        # Exercise real descriptor passing, worker EOF, retry and clean shutdown.
        program = """
import json, socket, sys, time
with socket.socket(fileno=int(sys.argv[1])) as channel:
    channel.send(json.dumps(dict(monotonic_ns=time.monotonic_ns(),
        valid_color_frames=35, valid_depth_frames=70, model='D435i',
        width=640, height=480, color_fps=30, depth_fps=60)).encode())
    time.sleep(5)
"""
        workers = []
        popen = subprocess.Popen

        def launch(argv, **kwargs):
            code = "raise SystemExit(1)" if not workers else program
            child = popen([argv[0], "-c", code, argv[-1]], **kwargs)
            workers.append(child)
            return child

        until = time.monotonic() + 5
        pending = []
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
            listener.bind(str(self.root / "camera.sock"))
            listener.listen()

            def stopping():
                if pending:
                    with pending.pop() as client:
                        state = json.loads(client.recv(4096))
                        if "error" not in state:
                            return True
                self.assertLess(time.monotonic(), until)
                client = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
                client.settimeout(1)
                client.connect(str(self.root / "camera.sock"))
                pending.append(client)
                time.sleep(.01)
                return False

            with patch.object(keepalive, "mapping_error", side_effect=["missing", None, None]), \
                    patch.object(keepalive, "RETRY_SECONDS", .02), \
                    patch.object(keepalive.subprocess, "Popen", side_effect=launch):
                keepalive._supervise(listener, stopping)
        self.assertEqual(len(workers), 2)
        self.assertTrue(all(child.poll() is not None for child in workers))
