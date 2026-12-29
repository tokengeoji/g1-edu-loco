# Author: Codex (IIC)
"""Keyboard to socket boundary. Never start a robot client or a CUDA process."""
import socket
import time
import unittest
from unittest.mock import Mock, patch

from .control import Controller
from .stair_session import StairSession
from .test_control import NativeClient


class StairSessionTest(unittest.TestCase):
    def setUp(self):
        self.client = NativeClient()
        self.client.state = 501
        self.client.GetFsmMode = Mock(return_value=(0, 0))
        self.proc = Mock()
        self.proc.poll.return_value = None
        self.factory = Mock(side_effect=self.start)
        self.ctrl = Controller(self.client, stair_factory=self.factory)

    def start(self):
        def spawn(args, **kwargs):
            fd, = kwargs["pass_fds"]
            self.assertEqual(args[-3:], [str(fd), "test-nic", "7"])
            self.assertIn("/opt/unitree_sdk2_python", kwargs["env"]["PYTHONPATH"])
            self.child = socket.fromfd(fd, socket.AF_UNIX, socket.SOCK_SEQPACKET)
            self.child.settimeout(.1)
            self.addCleanup(self.child.close)
            return self.proc
        with patch("subprocess.Popen", side_effect=spawn):
            job = StairSession("test-nic", 7)
        self.addCleanup(job.stop)
        return job

    def ready(self):
        self.assertIn("B0 계단 모드", self.ctrl.handle("s"))
        self.child.send(b"ready")
        self.assertIn("정지 목표 검사", self.ctrl.tick())

    def test_only_confirmed_stopped_501_starts_worker(self):
        self.client.state = 802
        self.ctrl.handle("s")
        self.factory.assert_not_called()
        self.client.state = 501
        self.client.velocity_code = 4
        self.ctrl.handle("s")
        self.factory.assert_not_called()
        self.client.velocity_code = 0
        self.ctrl.handle("s", cancel_requested=lambda: True)
        self.factory.assert_not_called()
        self.assertTrue(self.ctrl.stair_hold)

    def test_requires_ready_confirmation_and_new_forward_key(self):
        self.ctrl.handle("s")
        self.ctrl.handle("\r")
        self.ctrl.handle("i")
        self.child.send(b"ready")
        self.ctrl.tick()
        self.ctrl.handle("i")
        with self.assertRaises(socket.timeout):
            self.child.recv(64)
        self.ctrl.handle("\r")
        self.assertIn("가상 전진", self.ctrl.handle("i"))
        self.assertTrue(self.child.recv(64).startswith(b"i "))
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)])
        self.ctrl.handle("k")
        self.assertEqual(self.child.recv(64), b"")
        self.assertTrue(self.ctrl.stair_hold)
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)]*2)

    def test_release_requires_worker_exit_and_fresh_501(self):
        self.ready()
        self.ctrl.handle("b")
        self.ctrl.handle("\r")
        self.assertTrue(self.ctrl.stair_hold)
        self.proc.poll.return_value = 0
        self.ctrl.tick()
        self.ctrl.handle("b")
        self.client.state = 1
        self.ctrl.handle("\r")
        self.assertTrue(self.ctrl.stair_hold)
        self.client.state = 501
        self.ctrl.handle("b")
        self.ctrl.handle("\r")
        self.assertFalse(self.ctrl.stair_hold)
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)])

    def test_error_disarms_and_remains_locked(self):
        self.ready()
        self.child.send(b"error unsafe target")
        self.assertIn("unsafe target", self.ctrl.tick())
        self.ctrl.handle("i")
        self.assertEqual(self.child.recv(64), b"")
        self.assertTrue(self.ctrl.stair_hold)
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)])

    def test_mode_change_or_late_input_disarms(self):
        self.ready()
        self.client.GetFsmMode.return_value = (0, 1)
        self.assertIn("정적 상태 이탈", self.ctrl.handle("\r"))
        self.assertEqual(self.child.recv(64), b"")
        self.assertTrue(self.ctrl.stair_hold)

    def test_expired_key_does_not_rearm(self):
        self.ready()
        self.ctrl.handle("\r")
        self.assertIn("만료", self.ctrl.handle("i", received_at=time.monotonic()-1.1))
        self.assertEqual(self.child.recv(64), b"")

    def test_worker_timeout_and_terminal_shutdown(self):
        self.ready()
        self.ctrl.stairs.timeout = 0.
        self.assertIn("응답 중단", self.ctrl.tick())
        self.ctrl.close(force_stop=True)
        self.proc.wait.assert_called_once()
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)]*2)
