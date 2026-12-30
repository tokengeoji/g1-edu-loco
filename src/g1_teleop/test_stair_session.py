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
        self.client.state = 802
        self.client.GetFsmMode = Mock(return_value=(0, 0))
        self.client.SwitchToUserCtrl = Mock(return_value=0)
        self.client.SwitchToInternalCtrlLast = Mock(return_value=0)
        self.proc = Mock()
        self.proc.poll.return_value = None
        self.factory = Mock(side_effect=self.start)
        self.ctrl = Controller(self.client, stair_factory=self.factory)

    def start(self):
        def spawn(args, **kwargs):
            fd, = kwargs["pass_fds"]
            if self.ctrl.rise_cm is not None:
                self.assertEqual(args[-2:], ["--single-step", "18"])
                args = args[:-2]
            self.assertEqual(args[-4:], ["--b0-steps", str(fd), "test-nic", "7"])
            self.assertIn("/opt/unitree_sdk2_python", kwargs["env"]["PYTHONPATH"])
            self.child = socket.fromfd(fd, socket.AF_UNIX, socket.SOCK_SEQPACKET)
            self.child.settimeout(.1)
            self.addCleanup(self.child.close)
            return self.proc
        with patch("subprocess.Popen", side_effect=spawn):
            job = StairSession("test-nic", 7, self.ctrl.rise_cm)
        self.addCleanup(job.stop)
        return job

    def ready(self):
        self.assertIn("B0 정책 선택", self.ctrl.handle("s"))
        self.child.send(b"ready")
        self.child.send(f"preview {time.monotonic_ns()+1_000_000_000}".encode())
        note = self.ctrl.tick()
        self.assertIn("모터 송신 없음", note)
        self.assertIn("Enter", note)

    def enter(self):
        self.ready()
        self.assertIn("요청 수락", self.ctrl.handle("\r"))
        self.client.SwitchToUserCtrl.assert_called_once_with()
        self.assertTrue(self.child.recv(128).startswith(b"switch "))
        self.client.state = 1000
        self.ctrl.tick()
        self.assertTrue(self.child.recv(64).startswith(b"owner "))
        self.child.send(b"active")
        note = self.ctrl.tick()
        self.assertIn("송신 시작", note)
        self.assertIn("속도 0 요청 중에도 발이 움직일 수 있음", note)

    def test_same_policy_continuous_and_one_step_without_options(self):
        self.ctrl.handle("z")  # Built-in scales stay with that controller.
        self.enter()
        self.assertIn("0.500", self.ctrl.handle("i"))
        self.assertEqual(self.child.recv(128).split()[::2], [b"i", b"0.5"])
        self.child.send(b"step ready stale")
        self.ctrl.tick()
        self.assertEqual(self.ctrl.moving_key, "i")
        self.assertIn("예약 없음", self.ctrl.handle("n"))
        self.assertEqual(self.child.recv(128), b"k")
        self.assertIn("예약 없음", self.ctrl.handle("\r"))
        self.child.send(b"step ready ready")
        self.ctrl.tick()
        self.assertIn("Enter", self.ctrl.handle("n"))
        self.assertIn("0.500", self.ctrl.handle("\r"))
        self.assertEqual(self.child.recv(128).split()[::2], [b"step", b"0.5"])
        self.assertIsNone(self.ctrl.moving_key)
        until = self.ctrl.active_input_deadline
        self.assertIn("예약 없음", self.ctrl.handle("i"))
        self.assertEqual(self.ctrl.active_input_deadline, until)
        self.child.send(b"step settle stopping")
        self.ctrl.tick()
        self.assertIsNone(self.ctrl.active_input_deadline)
        self.assertIn("예약 없음", self.ctrl.handle("n"))
        self.child.send(b"step ready ready")
        self.ctrl.tick()
        self.assertIn("예약 없음", self.ctrl.handle("i"))
        self.ctrl.stairs.repeat_until = 0.
        self.assertIn("0.500", self.ctrl.handle("i"))
        self.assertEqual(self.child.recv(128).split()[::2], [b"i", b"0.5"])
        self.factory.assert_called_once()
        self.client.SwitchToUserCtrl.assert_called_once()
        self.client.SwitchToInternalCtrlLast.assert_not_called()

    def test_b0_speed_does_not_change_native_speed(self):
        self.enter()
        self.ctrl.handle("z")
        self.assertAlmostEqual(self.ctrl.b0_speed, .45)
        self.assertAlmostEqual(self.ctrl.effective_straight_speed, .30)
        self.ctrl.handle("+")
        self.ctrl.handle("+")
        self.assertAlmostEqual(self.ctrl.b0_speed, .50)
        self.assertAlmostEqual(self.ctrl.effective_straight_speed, .30)
        self.assertIn("0.500 m/s", self.ctrl.handle("f"))

    def test_one_step_needs_fresh_selection_after_stopping(self):
        self.ctrl.rise_cm = 18
        self.enter()
        self.assertIn("예약 없음", self.ctrl.handle("n"))
        self.assertIn("예약 없음", self.ctrl.handle("\r"))
        self.child.send(b"step ready ready")
        self.ctrl.tick()
        self.ctrl.handle("i")
        self.assertEqual(self.child.recv(128), b"k")
        for _ in range(2):
            self.assertIn("Enter", self.ctrl.handle("n"))
            self.assertIn("한 단 요청", self.ctrl.handle("\r"))
            self.assertTrue(self.child.recv(128).startswith(b"step "))
            deadline = self.ctrl.stairs.deadline
            self.assertIsNone(self.ctrl.moving_key)
            self.ctrl.handle("\r")
            self.ctrl.handle("n")
            self.assertEqual(deadline, self.ctrl.stairs.deadline)
            self.child.send(b"step settle stopping")
            self.ctrl.tick()
            self.assertFalse(self.ctrl.stairs.deadline)
            self.ctrl.handle("n")
            self.child.send(b"step ready ready")
            self.ctrl.tick()
            self.assertIn("예약 없음", self.ctrl.handle("\r"))
        self.ctrl.handle("n")
        self.ctrl.handle("k")
        self.assertEqual(self.child.recv(128), b"k")
        self.assertIn("예약 없음", self.ctrl.handle("\r"))
        self.ctrl.handle("n")
        self.ctrl._confirm_deadline = 0.
        self.assertIn("만료", self.ctrl.handle("\r"))
        self.client.SwitchToInternalCtrlLast.assert_not_called()

    def test_walk_to_run_request_is_separate_from_user_control(self):
        self.client.state = 501
        self.ctrl.handle("2")
        note = self.ctrl.handle("\r")
        self.assertIn("FSM 802 요청 수락", note)
        self.assertIn("현재 FSM=501", note)
        self.assertIn("인계 요청 없음", self.ctrl.handle("s"))
        self.client.state = 802
        self.assertIn("현재 FSM=802", self.ctrl.handle("f"))
        self.factory.assert_not_called()
        self.client.SwitchToUserCtrl.assert_not_called()
        self.enter()
        self.assertEqual([call for call in self.client.calls if call[0] == "fsm"], [("fsm", 802)])

    def test_only_manual_selection_can_take_ownership(self):
        self.ctrl.handle("S")
        self.factory.assert_not_called()
        self.ctrl.handle("i")
        self.ctrl.handle("s")
        self.ctrl.handle("\r")
        self.ctrl.handle("i")
        self.child.send(b"ready")
        self.child.send(f"preview {time.monotonic_ns()+1_000_000_000}".encode())
        self.ctrl.tick()
        self.ctrl.handle("i")
        self.ctrl.handle("\r", cancel_requested=lambda: True)
        self.client.SwitchToUserCtrl.assert_not_called()
        self.ctrl.handle("\r")
        self.ctrl.tick()
        self.ctrl.handle("i")
        self.assertTrue(self.child.recv(128).startswith(b"switch "))
        # An accepted RPC alone never supplies an owner lease.
        with self.assertRaises(socket.timeout):
            self.child.recv(64)
        self.assertEqual(self.client.wrapper_calls, [("Move", .3, 0., 0.), ("StopMove",)])
        self.client.state = 1000
        self.ctrl._next_check = 0.
        self.ctrl.tick()
        self.assertTrue(self.child.recv(64).startswith(b"owner "))
        self.ctrl.handle("i")
        self.assertIsNone(self.ctrl.moving_key)
        self.child.send(b"active")
        self.ctrl.tick()
        self.assertIsNone(self.ctrl.moving_key)

    def test_rejected_first_step_keeps_user_control_and_clears_queued_input(self):
        self.enter()
        self.ctrl.handle("i")
        self.assertTrue(self.child.recv(64).startswith(b"i "))
        self.child.send("status blocked 첫 전진 거부 · B0 속도 0 유지".encode())
        # Operator stopped and retried before the rejection reached the UI.
        self.ctrl.handle("k")
        self.assertEqual(self.child.recv(64), b"k")
        self.ctrl.handle("i")
        self.assertTrue(self.child.recv(64).startswith(b"i "))
        self.assertIn("첫 전진 거부", self.ctrl.tick())
        self.assertEqual(self.child.recv(64), b"k")
        self.assertIsNone(self.ctrl.moving_key)
        self.assertIn("첫 전진 거부", self.ctrl.handle("f"))
        self.assertTrue(self.child.recv(64).startswith(b"owner "))
        self.assertIn("B0 속도 0", self.ctrl.handle("i"))
        self.ctrl.handle("k")
        self.assertEqual(self.child.recv(64), b"k")
        self.ctrl.handle("i")
        self.assertTrue(self.child.recv(64).startswith(b"i "))
        self.client.SwitchToInternalCtrlLast.assert_not_called()

    def test_first_step_rejection_does_not_require_an_extra_key_after_expiry(self):
        self.enter()
        self.ctrl.handle("i")
        self.assertTrue(self.child.recv(64).startswith(b"i "))
        self.child.send(b"status blocked declined")
        self.assertEqual(self.ctrl.tick(), "declined")
        self.assertEqual(self.child.recv(64), b"k")
        self.assertEqual(self.ctrl.handle("i"), "declined")
        self.ctrl.stairs.repeat_until = time.monotonic() - .1
        self.assertIn("B0 전진", self.ctrl.handle("i"))
        self.assertTrue(self.child.recv(64).startswith(b"i "))

    def test_forward_stop_and_new_forward_without_changing_mode(self):
        self.enter()
        self.assertIn("B0 전진", self.ctrl.handle("i"))
        self.assertEqual(self.ctrl.moving_key, "i")
        cmd, deadline, speed = self.child.recv(64).split()
        self.assertEqual((cmd, float(speed)), (b"i", .5))
        self.assertAlmostEqual(self.ctrl.active_input_deadline, float(deadline))
        self.ctrl.handle("k")
        self.assertIsNone(self.ctrl.active_input_deadline)
        self.assertEqual(self.child.recv(64), b"k")
        self.ctrl.handle("z")
        self.ctrl.handle("i")
        self.assertAlmostEqual(float(self.child.recv(64).split()[-1]), .45)
        for key in (" ", "j", "L", ","):
            self.ctrl.handle(key)
            self.assertEqual(self.child.recv(64), b"k")
        self.assertTrue(self.ctrl.in_s_mode)
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)])

    def test_return_waits_for_publisher_and_802_readback(self):
        self.enter()
        self.ctrl.handle("i")
        self.child.recv(64)
        for key in ("b", "8"):
            self.ctrl.handle(key)
            self.assertEqual(self.child.recv(64), b"k")
            self.ctrl.handle("\r")
            self.assertEqual(self.child.recv(64), b"return")
            self.client.SwitchToInternalCtrlLast.assert_not_called()
            if key == "b":
                self.child.send(b"unstable")
                self.assertIn("정지 미확인", self.ctrl.tick())
        self.child.send(b"released")
        self.assertIn("복귀 요청", self.ctrl.tick())
        self.client.SwitchToInternalCtrlLast.assert_called_once_with()
        self.ctrl.handle("i")
        self.ctrl.tick()
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)])
        self.client.state = 802
        self.ctrl._next_check = 0.
        self.assertIn("복귀 확인", self.ctrl.tick())
        self.assertFalse(self.ctrl.in_s_mode)
        self.assertEqual(self.child.recv(64), b"")
        self.assertIn("Move", self.ctrl.handle("i"))

    def test_failing_preflight_never_repurposes_i_for_internal_walk(self):
        self.ready()
        self.child.send(b"error unsafe target")
        self.assertIn("unsafe target", self.ctrl.tick())
        self.ctrl.handle("i")
        self.client.SwitchToUserCtrl.assert_not_called()
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)])
        self.assertIn("802", self.ctrl.handle("b"))
        self.assertIsNone(self.ctrl.handle("\r"))

    def test_802_timeout_and_read_only_builtin_acknowledgement(self):
        self.ready()
        self.ctrl.handle("\r")
        self.assertTrue(self.child.recv(128).startswith(b"switch "))
        self.ctrl.clock = lambda: self.ctrl._switch_timeout - .1
        self.assertIsNone(self.ctrl.tick())
        self.ctrl.clock = lambda: self.ctrl._switch_timeout + .1
        note = self.ctrl.tick()
        self.assertIn("4초 내 FSM 1000 미확인", note)
        self.assertIn("송신 시작 전", note)
        self.assertEqual(self.child.recv(64), b"revoke")
        self.assertEqual(self.child.recv(64), b"")
        self.ctrl.handle("i")
        self.assertTrue(self.ctrl.stair_hold)
        self.assertIn("새 이동 키", self.ctrl.handle("b"))
        self.assertFalse(self.ctrl.stair_hold)
        self.client.SwitchToInternalCtrlLast.assert_not_called()
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)])
        self.assertIsNone(self.ctrl.handle("i", received_at=self.ctrl.clock()-.1))
        self.assertIn("Move", self.ctrl.handle("i"))

    def test_lost_1000_before_first_worker_ack_is_not_entry_timeout(self):
        self.ready()
        self.ctrl.handle("\r")
        self.assertTrue(self.child.recv(128).startswith(b"switch "))
        self.client.state = 1000
        self.ctrl.tick()
        self.assertTrue(self.child.recv(64).startswith(b"owner "))
        self.client.state = 802
        note = self.ctrl.handle("f")
        self.assertIn("FSM 1000 확인 이후", note)
        self.assertIn("사용자 제어 이탈 · FSM=802", note)
        self.assertNotIn("송신 시작 전", note)
        self.assertTrue(self.child.recv(64).startswith(b"revoke 802 "))

    def test_worker_timing_fault_does_not_request_802_or_imply_balance_recovery(self):
        for active, fault in ((False, "송신 전 주기 지연 20 ms 이상"),
                              (True, "단일 주기 처리 지연 20 ms 이상")):
            with self.subTest(active=active):
                self.ready()
                self.ctrl.handle("\r")
                self.assertTrue(self.child.recv(128).startswith(b"switch "))
                self.client.state = 1000
                self.ctrl.tick()
                self.assertTrue(self.child.recv(64).startswith(b"owner "))
                if active:
                    self.child.send(b"active")
                    self.assertIn("송신 시작", self.ctrl.tick())
                self.child.send(("error " + fault).encode())
                note = self.ctrl.tick()
                self.assertIn(fault, note)
                self.assertIn("제어권·정지 미확인", note)
                self.assertEqual(self.child.recv(64), b"revoke")
                self.assertIn("FSM=1000", self.ctrl.handle("f"))
                self.client.state = 802  # A later read observes an external change.
                self.assertIn("FSM=802", self.ctrl.handle("f"))
                self.assertIn("802 확인", self.ctrl.handle("b"))
                self.client.SwitchToInternalCtrlLast.assert_not_called()
                self.assertFalse(any(call[0] == "fsm" for call in self.client.calls))

    def test_failed_handoff_only_unlocks_in_static_builtin_gait(self):
        self.ready()
        self.ctrl.handle("\r")
        self.assertTrue(self.child.recv(128).startswith(b"switch "))
        self.ctrl._switch_timeout = 0.
        self.ctrl.tick()
        for state, mode in [(1000, 0), (802, 1), (501, 1), (1, 0)]:
            self.client.state = state
            self.client.GetFsmMode.return_value = (0, mode)
            self.assertIn("확인 실패", self.ctrl.handle("b"))
            self.ctrl.handle("i")
            self.assertTrue(self.ctrl.stair_hold)
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)])
        self.client.SwitchToInternalCtrlLast.assert_not_called()

        self.client.state = 501
        self.assertIn("FSM 501 확인", self.ctrl.handle("b"))

    def test_expired_preview_never_transfers_ownership(self):
        self.ready()
        self.child.send(b"preview 1")
        self.assertIn("인계 요청 없음", self.ctrl.handle("\r"))
        self.client.SwitchToUserCtrl.assert_not_called()
        self.assertEqual(self.ctrl.stairs.phase, "ready")
        self.child.send(f"preview {time.monotonic_ns()+40_000_000}".encode())
        self.assertIn("요청 수락", self.ctrl.handle("\r"))
        self.client.SwitchToUserCtrl.assert_called_once_with()

    def test_slow_transitions_keep_short_poll_and_timestamp_first_lease(self):
        self.ready()
        self.ctrl.clock = lambda: 10.
        self.ctrl.handle("\r")
        self.assertEqual(self.child.recv(128), b"switch 10.0")
        for now in (10., 10.11, 10.121, 11., 13.98):
            self.ctrl.clock = lambda: now
            self.ctrl.tick()
            self.assertAlmostEqual(self.ctrl._next_check, now+.01)
        self.client.state = 1000
        self.ctrl.clock = lambda: 13.991
        self.ctrl.tick()
        self.assertEqual(self.child.recv(128).split(), [b"owner", b"14.991", b"10.0", b"10.0"])
        self.client.SwitchToUserCtrl.assert_called_once_with()

    def test_prompt_readback_during_switch_does_not_retry_userctrl(self):
        self.ready()
        self.ctrl.clock = lambda: 10.
        self.ctrl.handle("\r")
        self.ctrl.tick()
        self.assertTrue(self.child.recv(128).startswith(b"switch "))
        self.assertAlmostEqual(self.ctrl._next_check, 10.01)
        self.assertEqual(self.ctrl.stairs.phase, "entering")
        self.client.state = 1000
        self.ctrl.clock = lambda: 10.011
        self.ctrl.tick()
        self.assertTrue(self.child.recv(64).startswith(b"owner "))
        self.assertAlmostEqual(self.ctrl._next_check, 10.111)
        self.client.SwitchToUserCtrl.assert_called_once_with()

    def test_return_does_not_confuse_walk_with_walkrun(self):
        self.enter()
        self.ctrl.handle("b")
        self.child.recv(64)
        self.ctrl.handle("\r")
        self.child.recv(64)
        self.child.send(b"released")
        self.assertIn("FSM 802 확인 중", self.ctrl.tick())
        self.client.state = 501
        self.assertIn("복귀 미확인", self.ctrl.tick())
        self.assertTrue(self.ctrl.stair_hold)
        self.assertIn("FSM 501 확인", self.ctrl.handle("b"))
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)])

    def test_motion_or_failed_reads_cancel_entry(self):
        self.ready()
        self.client.GetFsmMode.return_value = (0, 1)
        self.assertIn("정적 상태 이탈", self.ctrl.handle("\r"))
        self.client.SwitchToUserCtrl.assert_not_called()

    def test_rpc_failure_disallows_move_and_exit_rpc(self):
        self.ready()
        self.client.SwitchToUserCtrl.return_value = 7
        self.assertIn("code=7", self.ctrl.handle("\r"))
        self.ctrl.handle("i")
        self.assertIn("미확인", self.ctrl.close(force_stop=True))
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)])
        self.client.SwitchToInternalCtrlLast.assert_not_called()

    def test_external_fsm_change_revokes_ownership(self):
        self.enter()
        self.client.state = 1
        self.ctrl._next_check = 0.
        self.assertIn("FSM=1", self.ctrl.tick())
        self.assertTrue(self.child.recv(64).startswith(b"revoke 1 "))
        self.ctrl.handle("k")
        self.ctrl.handle("i")
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)])

    def test_expired_inputs_request_hold_and_keep_session(self):
        stale = time.monotonic()
        self.enter()
        self.assertIn("만료", self.ctrl.handle("i", received_at=stale))
        self.assertIsNone(self.ctrl.moving_key)
        self.ctrl._last_stop_at = None
        self.assertIn("만료", self.ctrl.handle("i", received_at=time.monotonic()-1.1))
        self.assertEqual(self.child.recv(64), b"k")
        self.ctrl.stairs.deadline = time.monotonic()-.1
        self.assertIn("만료", self.ctrl.tick())
        self.assertEqual(self.child.recv(64), b"k")
        self.assertTrue(self.ctrl.in_s_mode)

    def test_worker_timeout_and_terminal_shutdown(self):
        self.enter()
        self.ctrl.stairs.timeout = 0.
        self.assertIn("응답 중단", self.ctrl.tick())
        self.ctrl.close(force_stop=True)
        self.proc.wait.assert_called_once()
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)])
        self.client.SwitchToInternalCtrlLast.assert_not_called()
