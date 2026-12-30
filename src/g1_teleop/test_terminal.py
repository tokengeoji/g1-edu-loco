# Author: Codex (IIC)
"""Exercise the actual terminal loop on a Linux pseudo-terminal without a robot."""

import contextlib
import io
import os
import pty
import select
import signal
import subprocess
import sys
import tempfile
import termios
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from . import __main__ as cli


class KeyboardInputTests(unittest.TestCase):
    def test_single_commands_and_complete_arrows(self):
        keys = cli.TerminalKeys()
        for key in "uiojk lm,.UIOJKLM<>qzwxecf?+-=!@#$0123456789v \r\n":
            self.assertEqual(keys.read(key.encode()), key)
        for unused_key in b"rg":
            self.assertEqual(keys.read(bytes([unused_key])), "\x1b")
        for seq, key in [(b"\x1b[A", "i"), (b"\x1bOB", ","),
                         (b"\x1b[D", "j"), (b"\x1bOC", "l")]:
            self.assertEqual(keys.read(seq), key)
            self.assertEqual(keys.read(seq[:1]), "\x1b")
            self.assertEqual(keys.read(seq[1:]), key)

    def test_ambiguous_bursts_and_reports_do_not_move_or_change_modes(self):
        keys = cli.TerminalKeys()
        for seq in [b"ii", b"2\r", b"v\r", b"m\r", b"\x1b[Ai", b"i\x1b[A", b"\x1b[1;5D",
                    b"\x1bw", b"\x1b[I", b"\x1b[O", b"\x1b[", b"3", b"~",
                    b"\x1b]report", b"w", b"\x07", b"\x1b[M", b"w", b"r", b"d"]:
            self.assertEqual(keys.read(seq), "\x1b", seq)
        self.assertEqual(keys.read(b"f"), "f")

    def test_bracketed_paste_across_individual_bytes(self):
        keys = cli.TerminalKeys()
        for byte in b"\x1b[200~wr2\r\x1b[Ax\x04\x1b[201~":
            self.assertEqual(keys.read(bytes([byte])), "\x1b")
        self.assertEqual(keys.read(b"w"), "w")
        for seq in [b"\x03", b"\x04", b""]:
            self.assertEqual(keys.read(seq), keys.exit_key)

    def test_stale_direction_cannot_swallow_stop_or_exit(self):
        keys = cli.TerminalKeys()
        self.assertEqual(keys.read(b"i "), " ")
        self.assertEqual(keys.read(b"ik"), " ")
        self.assertEqual(keys.read(b"i\x04"), keys.exit_key)
        self.assertEqual(keys.read(b"ii", repeat_key="i"), "i")
        self.assertEqual(keys.read(b"ij", repeat_key="i"), "\x1b")
        self.assertEqual(keys.read(b",,", repeat_key="i"), "\x1b")
        self.assertEqual(keys.read(b"\x1b[A" * 3, repeat_key="i"), "i")
        self.assertEqual(keys.read(b"\x1b[A" * 3, repeat_key=","), "\x1b")

    def test_only_a_single_fresh_lowercase_s_can_request_b0(self):
        keys = cli.TerminalKeys()
        keys.commands += b"sb"
        self.assertEqual(keys.read(b"s"), "s")
        self.assertEqual(keys.read(b"S"), "\x1b")
        for data in (b"is", b"si", b"ss", b"iSi", b"s\r", b"s\x1b[A", b"\x1b[As"):
            self.assertEqual(keys.read(data, "i"), " ", data)
        self.assertEqual(keys.read(b"i\x04s", "i"), keys.exit_key)
        self.assertEqual(keys.read(b"\x1b[200~s\r\x1b[201~"), "\x1b")
        with patch.object(cli.select, "select", side_effect=[([91], [], [])] * 3 + [([], [], [])]), \
                patch.object(cli.os, "read", side_effect=[b"i", b"s", b"ii"]):
            self.assertEqual(cli.poll_queued(91, keys, "i"), " ")

    def test_gpu_handoff_discards_motion_during_startup_and_transfer(self):
        controller = Mock(modes=cli.MODES, mujoco=False, stair_factory=Mock(), timed_velocity=False, rise_cm=None,
                          exit_requested=False, moving_key=None, active_input_deadline=None, in_s_mode=False)
        controller.speed_summary.return_value = ""
        controller.close.return_value = ""
        fresh = iter([b"S", b"i", b"s", b"\r", b"\r", b"\x1b[A", b"f", b"k", b"n", b"f", b"b", b"\x04"])
        queued = []
        transferring = False
        handled = []

        def handle(key, *, received_at, cancel_requested):
            nonlocal transferring
            handled.append(key)
            if key == "s":
                controller.in_s_mode = True
                controller.stairs.phase = "preparing"
                controller.moving_key = None
                queued.extend([b"i", b"ii"])
            elif key == "\r":
                if handled.count("\r") == 1:
                    queued.append(b"\r")  # A repeated Enter cannot confirm a second phase.
                    self.assertTrue(cancel_requested())
                else:
                    transferring = True
            elif key == "i":
                controller.moving_key = "i"
            elif key == "k":
                controller.moving_key = None

        def tick(_input_waiting):
            nonlocal transferring
            if transferring:
                transferring = False
                controller.stairs.phase = "active"
                queued.extend([b"i", b"\x1b[A", b"\r"])
                return "인계 확인"

        def select_ready(readers, _writers, _errors, timeout):
            return (readers if timeout or queued else [], [], [])

        controller.handle.side_effect = handle
        controller.tick.side_effect = tick
        with patch.object(cli.sys, "stdin"), contextlib.redirect_stdout(io.StringIO()) as output, \
                patch.object(cli, "keyboard_terminal", return_value=contextlib.nullcontext()), \
                patch.object(cli.select, "select", side_effect=select_ready), \
                patch.object(cli.os, "read", side_effect=lambda *_: queued.pop(0) if queued else next(fresh)), \
                patch("g1stairs.camera.keepalive.status", side_effect=OSError("offline")) as status:
            cli.interact(controller, live=True)
        self.assertEqual(handled, ["\x1b", "i", "s", "\x1b", "\r", "\x1b", "\r", "\x1b",
                                   "i", "f", "k", "n", "f", "b"])
        status.assert_called_once_with()  # No camera status socket access during motor control.
        self.assertIn("카메라 상태 표시 실패", output.getvalue())
        self.assertIn("거치대 지지 시험용", output.getvalue())
        self.assertIn("WalkRun FSM 802에서 s", output.getvalue())
        self.assertIn("i/↑", output.getvalue())
        self.assertNotIn("Shift+S", output.getvalue())

    def test_queued_repeats_coalesce_and_never_override_stops(self):
        def drain(events):
            read_ready = [([91], [], [])] * len(events) + [([], [], [])]
            with patch.object(cli.select, "select", side_effect=read_ready), \
                    patch.object(cli.os, "read", side_effect=events):
                return cli.poll_queued(91, cli.TerminalKeys(), "i")

        self.assertEqual(drain([b"i", b"ii", b"i"]), "i")
        self.assertEqual(drain([b"i", b",", b"i"]), "\x1b")
        self.assertEqual(drain([b"i", b"k", b"ii"]), " ")
        self.assertEqual(drain([b"i", b" ", b"\x04"]), cli.TerminalKeys.exit_key)

    def test_split_arrows_coalesce_repeats_and_honor_stops(self):
        for chunks, expected in [
            ([b"\x1b[A\x1b[", b"A"], "i"),
            ([b"\x1bO", b"C"], "l"),
            ([b"\x1b[", b"k"], "k"),
            ([b"\x1b", b"\x04"], cli.TerminalKeys.exit_key),
            ([b"\x1b[Ai "], " "),
            ([b"\x1b[Aik\x04"], cli.TerminalKeys.exit_key),
        ]:
            with self.subTest(chunks=chunks), patch.object(cli.os, "read", side_effect=chunks), \
                    patch.object(cli.select, "select", return_value=([91], [], [])):
                self.assertEqual(cli.TerminalKeys().read_from(91, "i"), expected)

    def test_arrow_assembly_cannot_extend_the_motion_deadline(self):
        keys = cli.TerminalKeys()
        with patch.object(cli.os, "read", return_value=b"\x1b["), \
                patch.object(cli.time, "monotonic", return_value=100.0), \
                patch.object(cli.select, "select", return_value=([], [], [])) as wait:
            self.assertEqual(keys.read_from(91, "i", motion_deadline=100.005), "\x1b")
            self.assertAlmostEqual(wait.call_args.args[-1], .005)
        self.assertEqual(keys.read(b"B"), "\x1b")

    def test_late_ss3_tail_after_escape_cannot_become_sideways_motion(self):
        keys = cli.TerminalKeys()
        with patch.object(cli.os, "read", return_value=b"\x1b"), \
                patch.object(cli.select, "select", return_value=([], [], [])):
            self.assertEqual(keys.read_from(91, "i"), "\x1b")
        with patch.object(cli.time, "monotonic", return_value=keys.arrow_started + 1):
            self.assertEqual(keys.read(b"O"), "\x1b")
            self.assertEqual(keys.read(b"B"), "\x1b")


class DiscoveryTests(unittest.TestCase):
    def test_stairs_flag_is_simulator_only_even_in_gpu_image(self):
        with patch.dict(os.environ, G1_TELEOP_TARGET="real", G1_B0_BACKEND="cuda"), \
                contextlib.redirect_stderr(io.StringIO()) as errors, \
                patch.object(cli, "connect") as connect, patch.object(cli, "live_session_lock") as lock:
            with self.assertRaises(SystemExit):
                cli.main(["--stairs", "up"])
        self.assertIn("--stairs는 로컬 MuJoCo 전용", errors.getvalue())
        connect.assert_not_called()
        lock.assert_not_called()

    @patch.object(cli.time, "sleep")
    def test_auto_uses_only_fsm_reads_and_binds_one_service(self, _sleep):
        sport = Mock()
        sport.GetFsmId.side_effect = [(3104, None), (0, 500)]
        factory = Mock(return_value=sport)
        self.assertEqual(cli.discover("auto", factory), (sport, "sport", 500))
        factory.assert_called_once_with()
        self.assertEqual(sport.mock_calls, [call.GetFsmId()] * 2)

    def test_legacy_loco_endpoint_is_rejected_before_any_sdk_calls(self):
        factory = Mock()
        with self.assertRaisesRegex(RuntimeError, "loco.*Unitree G1 LocoClient"):
            cli.discover("loco", factory)
        factory.assert_not_called()

    @patch.object(cli.time, "sleep")
    def test_discovery_rejects_unknown_negative_fsm(self, _sleep):
        bad = Mock()
        bad.GetFsmId.return_value = (0, -1)
        with self.assertRaisesRegex(RuntimeError, "sport GetFsmId code=0, FSM=-1"):
            cli.discover("sport", lambda: bad)
        self.assertEqual(bad.mock_calls, [call.GetFsmId()] * 2)

    def test_status_reports_discovered_fsm_without_control_or_tty(self):
        output = io.StringIO()
        client = Mock()
        with patch.object(cli, "connect", return_value=(client, "sport", 4)) as connect, \
                patch(__package__ + ".status.status_details", return_value="SDK 상태") as details, \
                patch(__package__ + ".services.motion_service_details", return_value="서비스 상태") as services:
            with patch.dict(os.environ, ROS_DOMAIN_ID="8"), contextlib.redirect_stdout(output):
                self.assertEqual(cli.main(["--status"]), 0)
        connect.assert_called_once_with(0, "eth0", "auto")
        self.assertEqual(client.mock_calls, [])
        details.assert_called_once_with(client)
        services.assert_called_once_with(client)
        self.assertIn("서비스 상태", output.getvalue())
        self.assertIn("SDK 상태", output.getvalue())
        self.assertIn("현재 FSM=4 (잠금 기립) · NIC=eth0 · DDS domain=0 · service=sport", output.getvalue())

    def test_feedback_is_read_only_and_needs_no_tty_or_loco_rpc(self):
        with patch(__package__ + ".feedback.watch_odometry") as observe, patch.object(cli, "connect") as connect:
            self.assertEqual(cli.main(["--feedback", "--interface", "lo", "--domain", "7"]), 0)
        observe.assert_called_once_with("lo", 7)
        connect.assert_not_called()

    def test_failed_discovery_shows_network_and_rpc_code(self):
        errors = io.StringIO()
        with patch.object(cli, "connect", side_effect=RuntimeError("sport GetFsmId code=3104")):
            with contextlib.redirect_stderr(errors):
                self.assertEqual(cli.main(["--status", "--interface", "eth0", "--domain", "7"]), 1)
        self.assertIn("NIC=eth0 · DDS domain=7 · service=auto · sport GetFsmId code=3104",
                      errors.getvalue())


class LiveLockTests(unittest.TestCase):
    def test_second_live_session_is_rejected_before_dds_and_crash_releases_lock(self):
        holder = """
import fcntl, sys
with open(sys.argv[1], "a") as stream:
    fcntl.flock(stream, fcntl.LOCK_EX)
    print("locked", flush=True)
    sys.stdin.read()
"""
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "teleop.lock")
            with subprocess.Popen([sys.executable, "-c", holder, path],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
                try:
                    self.assertTrue(select.select([proc.stdout], [], [], 5)[0])
                    self.assertEqual(proc.stdout.readline(), b"locked\n")
                    with patch.object(cli, "LIVE_LOCK", path), patch.object(cli, "connect") as connect:
                        with patch.object(sys.stdin, "isatty", return_value=True), \
                                patch.object(sys.stdout, "isatty", return_value=True), \
                                contextlib.redirect_stderr(io.StringIO()) as errors:
                            self.assertEqual(cli.main([]), 1)
                        self.assertIn("다른 실기체 텔레옵", errors.getvalue())
                        connect.assert_not_called()
                        connect.return_value = (Mock(), "sport", 500)
                        with contextlib.redirect_stdout(io.StringIO()), \
                                patch(__package__ + ".status.status_details", return_value="SDK 상태"), \
                                patch(__package__ + ".services.motion_service_details", return_value="서비스 상태"):
                            self.assertEqual(cli.main(["--status", "--interface", "lo"]), 0)
                finally:
                    proc.kill()
            with patch.object(cli, "LIVE_LOCK", path), cli.live_session_lock():
                self.assertTrue(Path(path).is_file())


class TerminalLoopTests(unittest.TestCase):
    def start(self, script=None):
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        self.master, self.slave = master, slave
        self.original = termios.tcgetattr(slave)
        args = ["-c", script] if script else ["-m", __package__, "--dry-run"]
        self.proc = subprocess.Popen(
            [sys.executable, *args], cwd=Path(__file__).resolve().parents[len(__package__.split("."))],
            stdin=slave, stdout=slave, stderr=slave,
        )
        self.addCleanup(self.reap, self.proc)
        self.output = b""
        startup = self.await_output("준비 ·", timeout=12)
        self.assertFalse(termios.tcgetattr(slave)[3] & termios.ICANON)
        return startup

    @staticmethod
    def reap(proc):
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=3)

    def await_output(self, text, timeout=3):
        target = text.encode()
        deadline = time.monotonic() + timeout
        while target not in self.output:
            if not select.select([self.master], [], [], max(0, deadline - time.monotonic()))[0]:
                self.fail(f"Missing {text!r} in {self.output.decode(errors='replace')!r}")
            self.output += os.read(self.master, 8192)
        before, _, self.output = self.output.partition(target)
        return before + target

    def assert_restored(self, status=0):
        self.assertEqual(self.proc.wait(timeout=3), status)
        self.assertEqual(termios.tcgetattr(self.slave), self.original)

    def test_mujoco_offline_menu_reproduces_500_readback_and_802_acknowledgment(self):
        with patch.dict(os.environ, G1_TELEOP_TARGET="mujoco"):
            startup = self.start().decode()
        self.assertIn("[모의] 모드 선택", startup)
        self.assertIn("초기 FSM=4", startup)
        self.assertIn("802 기립 유지", startup)
        self.assertIn("501 보행", startup)
        self.assertNotIn("Explore", startup)
        os.write(self.master, b"8")
        self.await_output("Enter로 요청")
        os.write(self.master, b"\r")
        self.await_output("FSM 501 요청 수락")
        os.write(self.master, b"f")
        self.await_output("[모의] 현재 FSM=501")
        os.write(self.master, b"v")
        self.await_output("Enter로 요청")
        os.write(self.master, b"\r")
        self.await_output("현재 FSM=501")
        self.await_output("요청한 FSM 500 진입 미확인")
        os.write(self.master, b"2")
        self.await_output("Enter로 요청")
        os.write(self.master, b"\r")
        self.await_output("현재 FSM=802")
        os.write(self.master, b",")
        self.await_output("Move(7105) 수락 · FSM=802 · vx=-0.300")
        os.write(self.master, b"\x04")
        self.assert_restored()

    def test_startup_shows_every_mode_and_stop_before_any_key(self):
        startup = " ".join(self.start().decode().split())
        for binding in ("0 댐핑 (FSM 1)", "1 잠금 기립 (FSM 4)", "2 Run 보행 (FSM 802)",
                        "3 위치 제어 쪼그림 (FSM 2)", "4 균형 기립 (균형 설정 0)",
                        "5 연속 제자리걸음 (균형 설정 1)", "6 균형 쪼그림 ↔ 기립 전환 (FSM 706)",
                        "7/9 의자에 앉기 (FSM 3)", "8 허리 3자유도 보행 (FSM 501)", "v 일반 보행 (FSM 500)"):
            self.assertIn(binding, startup)
        self.assertIn("허리 고정구 제거 및 Explore 앱 허리 모터 잠금 해제 확인", startup)
        self.assertIn("← / → = 소문자 j / l · 제자리 회전 요청 (vx=vy=0)", startup)
        self.assertIn("대문자 J / L (Shift+j / Shift+l) · 왼쪽 / 오른쪽 옆걸음 요청 (vx=yaw=0)", startup)
        self.assertIn("직진·후진 ±0.300 m/s (상한 0.300 m/s)", startup)
        self.assertIn("Ctrl+C 정지 요청 후 종료", startup)
        os.write(self.master, b"\x04")
        self.assert_restored()

    def test_select_501_with_default_cli_or_legacy_waist_flag(self):
        for args in (["--dry-run"], ["--dry-run", "--waist-3dof"]):
            with self.subTest(args=args):
                self.start(f"from {__package__}.__main__ import main; raise SystemExit(main({args!r}))")
                os.write(self.master, b"8")
                self.await_output("Enter로 요청")
                os.write(self.master, b"\r")
                self.await_output("[모의] SetFsmId(501)")
                self.await_output("현재 FSM=501")
                os.write(self.master, b"i")
                self.await_output("[모의] Move(0.3, 0.0, 0.0)")
                os.write(self.master, b"\x04")
                self.assert_restored()

    def test_one_arrow_sends_one_move_then_idle_stop_and_eof_restores_terminal(self):
        self.start()
        os.write(self.master, b"\x1b[A")
        transcript = self.await_output("[모의] StopMove()").decode()
        self.assertEqual(transcript.count("[모의] Move(0.3, 0.0, 0.0)"), 1)
        self.assertNotIn("[모의] SetVelocity(", transcript)
        self.await_output("이동 입력 1회 · 속도 RPC 수락 1회")
        os.write(self.master, b"\x04")
        self.assert_restored()

    def test_reduced_speed_visible_in_help_and_used_for_down_arrow(self):
        self.start()
        os.write(self.master, b"x")
        self.await_output("직진·후진 ±0.270 m/s")
        os.write(self.master, b"?")
        self.await_output("이동 키와 요청 방향")
        self.await_output("직진·후진 ±0.270 m/s")
        os.write(self.master, b"\x1b[B")
        self.await_output("[모의] Move(-0.27, 0.0, 0.0)")
        os.write(self.master, b"\x04")
        self.assert_restored()

    def test_fresh_direction_repeat_in_default_mode_sends_a_second_move(self):
        self.start()
        os.write(self.master, b"i")
        self.await_output("[모의] Move(0.3, 0.0, 0.0)")
        # Space two input events beyond the controller's 10 Hz rate limit.
        time.sleep(0.20)
        os.write(self.master, b"i")
        self.await_output("[모의] Move(0.3, 0.0, 0.0)")
        os.write(self.master, b"k")
        self.await_output("[모의] StopMove()")
        self.await_output("이동 입력 2회 · 속도 RPC 수락 2회")
        os.write(self.master, b"\x04")
        self.assert_restored()

    def test_split_repeat_does_not_stop_and_standalone_escape_still_stops(self):
        self.start()
        os.write(self.master, b"\x1b[A")
        self.await_output("[모의] Move(0.3, 0.0, 0.0)")
        time.sleep(.18)  # Outside the rate limit, inside the input lease.
        os.write(self.master, b"\x1b")
        time.sleep(.02)
        os.write(self.master, b"[")
        time.sleep(.02)
        os.write(self.master, b"A")
        repeated = self.await_output("[모의] Move(0.3, 0.0, 0.0)")
        self.assertNotIn(b"StopMove()", repeated)
        os.write(self.master, b"\x1b")
        self.await_output("[모의] StopMove()", timeout=.6)
        os.write(self.master, b"\x04")
        self.assert_restored()

    def test_queued_split_reverse_during_rpc_cannot_restart_motion(self):
        self.start_live_spy(delay="initial")
        os.write(self.master, b"i")
        self.await_output("waiting for key during FSM read")
        os.write(self.master, b"\x1bO")
        time.sleep(.025)
        os.write(self.master, b"B")
        time.sleep(.05)
        os.write(self.master, b"\x04")
        self.assert_restored()
        self.assertEqual(self.velocities.read_text().splitlines(), ["zero"])

    def test_mode_request_and_speed_cap_are_separate_from_motion(self):
        self.start(f"""
from {__package__} import __main__ as cli
class LockedStand(cli.DryClient):
    def __init__(self):
        super().__init__(4)
cli.DryClient = LockedStand
raise SystemExit(cli.main(["--dry-run"]))
""")
        os.write(self.master, b"2")
        self.await_output("Esc")
        os.write(self.master, b"\r")
        self.await_output("FSM=802")
        os.write(self.master, b"@")
        # The mock prints during the RPC. Only the acceptance message follows
        # the stale-input drain and marks the next keystroke as fresh.
        transcript = self.await_output("SetSpeedMode(1) 수락")
        self.assertIn(b"SetSpeedMode(1)", transcript)
        self.assertNotIn(b"Move(", transcript)
        self.assertNotIn(b"SetVelocity(", transcript)
        os.write(self.master, b"i")
        self.await_output("[모의] Move(0.3, 0.0, 0.0)")
        os.write(self.master, b"\x04")
        self.assert_restored()

    def test_offline_s_only_stops_and_does_not_change_regular_gait(self):
        startup = self.start().decode()
        self.assertNotIn("B0", startup)
        self.assertNotIn("Shift+S", startup)
        os.write(self.master, b"i")
        self.await_output("Move(7105) 수락")
        os.write(self.master, b"s")
        self.assertIn(b"StopMove()", self.await_output("속도 0 요청 수락"))
        os.write(self.master, b"\x1b[A")
        self.assertIn(b"Move(0.3, 0.0, 0.0)", self.await_output("Move(7105) 수락"))
        os.write(self.master, b" ")
        self.await_output("속도 0 요청 수락.")
        os.write(self.master, b"\x1b[D")
        self.assertIn(b"Move(0.0, 0.0, 0.3)", self.await_output("Move(7105) 수락"))
        os.write(self.master, b"\x04")
        self.assert_restored()

    def test_reverse_arc_is_motion_and_does_not_request_regular_mode(self):
        self.start()
        os.write(self.master, b"m")
        seen = self.await_output("[모의] Move(-0.15, 0.0, -0.3)")
        self.assertNotIn(b"SetFsmId(", seen)
        os.write(self.master, b"k")
        self.await_output("[모의] StopMove()")
        os.write(self.master, b"\x04")
        self.assert_restored()

    def test_signal_stops_owned_motion_and_restores_terminal(self):
        for sig in [signal.SIGHUP, signal.SIGINT, signal.SIGTERM]:
            with self.subTest(signal=sig):
                self.start()
                os.write(self.master, b"i")
                self.await_output("[모의] Move(0.3, 0.0, 0.0)")
                self.proc.send_signal(sig)
                self.await_output("[모의] StopMove()")
                self.assert_restored()

    def start_live_spy(self, *, delay="", zero_code=0, timed_velocity=False):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.velocities = Path(directory.name) / "velocities"
        self.velocities.touch()
        args = []
        if timed_velocity:
            args.append("--timed-velocity")
        return self.start(f"""
import fcntl
import os
import select
import sys
import termios
import time
from {__package__} import __main__ as cli

# Make this slave the child's controlling terminal so writing Ctrl+C to the
# master exercises VINTR/SIGINT just as it does in an interactive docker exec.
os.setsid()
fcntl.ioctl(0, termios.TIOCSCTTY, 0)
assert os.tcgetpgrp(0) == os.getpgrp()

class SpyClient:
    fsm_reads = 0

    def rpc_wait(self):
        # The SDK future can catch exceptions raised in its blocking wait.
        try:
            time.sleep(0.4)
        except BaseException:
            pass

    def GetFsmId(self):
        self.fsm_reads += 1
        if {delay!r} == "read":
            print("reading FSM", flush=True)
            self.rpc_wait()
        if ({delay!r}, self.fsm_reads) in (("initial", 1), ("refresh", 2)):
            print("waiting for key during FSM read", flush=True)
            # Leave the byte queued so the terminal sees it before the send.
            if not select.select([sys.stdin], [], [], 2)[0]:
                raise RuntimeError("key did not arrive during FSM read")
        return 0, 802

    def Move(self, vx, vy, yaw):
        return self.record("move")

    def StopMove(self):
        return self.record("zero")

    def SetVelocity(self, vx, vy, yaw, duration):
        assert {timed_velocity!r}, "unexpected timed velocity call"
        return self.record("move" if any((vx, vy, yaw)) else "zero")

    def record(self, command):
        with open({str(self.velocities)!r}, "a") as out:
            print(command, file=out)
        print("wire " + command + " after FSM read", self.fsm_reads, flush=True)
        if command == {delay!r}:
            self.rpc_wait()
        return {zero_code} if command == "zero" else 0

cli.LIVE_LOCK = {str(Path(directory.name) / "lock")!r}
def connect(domain, nic, service):
    assert (domain, nic, service) == (0, "eth0", "auto")
    return SpyClient(), "sport", 802
cli.connect = connect
sys.exit(cli.main({args!r}))
""")

    def test_plain_teleop_waits_for_operator_input_before_sending_commands(self):
        startup = self.start_live_spy()
        self.assertIn("[실기체]".encode(), startup)
        self.assertIn("DDS domain=0".encode(), startup)
        self.assertEqual(self.velocities.read_text(), "")
        os.write(self.master, b"\x04")
        self.assert_restored()
        self.assertEqual(self.velocities.read_text().splitlines(), ["zero"])

    def test_typed_ctrl_c_during_move_waits_for_zero_even_after_second_interrupt(self):
        self.start_live_spy(delay="zero")
        os.write(self.master, b"i")
        self.await_output("wire move")
        os.write(self.master, b"\x03")
        self.await_output("wire zero")
        os.write(self.master, b"\x03")
        self.await_output("종료 정지 · 속도 0 요청 수락")
        self.assert_restored()
        self.assertEqual(self.velocities.read_text().splitlines(), ["move", "zero"])

    def test_typed_ctrl_c_during_inflight_rpc_finishes_with_zero(self):
        for operation, marker, expected in [
            ("read", "reading FSM", ["zero"]),
            ("move", "wire move", ["move", "zero"]),
        ]:
            with self.subTest(operation=operation):
                self.start_live_spy(delay=operation)
                os.write(self.master, b"i")
                self.await_output(marker)
                os.write(self.master, b"\x03")
                self.await_output("종료 정지 · 속도 0 요청 수락")
                self.assert_restored()
                self.assertEqual(self.velocities.read_text().splitlines(), expected)

    def test_timed_refreshes_end_with_idle_stop_and_ctrl_c_requests_final_zero(self):
        self.start_live_spy(timed_velocity=True)
        os.write(self.master, b"i")
        self.await_output("키 반복 입력 만료")
        os.write(self.master, b"\x03")
        self.await_output("종료 정지 · 속도 0 요청 수락")
        self.assert_restored()
        commands = self.velocities.read_text().splitlines()
        self.assertGreater(len(commands), 3)
        self.assertEqual(commands[:-2], ["move"] * (len(commands) - 2))
        self.assertEqual(commands[-2:], ["zero", "zero"])

    def test_stop_during_initial_or_refresh_fsm_read_preempts_velocity_send(self):
        for delay, expected in [("initial", ["zero", "zero"]), ("refresh", ["move", "zero", "zero"])]:
            with self.subTest(delay=delay):
                self.start_live_spy(delay=delay, timed_velocity=(delay == "refresh"))
                os.write(self.master, b"i")
                self.await_output("waiting for key during FSM read")
                os.write(self.master, b"k")
                message = self.await_output("속도 0 요청 수락.")
                self.assertNotIn("만료".encode(), message)
                os.write(self.master, b"\x04")
                self.assert_restored()
                self.assertEqual(self.velocities.read_text().splitlines(), expected)

    def test_same_direction_repeat_during_initial_fsm_read_keeps_original_send(self):
        self.start_live_spy(delay="initial")
        os.write(self.master, b"i")
        self.await_output("waiting for key during FSM read")
        os.write(self.master, b"ii")
        self.await_output("wire move after FSM read 1")
        os.write(self.master, b"\x04")
        self.assert_restored()
        commands = self.velocities.read_text().splitlines()
        self.assertEqual(commands[0], "move")
        self.assertEqual(commands[-1], "zero")

    def test_failed_final_stop_reports_rpc_code_and_exits_unsuccessfully(self):
        self.start_live_spy(zero_code=4201)
        os.write(self.master, b"i")
        self.await_output("wire move")
        os.write(self.master, b"\x03")
        self.await_output("종료 정지 미확인")
        self.await_output("4201")
        self.assert_restored(status=1)
        self.assertEqual(self.velocities.read_text().splitlines(), ["move", "zero", "zero"])

    def test_direction_typed_during_slow_rpc_is_not_replayed(self):
        self.start(f"""
import sys
import time
from {__package__} import __main__ as cli
original = cli.DryClient.Move
def slow(self, vx, vy, yaw):
    if vx > 0:
        print('in RPC', flush=True)
        time.sleep(0.15)
    return original(self, vx, vy, yaw)
cli.DryClient.Move = slow
sys.exit(cli.main(["--dry-run"]))
""")
        os.write(self.master, b"i")
        self.await_output("in RPC")
        os.write(self.master, b",")
        self.await_output("[모의] Move(0.3, 0.0, 0.0)")
        os.write(self.master, b"\x04")
        self.assert_restored()
        while select.select([self.master], [], [], 0)[0]:
            self.output += os.read(self.master, 8192)
        self.assertNotIn(b"Move(-0.3", self.output)
