# Author: Codex (IIC)
"""No hardware imports, no motion RPCs. Check the physical teleop key path with a fake client."""
from contextlib import contextmanager, nullcontext, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from . import stair_sensors as sensor
from . import __main__ as cli
from .__main__ import TerminalKeys
from .control import Controller, CONFIRM_SECONDS
from .test_control import NativeClient


class ManualHold(unittest.TestCase):
    def setUp(self):
        self.client = NativeClient()
        self.client.GetFsmMode = Mock(return_value=(0, 0))
        self.client.state = 501
        self.probe = Mock()
        self.probe.return_value.poll.return_value = None
        self.now = 100.
        self.c = Controller(self.client, clock=lambda: self.now, stair_probe=self.probe, b0_backend="cpu")

    def test_lock_zeroes_and_interrupts_all_modes(self):
        self.c.handle("i")
        self.c.handle("s")
        self.assertEqual(self.client.wrapper_calls[-1], ("StopMove",))
        self.assertIsNone(self.c.moving_key)
        self.client.calls.clear()
        for key in "i8\r2v4@+j":
            self.c.handle(key)
        self.c.tick()
        self.assertTrue(self.c.stair_hold)
        self.probe.assert_not_called()
        self.assertEqual(self.client.calls, [])

    def test_probe_only_on_confirm_and_no_unlock_when_active(self):
        self.c.handle("s")
        self.probe.assert_not_called()
        self.c.handle("\r")
        self.probe.assert_called_once_with(501, 0)
        self.c.handle("b")
        self.c.handle("\r")
        self.assertTrue(self.c.stair_hold)
        self.probe.return_value.poll.return_value = 1
        self.assertIn("실패", self.c.tick())
        self.assertTrue(self.c.stair_hold)
        self.c.handle("b")
        self.c.handle("\r")
        self.assertFalse(self.c.stair_hold)
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)])

    def test_delayed_501_requires_fresh_stop_and_confirmation(self):
        self.client.state = 4
        self.c.handle("8")
        self.assertIn("501 진입 미확인", self.c.handle("\r"))
        self.assertIn("속도 명령 전송 없음", self.c.handle("s"))
        self.client.state = 501
        self.c.handle("\r")
        self.probe.assert_not_called()
        self.assertIn("B0 계단 정책 진단", self.c.handle("s"))
        self.c.handle("\r")
        self.probe.assert_called_once_with(501, 0)
        self.probe.return_value.poll.return_value = 2
        self.assertIn("B0 진단 실패", self.c.tick())
        self.c.handle("i")
        self.assertTrue(self.c.stair_hold)
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)])

    def test_terminal_passes_shadow_only_for_confirmed_501(self):
        def keyboard(controller, *, live):
            self.assertTrue(live)
            controller.handle("s")
            start.assert_not_called()
            controller.handle("\r")

        for gait, backend in ((501, "cuda"), (802, "cuda"), (501, "cpu"), (501, None)):
            self.client.state = gait
            with patch.object(cli, "connect", return_value=(self.client, "sport", gait)), \
                    patch.object(cli, "live_session_lock", return_value=nullcontext()), \
                    patch.object(cli, "interact", keyboard), patch.object(cli.subprocess, "Popen") as start, \
                    patch.object(sys, "stdin"), patch.object(sys, "stdout"):
                args = ["--interface", "test-nic", "--domain", "7"]
                if backend:
                    args.extend(["--b0-backend", backend])
                with patch.dict(cli.os.environ, {}, clear=True), patch.object(Path, "is_dir", return_value=False):
                    self.assertEqual(cli.main(args), 0)
                expected = [sys.executable, "-m", "g1_teleop.stair_sensors", "test-nic", "7"]
                if gait == 501 and backend:
                    expected.extend(["--b0-shadow", backend, "--entry-fsm", "501", "0"])
                start.assert_called_once_with(expected, stdin=cli.subprocess.DEVNULL)

    def test_entry_requires_static_mode_and_fresh_501(self):
        for reply in ((1, 0), (0, 1), (0, False), (False, 0), RuntimeError("timeout")):
            self.client.GetFsmMode.return_value = reply
            self.c.handle("s")
            self.assertIn("잠금 유지", self.c.handle("\r"))
            self.probe.assert_not_called()
        def changed():
            self.client.state = 1
            return 0, 0
        self.client.GetFsmMode.side_effect = changed
        self.c.handle("s")
        self.c.handle("\r")
        self.probe.assert_not_called()
        self.assertTrue(self.c.stair_hold)

    def test_entry_mode_read_cannot_extend_confirm_deadline(self):
        def delayed():
            self.now += CONFIRM_SECONDS
            return 0, 0
        self.client.GetFsmMode.side_effect = delayed
        self.c.handle("s")
        self.c.handle("\r")
        self.probe.assert_not_called()
        self.assertTrue(self.c.stair_hold)

    def test_aborted_stale_and_changed_fsm(self):
        self.c.handle("s")
        self.now += CONFIRM_SECONDS
        self.c.handle("s")
        self.c.handle("\r")
        self.probe.assert_not_called()
        self.c.handle("b")
        self.c.handle("\r", cancel_requested=lambda: True)
        self.assertTrue(self.c.stair_hold)
        self.c.handle("b")
        self.client.state = 1000
        self.c.handle("\r")
        self.assertTrue(self.c.stair_hold)

    def test_lost_stop_reply_never_renews_velocity_or_starts_capture(self):
        self.c.handle("i")
        self.client.velocity_code = 1
        self.assertIn("미확인", self.c.handle("s"))
        self.client.calls.clear()
        for key in "\rib\r":
            self.c.handle(key)
        self.c.tick()
        self.assertEqual(self.client.calls, [])
        self.probe.assert_not_called()
        self.assertTrue(self.c.stair_hold)

    def test_paste_and_key_bursts_cannot_release(self):
        keys = TerminalKeys()
        keys.commands += b"sb"
        self.assertEqual(keys.read(b"isib\r"), "s")
        self.assertEqual(keys.read(b"b\r"), "\x1b")
        self.assertEqual(keys.read(b"\x1b[200~b\r\x1b[201~"), "\x1b")

    def test_sim_never_takes_ownership(self):
        c = Controller(self.client, mujoco=True, stair_probe=self.probe)
        c.handle("s")
        c.handle("\r")
        self.assertFalse(c.stair_hold)
        self.probe.assert_not_called()

    def test_no_stop_or_probe_when_user_control_owns_the_robot(self):
        self.client.state = 1000
        self.c.handle("s")
        self.c.handle("\r")
        self.assertEqual(self.client.calls, [("read",)])
        self.assertTrue(self.c.stair_hold)
        self.probe.assert_not_called()


class HardwareInputs(unittest.TestCase):
    def test_replay_uses_exact_recording_and_checks_report(self):
        path = Path("/tmp/stair-input-example/state")
        report = dict(source="teleop_recording", diagnostic_only=True, motor_commands_sent=0,
                      backends=dict(depth="cpu", encoder="cpu", actor="cpu", feedback="cpu"),
                      inference_p95_ms=1.5, inference_max_ms=2.,
                      transfer_allowed=False, support_verified=False, entry_blockers=["support_unverified"],
                      transition_verified=False, policy_cycles=94, first_pose_gap_rad=0.1,
                      first_gap_joint="knee", pd_joint="hip", peak_unclipped_pd_ratio=1.5,
                      unclipped_pd_over_samples=1, target_step_over_cycles=3)
        with patch.object(Path, "is_file", return_value=True), patch.object(sensor.subprocess, "run") as run, \
                redirect_stdout(StringIO()) as out:
            run.return_value = NS(returncode=0, stdout=json.dumps(report))
            sensor.replay_b0(path)
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[-4:], ["--state", str(path), "--prior", "load"])
            self.assertNotIn("--live", cmd)
            self.assertIn("1.50배", out.getvalue())
            run.return_value.stdout = json.dumps(dict(report, transition_verified=True))
            with self.assertRaises(ValueError):
                sensor.replay_b0(path)
            run.return_value.returncode = 1
            with self.assertRaises(RuntimeError):
                sensor.replay_b0(path)

    def setUp(self):
        self.msg = NS(mode_pr=0, tick=1, motor_state=[NS(q=0., dq=0., tau_est=0.) for _ in range(29)])
        self.imu = NS(gyroscope=[0., 0., 0.], quaternion=[1., 0., 0., 0.])
        self.odom = NS(velocity=[0., 0., 0.], yaw_speed=0.)

    def sample(self, now=0, lag=0):
        return sensor.paired_sample(now, (now, self.msg), (now-lag, self.imu), (now, self.odom))

    def test_bad_and_stale_measurements(self):
        self.assertIsNone(self.sample(lag=40_000_001))
        self.msg.mode_pr = 1
        with self.assertRaises(ValueError):
            self.sample()
        self.msg.mode_pr = 0
        self.msg.motor_state[28].dq = float('nan')
        with self.assertRaises(ValueError):
            self.sample()

    def test_entry_rejects_corrupt_or_hot_lowstate(self):
        self.msg.mode_machine = 5
        self.msg.crc = 12
        crc = NS(Crc=lambda msg: 12)
        for m in self.msg.motor_state:
            m.temperature = [20, 21]
        sensor.check_entry_state(self.msg, crc)
        for key, value in (("crc", 13), ("mode_machine", 0), ("mode_pr", 1)):
            with patch.object(self.msg, key, value), self.assertRaises(ValueError):
                sensor.check_entry_state(self.msg, crc)
        self.msg.motor_state[-1].temperature[1] = 80
        with self.assertRaises(ValueError):
            sensor.check_entry_state(self.msg, crc)

    def test_compact_record(self):
        samples = []
        for i in range(3):
            self.msg.tick = i
            samples.append(dict(self.sample(i*16_666_666), frame=i, device_ms=i*16.67,
                                z16=np.ones((18, 32), np.uint16)))
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            sensor.save(dict(received=3), samples, Path(tmp))
            path = next(Path(tmp).glob("*/state"))
            self.assertTrue(json.loads((path/"manifest.json").read_text())["complete"])
            with np.load(path/"inputs.npz", allow_pickle=False) as z:
                self.assertEqual(z['q'].shape, (3, 29))
                self.assertEqual(z['z16'].shape, (3, 18, 32))
            with self.assertRaises(ValueError):
                sensor.save(dict(received=3), samples[::-1], Path(tmp))

    def test_camera_uses_measured_intrinsics(self):
        rs = NS(intrinsics=NS, distortion=NS(none=0), rs2_project_point_to_pixel=lambda p, v:
                (p.fx*v[0]+p.ppx, p.fy*v[1]+p.ppy))
        cfg = dict(width=640, height=480, fx=320., fy=320., cx=320., cy=240.,
                   distortion="none", coefficients=[0.]*5)
        y, x = sensor.depth_pixels(cfg, rs)
        self.assertEqual(y.shape, (18, 32))
        self.assertTrue((y > 240).all() and x[0, 0] < 320 < x[0, -1])
        with self.assertRaises(ValueError):
            sensor.depth_pixels(dict(cfg, fy=2000.), rs)

    def test_usb_and_three_read_only_streams_close_on_capture(self):
        streams, closed = {}, []
        @contextmanager
        def subscribe(nic, domain, low):
            self.assertEqual((nic, domain), ("test-nic", 7))
            streams["low"] = low.on_sample
            yield
            closed.append("low")

        class Reader:
            def __init__(self, topic, msg_type):
                self.topic = topic

            def Init(self, callback, capacity):
                streams[self.topic] = callback

            def Close(self):
                closed.append(self.topic)

        def record(seconds, w, h, fps, index, write, meta):
            self.assertEqual((seconds, w, h, fps), (2., 640, 480, 60))
            meta["intrinsics"] = {}
            streams["low"](self.msg)
            streams[sensor.TORSO](self.imu)
            streams[sensor.ODOM](self.odom)
            write(np.ones((480, 640), np.uint16), dict(frame_number=7, host_rx_monotonic_ns=300,
                  device_timestamp_ms=12., device_timestamp_domain="hardware_clock"))

        sdk = {"unitree_sdk2py.core.channel": NS(ChannelSubscriber=Reader),
               "unitree_sdk2py.idl.unitree_hg.msg.dds_": NS(IMUState_=object),
               "unitree_sdk2py.idl.unitree_go.msg.dds_": NS(SportModeState_=object)}
        with patch.dict(sys.modules, sdk), patch.object(sensor, "subscribe", subscribe), \
                patch.object(sensor.realsense, "record", record), patch.object(sensor.realsense, "_sdk"), \
                patch.object(sensor, "depth_pixels", return_value=(slice(18), slice(32))), \
                patch.object(sensor.time, "monotonic_ns", return_value=200):
            meta, samples = sensor.capture("test-nic", 7)
        self.assertEqual(closed, [sensor.ODOM, sensor.TORSO, "low"])
        self.assertEqual(samples[0]["z16"].shape, (18, 32))
        self.assertEqual(meta["received"], 1)
