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
from .control import Controller, VELOCITY
from .test_control import NativeClient, ZERO


class ManualHold(unittest.TestCase):
    def setUp(self):
        self.client = NativeClient()
        self.client.state = 802
        self.client.GetFsmMode = Mock(return_value=(0, 0))
        self.client.SwitchToUserCtrl = Mock(return_value=0)
        self.client.SwitchToInternalCtrlLast = Mock(return_value=0)
        self.job = Mock(phase="preparing", deadline=0., status="센서 확인 중")
        self.job.poll.return_value = None
        self.factory = Mock(return_value=self.job)
        self.now = 100.
        self.c = Controller(self.client, stair_factory=self.factory, clock=lambda: self.now)

    def tearDown(self):
        # These tests cover entry and cancellation before any transfer.
        self.client.SwitchToUserCtrl.assert_not_called()
        self.client.SwitchToInternalCtrlLast.assert_not_called()

    def test_ordinary_8_keeps_builtin_gait_and_all_movement_keys(self):
        self.client.state = 4
        self.c.handle("8")
        self.assertEqual(self.client.calls, [])
        self.assertIn("501 진입 미확인", self.c.handle("\r"))
        self.assertIn(("fsm", 501), self.client.calls)
        self.client.state = 501
        for key, velocity in VELOCITY.items():
            with self.subTest(key=key):
                self.c.handle(key)
                self.assertEqual(self.client.wrapper_calls[-1], ("Move", *velocity))
        self.factory.assert_not_called()
        self.assertFalse(self.c.in_s_mode)

    def test_non_gpu_s_stops_without_starting_policy_or_changing_gait(self):
        for state in (501, 802):
            with self.subTest(state=state):
                self.client.state = state
                self.client.wrapper_calls.clear()
                controller = Controller(self.client)
                controller.handle("i")
                self.assertIn("GPU", controller.handle("s"))
                self.assertFalse(controller.stair_hold)
                self.assertIsNone(controller.moving_key)
                controller.handle("j")
                self.assertEqual(self.client.wrapper_calls, [
                    ("Move", .3, 0., 0.), ("StopMove",), ("Move", 0., 0., .3)])
        self.client.GetFsmMode.assert_not_called()

    def test_uppercase_s_never_selects_or_locks_a_mode(self):
        self.c.handle("8")
        self.c.handle("S")
        self.c.handle("\r")
        self.assertEqual(self.client.calls, [])
        self.c.handle("i")
        self.c.handle("S")
        self.assertEqual(self.client.wrapper_calls, [("Move", .3, 0., 0.), ("StopMove",)])
        self.assertFalse(self.c.stair_hold)
        self.factory.assert_not_called()

    def test_mujoco_does_not_use_physical_stair_factory(self):
        controller = Controller(self.client, mujoco=True, stair_factory=self.factory)
        for key in "sS\r":
            controller.handle(key)
        self.assertEqual(self.client.calls, [])
        self.factory.assert_not_called()
        self.assertFalse(controller.stair_hold)

    def test_s_does_not_take_over_external_user_control(self):
        self.client.state = 1000
        for key in "s\ri":
            self.c.handle(key)
        self.assertTrue(self.c.stair_hold)
        self.c.close(force_stop=True)
        self.assertEqual(self.client.calls, [("read",)])
        self.client.GetFsmMode.assert_not_called()
        self.factory.assert_not_called()

    def test_501_is_still_builtin_and_s_never_inserts_a_run_request(self):
        self.client.state = 501
        message = self.c.handle("s")
        self.assertIn("현재 FSM=501", message)
        self.assertIn("WalkRun(FSM 802)", message)
        self.assertIn("인계 요청 없음", message)
        self.assertIsNone(self.c.handle("\r"))
        self.assertFalse(self.c.in_s_mode)
        self.factory.assert_not_called()
        self.assertNotIn(("fsm", 802), self.client.calls)
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)])

    def test_501_after_802_preparation_cancels_before_userctrl(self):
        self.c.handle("s")
        self.job.phase = "ready"
        self.client.state = 501
        self.assertIn("FSM=501", self.c.handle("\r"))
        self.assertFalse(self.c.in_s_mode)

    def test_delayed_802_requires_a_fresh_s(self):
        self.client.state = 4
        self.c.handle("2")
        self.c.handle("\r")
        self.c.handle("s")
        self.assertEqual(self.client.wrapper_calls, [])
        self.client.state = 802
        self.c.handle("f")
        self.c.handle("\r")
        self.factory.assert_not_called()
        self.c.handle("s")
        self.factory.assert_called_once_with()
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)])

    def test_s_cannot_transfer_a_move_from_another_gait(self):
        self.client.state = 501
        self.c.handle("i")
        self.client.state = 802
        self.c.handle("s")
        self.assertIsNone(self.c.moving_key)
        self.assertEqual(self.client.wrapper_calls, [("Move", .3, 0., 0.), ("StopMove",)])
        self.factory.assert_not_called()

    def test_s_rechecks_802_after_stop_and_checks_for_queued_cancel(self):
        states = iter([802, 501])
        self.client.on_read = lambda: setattr(self.client, "state", next(states))
        self.c.handle("s")
        self.client.on_read = lambda: None
        self.client.state = 802
        self.assertIn("취소", self.c.handle("s", cancel_requested=lambda: True))
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)] * 2)
        self.factory.assert_not_called()

    def test_s_stops_owned_motion_before_a_failed_fsm_read(self):
        self.c.handle("i")
        self.client.calls.clear()
        self.client.read_code = 3104
        self.assertIn("3104", self.c.handle("s"))
        self.assertEqual(self.client.calls, [ZERO, ("read",)])
        self.assertIsNone(self.c.moving_key)
        self.assertTrue(self.c.stair_hold)
        self.factory.assert_not_called()

    def test_lost_stop_reply_blocks_renewal_and_policy_start(self):
        for timed in (False, True):
            with self.subTest(timed=timed):
                self.client.velocity_code = 0
                controller = Controller(self.client, stair_factory=self.factory,
                                        timed_velocity=timed, clock=lambda: self.now)
                controller.handle("i")
                self.client.velocity_code = 4201
                self.assertIn("4201", controller.handle("s"))
                self.assertEqual(self.client.calls[-1], ZERO)
                self.assertTrue(controller.stair_hold)
                self.assertIsNone(controller.active_input_deadline)
                self.now += .2
                self.client.calls.clear()
                controller.tick()
                controller.handle("i")
                self.assertEqual(self.client.calls, [])
                self.factory.assert_not_called()

    def test_missing_binding_or_unavailable_worker_never_falls_back_to_move(self):
        with patch.object(self.client, "SwitchToUserCtrl", None):
            self.assertIn("SDK", self.c.handle("s"))
        self.factory.assert_not_called()
        self.factory.side_effect = RuntimeError("worker unavailable")
        self.assertIn("worker unavailable", self.c.handle("s"))
        self.c.handle("i")
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)] * 2)
        self.assertFalse(self.c.in_s_mode)
        self.assertTrue(self.c.stair_hold)

    def test_preparation_is_idle_and_cancellable_without_an_automatic_move(self):
        for key in ("k", " ", "\x1b", "b", "8"):
            with self.subTest(key=key):
                self.c.handle("s")
                self.assertTrue(self.c.in_s_mode)
                for pending in "s\rii,j":
                    self.c.handle(pending)
                self.assertIsNone(self.c.moving_key)
                self.assertIn("취소", self.c.handle(key))
                self.assertFalse(self.c.in_s_mode)
                self.assertFalse(self.c.stair_hold)
                self.assertIsNone(self.c.handle("\r"))
                self.job.forward.assert_not_called()
                self.job.close.assert_called_once_with()
                self.job.reset_mock()
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)] * 5)

    def test_failed_preparation_keeps_movement_blocked(self):
        self.c.handle("s")
        self.job.poll.side_effect = RuntimeError("sensor offline")
        self.assertIn("sensor offline", self.c.tick())
        self.job.close.assert_called_once_with()
        self.c.handle("i")
        self.assertFalse(self.c.in_s_mode)
        self.assertTrue(self.c.stair_hold)
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)])

    def test_ready_needs_static_state_and_fresh_confirmation(self):
        self.c.handle("s")
        self.job.phase = "ready"
        self.assertIn("인계 취소", self.c.handle("\r", cancel_requested=lambda: True))
        self.client.GetFsmMode.return_value = (0, 1)
        self.assertIn("정적 상태 이탈", self.c.handle("\r"))
        self.assertFalse(self.c.in_s_mode)
        self.job.close.assert_called_once_with()
        self.assertEqual(self.client.wrapper_calls, [("StopMove",)])

    def test_live_terminal_stops_move_and_prepares_only_on_s(self):
        def ready(readers, _writers, _errors, timeout):
            return (readers if timeout else [], [], [])

        events = [b"S", b"i", b"s", b"f", b"i", b"k", b"\x04"]
        with patch.object(cli, "connect", return_value=(self.client, "sport", 802)), \
                patch.object(cli, "live_session_lock", return_value=nullcontext()), \
                patch.object(cli, "keyboard_terminal", return_value=nullcontext()), \
                patch.object(cli.select, "select", side_effect=ready), \
                patch.object(cli.os, "read", side_effect=events), \
                patch("g1stairs.camera.keepalive.status", return_value={"error": "offline"}) as status, \
                patch(__package__ + ".stair_session.StairSession", self.factory), patch("subprocess.Popen") as start, \
                patch.object(sys, "stdin"), redirect_stdout(StringIO()) as output, \
                patch.object(output, "isatty", return_value=True), \
                patch.dict(cli.os.environ, {"G1_B0_BACKEND": "cuda"}):
            self.assertEqual(cli.main(["--interface", "test-nic", "--domain", "7"]), 0)
        self.factory.assert_called_once_with("test-nic", 7, rise_cm=None)
        start.assert_not_called()
        self.job.close.assert_called_once_with()
        self.job.forward.assert_not_called()
        self.assertEqual(status.call_count, 2)
        self.assertIn("B0 preparing", output.getvalue())
        self.assertEqual(self.client.wrapper_calls, [
            ("Move", .3, 0., 0.), ("StopMove",), ("StopMove",)])


class HardwareInputs(unittest.TestCase):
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
            self.msg.mode_machine = 5
            self.msg.crc = 12
            for motor in self.msg.motor_state:
                motor.temperature = [20, 21]
            crc = NS(Crc=Mock(return_value=12))
            meta, samples = sensor.capture("test-nic", 7, crc)
            crc.Crc.assert_called_once_with(self.msg)
        self.assertEqual(closed, [sensor.ODOM, sensor.TORSO, "low"])
        self.assertEqual(samples[0]["z16"].shape, (18, 32))
        self.assertEqual(meta["received"], 1)
