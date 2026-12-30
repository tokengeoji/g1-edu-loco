# Author: Codex (IIC)
"""Motor timing, wire format and cancellation tests. Never connect to DDS."""
import contextlib
import io
import json
import socket
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from evaluation.hardware import b0_predict, pc2_stairs as pc, stair_worker
from evaluation.hardware.handoff_trace import inspect_handoff
from evaluation.hardware.test_pc2_stairs import Feed, Model


def model():
    policy = Model()
    policy.sdk = np.array(pc.ACTOR_TO_SDK)
    policy.sign[[2, 5, 8]] = -1
    return policy


class Delivery:
    """Return one result on a later motor tick. The default latency is one tick."""

    def __init__(self, feed):
        self.feed = feed
        self.requests = []
        self.wait = pc.PERIOD_NS
        self.target = None

    def submit(self, q, dq, quat, gyro, previous, speed, age, pixels, scale):
        assert self.target is None and (pixels.shape, scale) == ((18, 32), .001)
        self.requests.append((self.feed.now, speed, age, previous.copy()))
        self.due = self.feed.now + self.wait
        self.target = np.zeros(29)
        self.target[23] = .08 if speed else .01

    def poll(self):
        if self.feed.now < self.due:
            return None
        target, self.target = self.target, None
        return target


class SplitLoop(unittest.TestCase):
    def setUp(self):
        self.f = f = Feed()
        f.image = np.full((18, 32), 2000, np.uint16)
        f.meta = {"depth_scale_m": .001}
        self.predict = Delivery(f)
        parent, worker = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.addCleanup(parent.close)
        self.addCleanup(worker.close)
        self.parent = parent
        self.parent.setblocking(False)
        self.link = stair_worker.Link(worker, lambda: f.now/1e9)
        self.native = Mock()
        self.link.output = stair_worker.UserOutput(self.native)
        self.native.prepare.side_effect = self.prepare
        self.native.write.side_effect = self.write
        self.frames = []
        self.origin = f.now
        self.delay_before = None
        self.send_owner = True
        self.end = 240

    def prepare(self, handle, pr, machine, packet):
        self.assertEqual((pr, machine), (0, 5))
        if self.link.owned and self.delay_before == len(self.frames):
            self.delay_before = None
            self.f.now += pc.LAG_NS
        self.last = np.frombuffer(packet, np.float32).reshape(5, 29)

    def write(self, handle):
        self.assertTrue(self.link.owned)
        self.assertIsNotNone(self.link.trace.times["confirmed_ns"])
        self.frames.append((self.f.now, self.last.copy()))
        return True

    def pair(self):
        t = self.f.now
        state = np.zeros(94, np.float32)
        state[87] = 1.
        return t, t, t//pc.PERIOD_NS, 0, state.tobytes(), 0, 5, bytes([1]*29), bytes(29*4)

    def event(self, tick):
        pass

    def advance(self, dt):
        self.f.wait(dt)
        tick = (self.f.now-self.origin)//pc.PERIOD_NS
        if tick == 202:
            self.assertTrue(self.parent.recv(128).startswith(b"preview "))
            self.assertEqual(self.parent.recv(128), b"ready")
            self.native.write.assert_not_called()
            if self.send_owner:
                self.parent.send(b"switch 2.001")
                self.parent.send(b"owner 3.01 2.001 2.004")
        self.event(tick)
        if tick >= self.end:
            self.parent.send(b"revoke")

    def exercise(self):
        return pc.run_stairs(model(), None, None, self.f, None, self.link,
                             lambda: self.f.now, self.advance, predictor=self.predict,
                             read_motor=self.pair, trace=self.link.trace)

    def test_combined_keys_use_same_predictor_and_zero_after_landing(self):
        self.link.integrated = True
        self.link.step = stair_worker.SingleStep()
        self.end = 685

        def event(t):
            if t in (350, 510, 670):
                self.parent.send(f"owner {self.f.now/1e9+.95}".encode())
            if t in (210, 220, 442, 460, 660):
                self.parent.send(f"i {self.f.now/1e9+1} .5".encode())
            if t == 235:
                self.parent.send(b"k")
            if t in (430, 441, 461):
                self.parent.send(f"step {self.f.now/1e9+1} .5".encode())
        self.event = event

        def feet(*args):
            tick = (self.f.now-self.origin)//pc.PERIOD_NS
            if 435 <= tick < 440:
                return (.17, -.53), (-.1, -.75)
            if 440 <= tick < 470:
                return (.17, -.60), (-.1, -.75)
            return (0., -.75), (0., -.75)

        with patch("g1_teleop.single_step.soles", side_effect=feet):
            self.exercise()
        requests = [((ns-self.origin)//pc.PERIOD_NS, speed) for ns, speed, *_ in self.predict.requests]
        self.assertEqual({v for _, v in requests}, {0., .5})
        pulses = [(210,235), (430,450), (660,685)]
        for start, end in pulses:
            self.assertTrue(any(start <= tick < end and speed == .5 for tick, speed in requests))
        self.assertTrue(all(any(a <= tick < b for a, b in pulses) for tick, v in requests if v))
        self.assertTrue(any(r["step_phase"] == "settle" and r["speed_m_s"] == 0.
                            for r in self.link.trace.tail))

    def test_one_riser_zeros_intent_before_expiry_and_waits_for_fresh_key(self):
        self.link.step = stair_worker.SingleStep(18)
        self.end = 650

        def event(t):
            if t in (350, 520):
                self.parent.send(f"owner {self.f.now/1e9+.95}".encode())
            if t in (250, 390, 396, 430, 620):
                self.parent.send(f"step {self.f.now/1e9+1} .3".encode())
            if t == 610:
                self.parent.send(b"i 4.9 .3")
            if t == 635:
                self.parent.send(b"k")
        self.event = event

        def feet(*args):
            tick = (self.f.now-self.origin)//pc.PERIOD_NS
            if 400 <= tick < 430:
                return (.17, -.57), (-.1, -.75)
            return (0., -.75), (0., -.75)

        with patch("g1_teleop.single_step.soles", side_effect=feet):
            self.exercise()
        requests = [((ns-self.origin)//pc.PERIOD_NS, speed) for ns, speed, *_ in self.predict.requests]
        forward = [tick for tick, speed in requests if speed]
        self.assertTrue(any(390 <= tick < 410 for tick in forward))
        self.assertTrue(any(620 <= tick < 635 for tick in forward))
        self.assertTrue(all(390 <= tick < 410 or 620 <= tick < 635 for tick in forward))
        self.assertIn("settle", {r["step_phase"] for r in self.link.trace.tail})
        self.assertEqual(self.link.trace.tail[-1]["speed_m_s"], 0.)
        self.assertFalse(self.link.owned)  # Final explicit revoke in advance.

    def test_one_riser_timeout_never_renews_with_repeat(self):
        self.link.step = stair_worker.SingleStep(18)
        self.end = 450

        def event(t):
            if t == 350:
                self.parent.send(b"owner 3.7")
            if t == 390:
                self.parent.send(b"step 3.05 .3")
            if t == 400:
                self.parent.send(b"step 3.9 .3")
        self.event = event
        self.exercise()
        self.assertTrue(any(speed for _, speed, *_ in self.predict.requests))
        self.assertFalse(any(speed for ns, speed, *_ in self.predict.requests if ns >= 3_050_000_000))
        self.assertIn("만료", self.link.step.note)

    def test_delayed_inference_does_not_block_arm_or_leg_commands(self):
        self.event = lambda t: setattr(self.predict, "wait", pc.LAG_NS if t == 204 else pc.PERIOD_NS)
        self.exercise()
        self.assertEqual(len(self.frames), self.end-202)
        self.assertTrue(np.all(np.diff([t for t, _ in self.frames]) == pc.PERIOD_NS))
        self.assertTrue(all(frame[0, 3] == np.float32(.01) for _, frame in self.frames))
        self.assertTrue(all(speed == 0 for _, speed, *_ in self.predict.requests))
        self.assertEqual(self.link.trace.count, len(self.frames))
        with tempfile.TemporaryDirectory() as root:
            path = self.link.trace.save("test", root)
            data = json.loads((path/"handoff.json").read_text())
            report = inspect_handoff("latest", Path(root))
            self.assertIn("왼 무릎 · 0.00 / 1.00 / 0.00", report)
            self.assertIn("1000→첫 쓰기 0.00 ms", report)
            with patch.object(sys, "argv", ["pc2_stairs", "--handoff", str(path)]), \
                    patch.object(pc, "B0") as model_factory, patch.object(pc, "sensors") as sensors, \
                    contextlib.redirect_stdout(io.StringIO()) as buffer:
                self.assertEqual(pc.main(), 0)
                self.assertEqual(buffer.getvalue().strip(), report)
                model_factory.assert_not_called()
                sensors.assert_not_called()
        self.assertEqual(data["times"]["confirmed_ns"], 2010000000)
        first = next(s for s in data["samples"] if "write_ns" in s)
        self.assertEqual(first["write_ns"], 2010000000)
        self.assertEqual(first["slew_ns"], pc.PERIOD_NS)
        self.assertTrue(all(0 <= s["slew_ns"] <= pc.PERIOD_NS
                            for s in data["samples"] if "write_ns" in s))
        self.assertAlmostEqual(first["demand_nm"][3], 1.)
        self.assertEqual(first["tau_est"][3], 0.)
        self.assertEqual(data["max_gap_ns"], pc.PERIOD_NS)

    def test_write_period_and_slew_budget_are_distinct(self):
        def delayed_write(handle):
            self.f.now += 1_280_000
            return self.write(handle)

        self.native.write.side_effect = delayed_write
        self.exercise()
        written = [r for r in self.link.trace.after if "write_ns" in r]
        self.assertGreater(len(written), 3)
        self.assertEqual(written[0]["slew_ns"], pc.PERIOD_NS)
        for a, b in zip(written, written[1:]):
            self.assertEqual(b["write_ns"] - a["write_ns"], pc.PERIOD_NS)
            self.assertEqual(b["slew_ns"], 3_720_000)

    def test_first_delayed_pack_is_rebuilt(self):
        self.delay_before = 0
        self.exercise()
        self.assertEqual(self.frames[0][0], 2010000000+pc.LAG_NS)
        self.assertEqual(self.link.writes, self.end-206)

    def test_second_delayed_pack_recovers_without_catchup(self):
        self.delay_before = 1
        self.exercise()
        self.assertEqual(self.frames[1][0]-self.frames[0][0], pc.LAG_NS+pc.PERIOD_NS)
        self.assertEqual(self.link.writes, self.end-206)

    def test_stalled_cuda_never_extends_a_target(self):
        self.event = lambda t: setattr(self.predict, "wait", 2*pc.MAX_AGE) if t == 204 else None
        with self.assertRaisesRegex(ValueError, "추론 응답"):
            self.exercise()
        self.assertLess(self.frames[-1][0]-self.predict.requests[50][0], pc.MAX_AGE)

    def test_missing_reader_fails_before_ready(self):
        self.native.matched.return_value = False
        with self.assertRaisesRegex(RuntimeError, "구독자"):
            self.exercise()
        self.assertFalse(self.link.enabled)
        self.native.write.assert_not_called()

    def test_one_depth_window_miss_does_not_invent_a_frame(self):
        read = self.f.image_at
        def intermittent(now, **kwargs):
            if now == self.origin+204*pc.PERIOD_NS:
                raise pc.MissingDepthWindow()
            return read(now, **kwargs)
        self.f.image_at = intermittent
        self.exercise()
        self.assertEqual(self.predict.requests[51][0], self.origin+205*pc.PERIOD_NS)
        self.assertEqual(len(self.frames), self.end-202)

    def test_stop_supersedes_inflight_forward(self):
        def event(tick):
            if tick == 205:  # zero-speed result in flight
                self.parent.send(b"i 3.025 .3")
            if tick == 210:  # forward result in flight
                self.parent.send(b"k")
            if tick == 211:
                self.parent.send(b"i 3.055 .3")
        self.event = event
        self.exercise()
        self.assertEqual(self.predict.requests[52][1:3], (.3, 0.))
        self.assertEqual(self.predict.requests[54][1:3], (0., 0.))
        self.assertEqual(self.predict.requests[55][1:3], (.3, 0.))
        self.assertLess(self.frames[211-202][1][0, 3], self.frames[209-202][1][0, 3])
        with tempfile.TemporaryDirectory() as root:
            path = self.link.trace.save("test", root)
            rows = json.loads((path/"handoff.json").read_text())["samples"]
            with np.load(path/"policy.npz", allow_pickle=False) as p:
                ns = p["sample_ns"]
                self.assertTrue((p["z16"] == 2000).all())
                self.assertEqual(p["z16"].dtype, np.uint16)
                np.testing.assert_array_equal(ns-p["depth_ns"], pc.LAG_NS)
                requests = dict((r[0], r[1:]) for r in self.predict.requests)
                self.assertEqual(p["submissions"], len(requests))
                for j, at in enumerate(ns):
                    speed, age, prev = requests[at]
                    self.assertEqual((p["speed_m_s"][j], p["age_s"][j]), (speed, age))
                    np.testing.assert_array_equal(p["previous"][j], prev)
                dropped = (p["speed_m_s"] > 0) & ~p["eligible"] & (p["reply_ns"] >= 0)
                self.assertTrue(dropped.any())
                self.assertTrue((p["target"][dropped, 3] == .08).all())
                self.assertTrue((p["first_write_ns"][dropped] == -1).all())
                self.assertEqual(p["writes"].sum(), len(self.frames))
                sent = [r for r in rows if "write_ns" in r]
                self.assertTrue(any(r["speed_m_s"] == .3 and r["policy_speed_m_s"] == 0.
                                    for r in sent))
                for r in sent:
                    j = np.searchsorted(ns, r["policy_sample_ns"])
                    self.assertTrue(p["eligible"][j])
                    self.assertEqual(r["policy_speed_m_s"], p["speed_m_s"][j])
                    self.assertEqual(r["depth_ns"], p["depth_ns"][j])

    def test_rejected_policy_target_is_not_a_motor_write(self):
        def reject(tick):
            if tick == 205:
                self.predict.target[23] = 100.
        self.event = reject
        with self.assertRaises(pc.TargetLimit):
            self.exercise()
        with tempfile.TemporaryDirectory() as root:
            path = self.link.trace.save("test", root)
            last = json.loads((path/"handoff.json").read_text())["samples"][-1]
            with np.load(path/"policy.npz", allow_pickle=False) as p:
                self.assertEqual(p["sample_ns"][-1], last["candidate_ns"])
                self.assertEqual(p["target"][-1, 3], 100.)
                self.assertEqual(p["writes"][-1], 0)
                self.assertNotIn("write_ns", last)

    def test_external_return_records_observation_and_stops_writes(self):
        self.event = lambda t: self.parent.send(b"revoke 802 2.1") if t == 220 else None
        self.exercise()
        times = self.link.trace.times
        self.assertEqual(times["exit_fsm"], 802)
        self.assertEqual(times["exit_observed_ns"], 2_100_000_000)
        self.assertLess(times["last_owner_ns"], times["exit_observed_ns"])
        self.assertLess(self.frames[-1][0], times["exit_observed_ns"])
        self.assertFalse(self.link.released)

    def test_no_owner_no_write(self):
        self.send_owner = False
        self.exercise()
        self.native.write.assert_not_called()
        self.assertIsNone(self.link.trace.save("cancelled"))

    def test_no_confirmation_preserves_pre_request_sample(self):
        self.send_owner = False
        self.end = 300
        self.event = lambda t: self.parent.send(b"switch 2.001") if t == 202 else None
        self.exercise()
        self.native.write.assert_not_called()
        with tempfile.TemporaryDirectory() as root:
            self.assertIn("기록 없음", inspect_handoff("latest", Path(root)))
            path = self.link.trace.save("unconfirmed", root)
            self.assertIn("FSM 1000 확인 시각 없음", inspect_handoff(path))
            data = json.loads((path/"handoff.json").read_text())
            self.assertLessEqual(data["samples"][0]["sample_ns"], data["times"]["request_ns"])

    def test_first_write_failure_preserves_confirmation(self):
        self.native.write.side_effect = None
        self.native.write.return_value = False
        with self.assertRaisesRegex(RuntimeError, "전송 미확인"):
            self.exercise()
        with tempfile.TemporaryDirectory() as root:
            path = self.link.trace.save("failed", root)
            self.assertIn("첫 DDS 쓰기 기록 없음", inspect_handoff(path))
            self.assertEqual(self.link.trace.count, 0)

    def test_native_wait_wakes_before_first_lease_and_stop_prediction(self):
        self.parent.send(b"switch 2.001")
        self.assertTrue(self.link.wait(0., self.predict))
        self.link.owned = self.link.zero_required = True
        self.predict.channel, self.predict.pending = self.link.sock, True
        self.assertTrue(self.link.wait(0., self.predict))


class Transport(unittest.TestCase):
    def test_one_inflight_request_and_feedback(self):
        left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        policy = model()
        thread = threading.Thread(target=b0_predict.infer, args=(right, policy), daemon=True)
        with right, left:
            thread.start()
            left.settimeout(1.)
            self.assertEqual(left.recv(64), b"ready")
            predictor = b0_predict.Predictor(left)
            inputs = (np.zeros(29), np.ones(29), np.array([1,0,0,0]), np.zeros(3),
                      np.arange(29), 0., 0., np.full((18, 32), 1000, np.uint16), .001)
            predictor.submit(*inputs)
            with self.assertRaisesRegex(ValueError, "중복"):
                predictor.submit(*inputs)
            np.testing.assert_array_equal(predictor.poll(), policy.target)
            np.testing.assert_array_equal(policy.history[-1][-1], np.arange(29)[policy.sdk]*policy.sign)
            left.shutdown(socket.SHUT_WR)
            thread.join(1.)
            self.assertFalse(thread.is_alive())

    def test_offline_cpp_packet_matches_sdk2_python_idl_and_crc(self):
        try:
            import _g1_userctrl as native
        except ModuleNotFoundError as exc:
            if exc.name != "_g1_userctrl":
                raise
            self.skipTest("C++ UserCtrl is built in the GPU image")
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_ as Message
        from unitree_sdk2py.utils.crc import CRC
        out = native.allocate()  # No subscription or output channel.
        frame = np.arange(145, dtype=np.float32).reshape(5, 29)/128.
        native.prepare(out, 0, 5, frame.tobytes())
        raw = native.packet(out)
        msg = Message()
        msg.mode_machine = 5
        for j, m in enumerate(msg.motor_cmd[:29]):
            m.mode = 1
            m.q, m.dq, m.kp, m.kd, m.tau = map(float, frame[:, j])
        msg.crc = CRC().Crc(msg)
        self.assertEqual(struct.unpack_from("<I", raw, len(raw)-4)[0], msg.crc)
        self.assertEqual(raw[:4], bytes([0,5,0,0]))
        for j, motor in enumerate(msg.motor_cmd):
            self.assertEqual(struct.unpack_from("<B3x5fI", raw, 4+j*28),
                             (motor.mode, motor.q, motor.dq, motor.tau, motor.kp, motor.kd, 0))
        self.assertFalse(native.matched(out))
        self.assertFalse(native.write(out))
        self.assertIsNone(native.packet(out))
        for bad in (np.nan, 0., -1.):
            frame[2, 3] = bad
            with self.assertRaises(ValueError):
                native.prepare(out, 0, 5, frame.tobytes())
