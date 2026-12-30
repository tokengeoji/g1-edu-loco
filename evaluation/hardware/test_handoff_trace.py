# Author: Codex (IIC)
"""Offline checks for saved handoff timing and the bounded motor history."""
import json
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from evaluation.hardware.handoff_trace import HandoffTrace, inspect_handoff, replay_policy


class HandoffRecording(unittest.TestCase):
    def test_utc_anchor_and_legacy_report(self):
        with patch("evaluation.hardware.handoff_trace.time") as clock:
            clock.monotonic_ns.side_effect = [999_999_990, 1_000_000_010]
            clock.time_ns.return_value = 1_700_000_000_000_000_000
            trace = HandoffTrace()
            trace.request(1.25)
            clock.time_ns.assert_called_once_with()
        with tempfile.TemporaryDirectory() as root:
            folder = trace.save("unconfirmed", root)
            path = folder / "handoff.json"
            data = json.loads(path.read_text())
            self.assertFalse((folder/"policy.npz").exists())
            self.assertNotIn("마지막 표본", inspect_handoff(folder))
            self.assertEqual(data.pop("clock_anchor"),
                             dict(monotonic_ns=1_000_000_000, unix_ns=1_700_000_000_000_000_000))
            self.assertIn("2023-11-14T22:13:20.250+00:00", inspect_handoff(folder))
            path.write_text(json.dumps(data))
            report = inspect_handoff(folder)
            self.assertNotIn("추정 시각", report)
            self.assertIn("FSM 1000 확인 시각 없음", report)
            data["samples"] = [{"command": "hold"}, {"speed_m_s": 0., "write_ns": 0}]
            path.write_text(json.dumps(data))
            report = inspect_handoff(folder)
            self.assertIn("마지막 표본 · 요청 m/s 0.0 · 쓰기 기록 있음", report)
            self.assertNotIn("입력 hold", report)

    def test_initial_window_and_last_600_samples_include_unwritten_stop(self):
        trace = HandoffTrace()
        trace.ownership(0.1, 0.2, 0.3)
        state = SimpleNamespace(modes=bytes(29), motorstate=bytes(29 * 4))
        sample = (np.zeros(29),) * 3 + (np.array([1., 0., 0., 0.]), np.zeros(3))
        for tick in range(1000):
            state.tick = tick
            now = 300_000_000 + tick * 5_000_000
            trace.sample(now, now, now, state, sample, True)
            if tick == 998:
                trace.current.update(command="forward", speed_m_s=np.float32(.25),
                                     step_phase="climbing")
            if tick == 999:
                trace.current.update(command="hold", speed_m_s=0., step_phase="settling")
        with tempfile.TemporaryDirectory() as root:
            path = trace.save("stopped", root)
            rows = json.loads((path / "handoff.json").read_text())["samples"]
            self.assertIn("마지막 표본 · 입력 hold · 단계 settling · 요청 m/s 0.0 · 쓰기 기록 없음",
                          inspect_handoff(path))
        self.assertEqual([r["tick"] for r in rows], list(range(200)) + list(range(400, 1000)))
        for key in ("command", "step_phase", "speed_m_s"):
            self.assertNotIn(key, rows[0])
        self.assertEqual(rows[-2]["command"], "forward")
        self.assertEqual(rows[-2]["speed_m_s"], .25)
        self.assertEqual(rows[-1]["command"], "hold")
        self.assertEqual(rows[-1]["step_phase"], "settling")
        self.assertEqual(rows[-1]["speed_m_s"], 0.)
        self.assertNotIn("write_ns", rows[-1])

    def test_inference_windows_keep_entry_and_tail_without_joining_the_gap(self):
        trace = HandoffTrace()
        pixels = np.ones((18, 32), np.uint16)
        inputs = (np.zeros(29), np.zeros(29), np.zeros(4), np.zeros(3), np.ones(29), 0., 0.)
        for tick in range(3200):
            if tick == 100:
                trace.request(2.)
            now = tick*20_000_000
            trace.current = dict(sample_ns=now, low_ns=now-1, imu_ns=now-2)
            trace.submitted(now-20_000_000, inputs, pixels, .001)
            if tick != 3199:
                trace.replied(now+1, np.zeros(29), True)
        with tempfile.TemporaryDirectory() as root:
            path = trace.save("test", root)
            with np.load(path/"policy.npz", allow_pickle=False) as p:
                self.assertEqual(p["submissions"], 3200)
                np.testing.assert_array_equal(p["sample_ns"], np.r_[64:150, 200:3200]*20_000_000)
                np.testing.assert_array_equal(p["sequence"], np.r_[64:150, 200:3200])
                self.assertEqual(p["reply_ns"][-1], -1)
                self.assertTrue(np.isnan(p["target"][-1]).all())
                self.assertFalse(p["eligible"][-1])

    def test_only_complete_depth_history_is_scored_after_missing_inputs(self):
        trace = HandoffTrace()
        trace.request(1.)
        model = SimpleNamespace(sdk=np.arange(28, -1, -1), reset=lambda: None,
                                normalize=lambda z, scale: z*scale,
                                step=lambda *args, previous_goal: previous_goal[::-1])
        for tick in range(90):
            now = 1_000_000_000+tick*20_000_000
            if tick == 50:
                trace.submissions += 10
            trace.current = dict(sample_ns=now, low_ns=now-1, imu_ns=now-2)
            target = np.arange(29)
            args = (target, target, np.zeros(4), np.zeros(3), target, .5, .1 if 50 <= tick < 87 else 0.)
            trace.submitted(now-20_000_000, args, np.ones((18, 32), np.uint16), .001)
            trace.replied(now+1, target+(tick == 51), tick != 89)
        with tempfile.TemporaryDirectory() as root:
            path = trace.save("test", root)/"policy.npz"
            report = replay_policy(model, path)
            self.assertEqual(report, dict(submissions=100, retained=90, compared=53,
                                          max_target_error_rad=0., motor_commands_sent=0))
