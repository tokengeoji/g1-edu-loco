# Author: Codex (IIC)
"""Offline checks for saved handoff timing and the bounded motor history."""
import json
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from evaluation.hardware.handoff_trace import HandoffTrace, inspect_handoff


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
            self.assertEqual(data.pop("clock_anchor"),
                             dict(monotonic_ns=1_000_000_000, unix_ns=1_700_000_000_000_000_000))
            self.assertIn("2023-11-14T22:13:20.250+00:00", inspect_handoff(folder))
            path.write_text(json.dumps(data))
            report = inspect_handoff(folder)
            self.assertNotIn("추정 시각", report)
            self.assertIn("FSM 1000 확인 시각 없음", report)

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
        self.assertEqual([r["tick"] for r in rows], list(range(200)) + list(range(400, 1000)))
        for key in ("command", "step_phase", "speed_m_s"):
            self.assertNotIn(key, rows[0])
        self.assertEqual(rows[-2]["command"], "forward")
        self.assertEqual(rows[-2]["speed_m_s"], .25)
        self.assertEqual(rows[-1]["command"], "hold")
        self.assertEqual(rows[-1]["step_phase"], "settling")
        self.assertEqual(rows[-1]["speed_m_s"], 0.)
        self.assertNotIn("write_ns", rows[-1])
