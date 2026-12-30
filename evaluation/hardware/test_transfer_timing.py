# Author: Codex (IIC)
"""Regression tests for the offline handoff timing comparison."""
from types import SimpleNamespace
import unittest

import numpy as np

from evaluation.hardware import transfer_timing as timing
from evaluation.hardware.test_analyze_handoffs import fixture


class TransferTiming(unittest.TestCase):
    def setUp(self):
        sdk = np.array(timing.pc.ACTOR_TO_SDK)
        self.policy = SimpleNamespace(sdk=sdk, kp=1.+sdk, kd=.1+sdk, speed=1.+sdk,
                                      lower=np.full(29, -3.), upper=np.full(29, 3.))
        self.data = fixture(202)
        for i, row in enumerate(self.data["samples"]):
            row.update(command="hold", speed_m_s=0.)
            if "write_ns" in row:
                row.update(target=[i*.001]*29, demand_nm=(np.arange(1, 30)*i*.001).tolist(),
                           tau_est=(np.arange(1, 30)*(i-2)*.001).tolist())

    def test_known_lag_in_sdk_order(self):
        stats = timing.summary([self.data], self.policy)
        self.assertEqual(stats["windows"], 194)
        self.assertEqual(stats["best_ticks_sdk_0_14"], [2]*15)
        self.assertEqual(stats["rmse_nm"][2], 0.)
        self.assertEqual(stats["zero_speed_entries"], 1)

    def test_no_bridging_gap_or_missing_write(self):
        for row in self.data["samples"][50:]:
            row["sample_ns"] += 500000000
        self.data["samples"][100].pop("write_ns")
        result = timing.summary([self.data], self.policy)
        self.assertEqual(result["windows"], 194-6-7)
        self.assertEqual(result["zero_speed_entries"], 0)
        self.assertEqual(result["slew"]["pairs"], 199-1-2)

    def test_slew_bound_is_distinct_from_write_period(self):
        for r in self.data["samples"]:
            if "write_ns" in r:
                r["write_ns"] = r["sample_ns"] + 1_250_000
        row = self.data["samples"][10]
        row.update(command="forward", slew_ns=3_720_000)
        stats = timing.summary([self.data], self.policy)["slew"]
        self.assertEqual(stats["write_median_ms"], 5.)
        self.assertEqual(stats["upper_median_ms"], 3.75)
        self.assertEqual(stats["forward_lower_median_ms"], 1.)
        self.assertEqual(stats["recorded_median_ms"], 3.72)
        self.assertEqual(stats["recorded"], 1)
        self.assertEqual(stats["inconsistent"], 0)
        row["slew_ns"] = 4_000_000
        self.assertEqual(timing.summary([self.data], self.policy)["slew"]["inconsistent"], 1)

    def test_same_ankle_write_before_and_after_reversal(self):
        values = timing.samples(self.data)
        sdk = self.policy.sdk[-1]
        values["q"][[10, 12], sdk] = 2.99
        values["dq"][10:13, sdk] = [2., 1., -2.]
        values["target"][10, sdk] = 2.99
        values["tau_est"][12, sdk] = 2.*self.policy.kd[-1] - 12.
        b = timing.brake_alignment(self.policy, values, timing.consecutive(values))
        self.assertEqual(b.shape, (1, 5, 3))
        np.testing.assert_allclose(b[0, :, 0], [-24., -12., 24., 0., 0.])
        np.testing.assert_allclose(b[0, 2, 1:], [12., 0.])
        values["written"][11] = False
        self.assertEqual(len(timing.brake_alignment(self.policy, values, timing.consecutive(values))), 0)

    def test_unknown_intent_and_inconsistent_saved_pd(self):
        row = self.data["samples"][12]
        row.pop("speed_m_s")
        self.assertEqual(timing.summary([self.data], self.policy)["zero_speed_entries"], 0)
        row["demand_nm"][3] += .1
        with self.assertRaises(AssertionError):
            timing.summary([self.data], self.policy)
