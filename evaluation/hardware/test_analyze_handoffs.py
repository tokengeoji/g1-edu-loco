# Author: Codex (IIC)
"""Synthetic, read-only input fixtures for handoff telemetry summaries."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from evaluation.hardware import analyze_handoffs as analysis


def fixture(n=3):
    rows = []
    for i in range(n):
        ns = 5000000*i
        row = dict(sample_ns=ns, low_ns=ns, imu_ns=ns, q=[0.]*29,
                   dq=[0.]*29, tau_est=[0.]*29, motor_mode=[1]*29,
                   motorstate=[0]*29, wxyz=[1., 0., 0., 0.], gyro=[0.]*3)
        if 0 < i < n-1:
            row.update(write_ns=ns+2, policy_sample_ns=ns-2, target=[.2]*29, demand_nm=[-4.]*29)
        rows.append(row)
    return dict(clock="monotonic_ns", order="sdk", samples=rows, writes=n-2,
                max_gap_ns=0, end="test")


class HandoffAnalysis(unittest.TestCase):
    def setUp(self):
        sdk = np.array(analysis.pc.ACTOR_TO_SDK)
        p = SimpleNamespace(sdk=sdk, sign=np.where((sdk >= 12) & (sdk <= 14), -1., 1.),
                            speed=sdk+1., effort=sdk+4., lower=np.full(29, -2.),
                            upper=np.full(29, 2.), urdf=np.tile([-1., 1.], (29, 1)))
        self.bounds = analysis.limits(p)

    def test_sdk_limits_measured_and_written_only(self):
        data = fixture()
        data["samples"][-1]["q"][3] = 1.1
        data["samples"][-1]["tau_est"][3] = -14.
        data["samples"][-1]["dq"][3] = 4.
        data["samples"][-1]["motorstate"][3] = 16
        values = analysis.samples(data)
        knee = list(analysis.axis_stats(values, self.bounds))[3]
        self.assertEqual(knee["joint"], "left_knee")
        self.assertEqual(knee["motorstate"], "0|16")
        self.assertEqual(knee["q_outside"], 1)
        self.assertEqual(knee["tau_est_peak_ratio"], 2.)
        self.assertEqual(knee["dq_peak_ratio"], 1.)
        self.assertEqual(knee["dq_outside"], 0)
        self.assertEqual(knee["target_min"], .2)
        self.assertEqual(knee["demand_nm_max"], -4.)
        self.assertEqual(knee["saved_writes"], 1)
        before = dict(analysis.windows(values))["before"]
        self.assertIsNone(next(analysis.axis_stats(before, self.bounds))["target_min"])

    def test_pd_envelope_is_not_an_applied_torque(self):
        p = SimpleNamespace(sdk=np.arange(29), lower=np.full(29, -1.), upper=np.ones(29),
                            kp=np.full(29, 100.), kd=np.ones(29), speed=np.full(29, 10.),
                            effort=np.full(29, 50.), names=list(range(29)))
        values = analysis.samples(fixture())
        bounds = analysis.next_pd_bounds(p, values)
        self.assertAlmostEqual(bounds["next_pd_max_upper_ratio"], .5)
        self.assertAlmostEqual(bounds["next_pd_max_lower_ratio"], .3)
        values["time"][-1] += 1_000_000_000
        self.assertEqual(analysis.next_pd_bounds(p, values), {})

    def test_windows_do_not_pad_or_duplicate(self):
        self.assertEqual([(k, len(v["time"])) for k, v in analysis.windows(analysis.samples(fixture(221)))],
                         [("before", 1), ("first", 200), ("tail", 20)])
        self.assertEqual([(k, len(v["time"])) for k, v in analysis.windows(analysis.samples(fixture()))],
                         [("before", 1), ("first", 2)])

    def test_reject_wrong_order_shape_or_nonfinite(self):
        for key, value in (("target", [0.]*28), ("q", [float("nan")]*29), ("sample_ns", 0)):
            data = fixture()
            data["samples"][1][key] = value
            with self.assertRaises(ValueError):
                analysis.samples(data)
        data = fixture()
        data["order"] = "actor"
        with self.assertRaises(ValueError):
            analysis.samples(data)

    def test_empty_and_available_logs_reported_separately(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            for name in ("a", "b", "empty"):
                (root/name).mkdir()
                (root/name/"handoff.json").write_text("" if name == "empty" else json.dumps(fixture()))
            counts = analysis.export(root, root/"out", self.bounds)
            self.assertEqual(counts, dict(sessions=2, by_axis=29, by_window=116, by_session=58, unreadable=1))
            with (root/"out/by_axis.csv").open(encoding="utf-8-sig") as f:
                axis = list(csv.DictReader(f))[0]
            self.assertEqual(axis["samples"], "6")
            self.assertEqual(axis["saved_writes"], "2")
            with self.assertRaises(FileExistsError):
                analysis.export(root, root/"out", self.bounds)
