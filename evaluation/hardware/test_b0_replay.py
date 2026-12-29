# Author: Codex (IIC)
"""Synthetic receive clocks. No devices or model files."""
import unittest

import numpy as np

from evaluation.hardware.b0_replay import JOINT_NAMES, frames


class CausalReplay(unittest.TestCase):
    def setUp(self):
        n = 120
        i = np.arange(n, dtype=np.int64)
        camera = 1_000_000_000 + i * 16_666_666
        self.meta = dict(complete=True, model="D435i", imu="rt/secondary_imu",
                         depth_scale_m=.001, joint_order=list(JOINT_NAMES))
        self.data = dict(rx_ns=np.repeat(camera[:, None], 4, axis=1), frame=i, tick=8*i,
                         device_ms=i*16.667, q=np.zeros((n, 29)), dq=np.zeros((n, 29)),
                         tau_est=np.zeros((n, 29)), wxyz=np.tile([1., 0., 0., 0.], (n, 1)),
                         gyro=np.zeros((n, 3)), z16=np.full((n, 18, 32), 1300, np.uint16))

    def test_no_future_read_after_delayed_receiver(self):
        t = self.data["rx_ns"]
        t[1:, 1] += 5_000_000
        t[1:, 2] += 4_000_000
        clock = np.arange(t[0, 0], t[-1, 0]+1, 20_000_000)
        old = np.searchsorted(t[:, 0], clock, side="right")-1
        self.assertEqual(np.sum(t[old].max(axis=1) > clock), 39)
        states, depth = frames(self.meta, self.data)
        self.assertEqual(len(states), 100)
        self.assertTrue((t[states].max(axis=1) <= clock).all())
        self.assertTrue((t[states+1].max(axis=1) > clock).all())
        np.testing.assert_allclose(depth, .52)

    def test_first_complete_row_and_depth_availability(self):
        t = self.data["rx_ns"]
        t[:, 2] += 37_000_000
        self.data["z16"][:] = 1000 + np.arange(len(t))[:, None, None]
        states, depth = frames(self.meta, self.data)
        self.assertEqual(states[0], 0)
        np.testing.assert_allclose(depth[:, 0, 0], (1000+states)/2500.)

    def test_delayed_image_history_and_reversed_times(self):
        states, depth = frames(self.meta, self.data)
        self.assertEqual(len(depth), 100)
        self.assertEqual(states[0], 0)
        self.data["z16"][1] = 700
        _, depth = frames(self.meta, self.data)
        np.testing.assert_allclose(depth[:3, 0, 0], [.52, .52, .28])
        t = self.data["rx_ns"]
        t[2, 2] = t[1, 2]-1
        with self.assertRaises(ValueError):
            frames(self.meta, self.data)

    def test_excess_skew_and_unsigned_clock(self):
        t = self.data["rx_ns"]
        self.data["rx_ns"] = t.astype(np.uint64)
        with self.assertRaises(ValueError):
            frames(self.meta, self.data)
        self.data["rx_ns"] = t
        t[-1, 1] += 40_000_001
        with self.assertRaises(ValueError):
            frames(self.meta, self.data)


class AccelerationChecks(unittest.TestCase):
    def test_only_pinned_feedback_can_be_compiled(self):
        from evaluation.hardware.cuda_feedback import expression
        with self.assertRaisesRegex(ValueError, "해시"):
            expression(b"untrusted graph")

    def test_bad_buffer_layout_refused_before_cuda(self):
        from evaluation.hardware.b0_replay import Captured
        from evaluation.hardware.cuda_feedback import CudaFeedback
        graph = Captured.__new__(Captured)
        graph.key, graph.shape = "obs", (1, 29)
        for value in (np.zeros((1, 29)), np.zeros((29,), np.float32),
                      np.zeros((1, 58), np.float32)[:, ::2]):
            with self.assertRaises(ValueError):
                graph.run(None, dict(obs=value))
            with self.assertRaises(ValueError):
                CudaFeedback.__new__(CudaFeedback).run(None, dict(
                    mean=value, joint=np.zeros((1, 29)), context=np.zeros((1, 4))))

    def test_reset_clears_all_action_and_depth_history(self):
        from evaluation.hardware.b0_replay import B0
        policy = B0.__new__(B0)
        policy.reset()
        policy.images.append(1)
        policy.history[-1].append(2)
        policy.prev[:] = 3
        policy.reset()
        self.assertFalse(any(policy.history) or policy.images or policy.prev.any())

    def test_trace_comparison_rejects_invalid_outputs(self):
        from evaluation.hardware.profile_b0 import differences
        good = dict(actor=np.zeros((3, 29)))
        for bad in (np.zeros((1, 29)), np.full((3, 29), np.nan)):
            with self.assertRaises(ValueError):
                differences(good, dict(actor=bad))
        self.assertFalse(differences(good, dict(actor=np.ones((3, 29))))["actor"]["allclose"])
