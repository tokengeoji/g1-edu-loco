# Author: Codex (IIC)
"""Reproducible one-factor robot physics assignments."""
import math
import unittest

import numpy as np

from simulation.isaaclab.stair_domain import PROFILES, sample


class DomainTrials(unittest.TestCase):
    def test_sampling_preserves_each_lane_on_retry_and_resize(self):
        for mode in PROFILES[1:]:
            with self.subTest(mode=mode):
                rows = sample(mode, 31001, 274, 3, 35)
                self.assertEqual(rows, sample(mode, 31001, 274, 6, 35)[:3])
                self.assertNotEqual(rows, sample(mode, 31001, 275, 3, 35))

    def test_calibrated_scales_and_symmetric_disturbance_signs(self):
        for mode, key, low, high in (
            ("terrain-friction-v1","terrain_mu",.6,1.2),
            ("link-mass-v1","link_mass_scale",.9,1.1),
            ("link-com-v1","link_com_offset_scale",.9,1.1),
            ("pd-gains-v1","kp_scale",.9,1.1),
            ("pd-gains-v1","kd_scale",.9,1.1),
            ("entry-pose-v1","y_m",-.1,.1),
            ("entry-pose-v1","yaw_rad",-math.pi/18,math.pi/18),
        ):
            a = np.asarray([r[key] for r in sample(mode, 31001, 19, 75, 35)])
            self.assertTrue(np.all((low <= a) & (a <= high)))
        pushes = sample("lateral-push-v1",31001,19,75,35)
        actual = [r for r in pushes if r["start_tick"] is not None]
        self.assertGreater(len(actual), 0)
        self.assertLess(len(actual), len(pushes))
        self.assertEqual({np.sign(r["force_y_n"]) for r in actual}, {-1,1})
        self.assertTrue(all(525 <= r["start_tick"] <= 900 and r["duration_ticks"] == 50 for r in actual))
