# Author: Codex (IIC)
import unittest

import numpy as np

from review_ticks import reconstruct, support


class TimedSupportTest(unittest.TestCase):
    def setUp(self):
        self.dt = np.full(32, 0.005)
        self.loads = np.zeros((32, 12, 2))

    def test_elapsed_not_sample_count(self):
        self.loads[:8, 1, 0] = 0.35
        self.assertEqual(support(self.dt, self.loads, 1), ("L", 8, False))
        self.dt[1] = 0.0049
        self.assertEqual(support(self.dt, self.loads, 1), ("", 0, False))

    def test_two_feet_and_short_gaps_do_not_add(self):
        self.loads[:4, 1, 0] = 0.50
        self.loads[4:8, 1, 1] = 0.60
        self.loads[8:15, 1, 0] = 0.55
        self.loads[16:23, 1, 0] = 0.35
        self.assertEqual(support(self.dt, self.loads, 1), ("", 0, False))

    def test_skip_is_not_erased_by_late_support(self):
        self.loads[:8, 2, 0] = 0.5
        self.loads[8:16, 1, 1] = 0.7
        self.loads[16:24, 2, 0] = 0.5
        self.assertEqual(support(self.dt, self.loads, 2), ("RL", 24, True))

    def test_landing_is_not_a_step(self):
        self.loads[:, 11, 1] = 0.7
        self.assertEqual(support(self.dt, self.loads, 1), ("", 0, True))

    def test_only_upward_top_surface_contributes(self):
        meta = dict(
            n=1,
            case=["a", "b", "DOWN"],
            geoms=["iic_upper_approach", "iic_tread_1", "iic_landing"],
            bodies=["left_ankle_roll_link", "right_ankle_roll_link", "left_knee_link"],
            feet=[0, 1],
            weight=100.0,
        )
        events = np.array(
            [
                [0, 0, 1, 5, 1.10, 0, -0.002, 0, 0, 35, 35, -0.004, 1.0],
                [0, 0, 1, 6, 1.10, 0, -0.002, 0, 0, 55, 55, -0.004, 0.7],
                [0, 1, 2, 7, 1.33, 0, -0.002, 0, 0, 20, 20, -0.004, 1.0],
                [0, 1, 2, 8, 1.31, 0, 0.010, 0, 0, 15, 15, -0.004, 1.0],
                [0, 2, 1, 9, 1.16, 0, -0.002, 0, 0, 75, 75, -0.004, 1.0],
            ]
        )
        force, bad = reconstruct(meta, events, 1)
        self.assertEqual(bad, ["left_knee_link"])
        self.assertEqual(force[0, 1, 0], 0.35)
        self.assertEqual(force[0, 11, 1], 0.20)
        self.assertEqual(np.count_nonzero(force), 2)


if __name__ == "__main__":
    unittest.main()
