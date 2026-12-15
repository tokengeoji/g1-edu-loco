# Author: Codex (IIC)
"""Boundary probes for reward arithmetic on constructed signals, outside the trial tables."""
import unittest

import numpy as np

from replay_course import DIRECTIONAL, HORIZON, load, stable_levels, terminal_credits


class RewardTest(unittest.TestCase):
    def setUp(self):
        self.cfg = load(DIRECTIONAL / "config.json")
        self.cfg["horizon_s"] = HORIZON
        self.weight = 300.
        self.force = np.zeros((100, 5, 2))
        self.speed_force = np.zeros_like(self.force)
        self.mask = np.ones(100, dtype=bool)

    def milestones(self):
        return stable_levels(self.force, self.speed_force, slice(0, 4), 4, self.mask, self.weight, self.cfg)

    def test_no_shortcuts_or_same_side_repetition(self):
        self.force[0:20, 3, 1] = 30.
        self.assertEqual(self.milestones(), [])
        for level in range(4):
            start = 20*level
            self.force[start:start+20, level, 1] = 30.
        self.assertEqual(self.milestones(), [19])

    def test_brief_touches_and_slips(self):
        self.force[0:19, 0, 1] = 30.
        self.force[20:39, 0, 1] = 30.
        self.assertEqual(self.milestones(), [])
        self.force[:40, 0, 1] = 30.
        self.speed_force[:40, 0, 1] = 30. * .201
        self.assertEqual(self.milestones(), [])

    def test_no_predecessor_or_leading_foot_preference(self):
        for lead in range(2):
            self.force.fill(0.)
            for level in range(4):
                start = 20*level
                self.force[start:start+20, level, (lead+level) % 2] = 30.
            self.assertEqual(self.milestones(), [19, 39, 59, 79])
            self.mask[0] = False
            self.assertEqual(self.milestones(), [])
            self.mask[:] = True

    def test_early_failure_has_no_unused_time_credit(self):
        for elapsed in (0., .002, 23.998, 24.):
            terminal = terminal_credits("hardware_limit_exceeded", elapsed, self.cfg)
            self.assertAlmostEqual(sum(terminal.values()) + self.cfg["weights"]["time_s"]*elapsed, -3.98)


if __name__ == "__main__":
    unittest.main()
