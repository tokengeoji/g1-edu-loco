# Author: Codex (IIC)
import unittest

import numpy as np

from simulation.isaaclab.stair_command import ASCENT_SWEEP_EVAL
from simulation.isaaclab.stair_entry_sweep_evaluation import FirstLipSweep
from simulation.isaaclab.stair_random_command import MODES


class SweepTest(unittest.TestCase):
    def run_samples(self, xs, zs=None, *, side=0, rise=.1, source_age=0):
        tracker = FirstLipSweep()
        flags = []
        for j, x in enumerate(xs):
            feet = np.array([[.05, .1, -.78, 1., 0., 0., 0.], [.05, -.1, -.78, 1., 0., 0., 0.]])
            feet[side, 0] = x
            if zs is not None:
                feet[side, 2] = zs[j]
            flags.append(tracker.observe(10*j, 0., .60, -.78, rise, feet, np.array([0.,0.,-1.]), 10*j-source_age))
        return np.array(flags)

    def test_low_approaching_toe_requires_two_consecutive_predictions_on_either_side(self):
        for side in (0, 1):
            flags = self.run_samples([.355, .371, .387, .403], side=side)
            self.assertFalse(flags[:3].any())
            self.assertTrue(flags[3,side])
            self.assertFalse(flags[:,1-side].any())

    def test_stationary_trailing_or_receding_foot_does_not_veto(self):
        for xs in ([.400]*4, [.403,.387,.371,.355], [.355,.378,.393,.396]):
            self.assertFalse(self.run_samples(xs).any())

    def test_above_edge_or_landing_on_flat_before_edge(self):
        xs = [.355,.371,.387,.403]
        self.assertFalse(self.run_samples(xs,[-.70]*4).any())
        self.assertFalse(self.run_samples(xs,[-.780,-.801,-.822,-.843]).any())

    def test_stale_localization_and_downward_flight_ineligible(self):
        xs = [.355,.371,.387,.403]
        self.assertFalse(self.run_samples(xs,source_age=51).any())
        self.assertFalse(self.run_samples(xs,rise=-.1).any())
        self.assertNotIn(ASCENT_SWEEP_EVAL, MODES)


if __name__ == "__main__":
    unittest.main()
