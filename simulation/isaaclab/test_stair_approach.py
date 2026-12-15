# Author: Codex (IIC)
import random
import unittest

from simulation.isaaclab.stair_train import sample_approach_offsets


class TrainingApproachTest(unittest.TestCase):
    def test_sampling_is_reproducible_and_independent_of_action_rng(self):
        before = random.getstate()
        first = sample_approach_offsets(11, 102, 75)
        self.assertEqual(before, random.getstate())
        self.assertEqual(first, sample_approach_offsets(11, 102, 75))
        self.assertNotEqual(first, sample_approach_offsets(11, 103, 75))
        self.assertNotEqual(first, sample_approach_offsets(12, 102, 75))
        offsets = [row["x_m"] for row in first]
        self.assertTrue(all(-.20 <= x <= .20 for x in offsets))
        self.assertLess(min(offsets), -.15)
        self.assertGreater(max(offsets), .15)
        self.assertTrue(all(row["y_m"] == row["yaw_rad"] == 0 for row in first))
