# Author: Codex (IIC)
"""Regression cases for sparse stair credit under a 2 ms simulator clock."""
import unittest

import numpy as np

from replay import supported_levels


class TestSupport(unittest.TestCase):
    def credit(self, force):
        return supported_levels(force, bodyweight_n=300, fraction=.1, ticks=20)

    def test_alternating_qualified_feet(self):
        f = np.zeros((80, 3, 2))
        f[:25,0,0] = 30
        f[25:45,1,1] = 40
        f[50:70,2,0] = 40
        self.assertEqual(self.credit(f), [19,44,69])

    def test_repeated_taps_or_low_force(self):
        f = np.full((202, 2, 2), 29.)
        f[::2,0,0] = 200.
        self.assertEqual(self.credit(f), [])

    def test_gaps_skips_and_same_foot(self):
        f = np.zeros((100, 3, 2))
        f[:80,0,1] = 100
        f[40:80,1,1] = 100
        f[40:80,2,0] = 100
        self.assertEqual(self.credit(f), [19])

    def test_separate_support_windows_and_no_double_count(self):
        f = np.full((20, 2, 2), 50.)
        self.assertEqual(self.credit(f), [19])
        f = np.full((40, 2, 2), 50.)
        self.assertEqual(self.credit(f), [19,39])

    def test_empty_accepted_trajectory(self):
        self.assertEqual(self.credit(np.empty((0, 3, 2))), [])


if __name__ == "__main__":
    unittest.main()
