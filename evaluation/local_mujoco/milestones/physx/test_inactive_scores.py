"""Check the diagnostic on deliberately identical and split initial observations."""
import unittest

import numpy as np

from inactive_scores import compare, objective


class PassiveConditions(unittest.TestCase):
    def setUp(self):
        self.scores = np.ones((2, 7, 4))
        self.first = np.full_like(self.scores, .531)

    def test_policy_inactive_at_threshold(self):
        self.assertEqual(compare(self.scores, self.first),
                         dict(no_signal=True, switched=False, changed_top_three=False,
                              passive_effect=False, down_winner_change=False))
        np.testing.assert_allclose(objective(self.scores[0]), 1.42)

    def test_identical_coefficients_can_be_ranked_by_lane(self):
        self.scores[0, :, 1] = 0
        self.scores[0, 4, 1] = 1
        self.assertTrue(all(compare(self.scores, self.first).values()))

    def test_engine_specific_gate(self):
        self.first[0, :, 0] = .529
        self.scores[0, :, 0] = 0
        self.scores[0, 1, 0] = 1
        self.assertFalse(any(compare(self.scores, self.first).values()))
        self.first[0, 1, 0] = .531
        self.assertFalse(compare(self.scores, self.first)['no_signal'])

    def test_reject_nonfinite(self):
        self.first[0, 1, 0] = np.nan
        with self.assertRaises(AssertionError):
            compare(self.scores, self.first)
