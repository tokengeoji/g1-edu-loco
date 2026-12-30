# Author: Codex (IIC)
"""Offline only. The controller must retain the original limits and write semantics."""
import unittest

import numpy as np

from evaluation.hardware.entry_transfer import EntryReplay
from evaluation.hardware.test_b0_split import model, pc


class EntryTest(unittest.TestCase):
    def setUp(self):
        self.history = np.zeros((6, 3, 29))
        self.history[:, 2, 9] = -2.
        self.history[0, 2, 9] = 3.
        self.c = EntryReplay(model(), self.history)
        self.x = np.zeros(29)
        self.target = np.where(self.c.p.sdk == 9, .02, 0.)

    def test_advance_on_writes_only_and_keep_original_destination(self):
        c = self.c
        for k in range(1, 83):
            raw = self.target if k == 1 else c.destination
            a = c._frame(self.x, self.x, raw, .005)
            b = c._frame(self.x, self.x, raw, .005)
            np.testing.assert_array_equal(a.q, b.q)
            self.assertAlmostEqual(a.q[9], -.02 + min(k, 80)*.04/80)
            c.accept(b, "hold", decision=k == 1)
            np.testing.assert_array_equal(c.destination, self.target)
            np.testing.assert_array_equal(c.goal, b.q[c.p.sdk])

    def test_rejection_cannot_be_blended_away(self):
        for target in (1.1, .31):
            with self.assertRaises(pc.TargetLimit):
                self.c._frame(self.x, self.x, self.target*target/.02, .005)
            self.assertEqual(self.c.writes, 0)
        self.history[:, 2, 9] = 31.
        with self.assertRaises(pc.TargetLimit):
            EntryReplay(model(), self.history)
        with self.assertRaises(ValueError):
            EntryReplay(model(), self.history[:1])
