# Author: Codex (IIC)
import unittest

import numpy as np

from simulation.isaaclab.stair_command import PLANTED_RESTART_EVAL
from simulation.isaaclab.stair_entry_planted_restart import PlantedToeRestart
from simulation.isaaclab.stair_random_command import MODES


class PlantedRestartTest(unittest.TestCase):
    def allow(self, gate, tick, side=0, gaps=(.05, .19), heights=(0., 0.)):
        return gate.allow(tick, side, np.array(gaps), np.array(heights))

    def test_both_feet_and_full_settling_interval_on_either_side(self):
        for side in (0, 1):
            gate = PlantedToeRestart()
            outcome = [self.allow(gate, tick, side) for tick in range(0, 50, 10)]
            self.assertEqual(outcome, [False, False, False, True, True])

    def test_airborne_close_or_moving_toe_stays_held(self):
        for gaps, heights in [((.034, .19), (0., 0.)), ((.05, .19), (.018, 0.)),
                              ((.05, .19), (0., .018)), ((.05, np.nan), (0., 0.))]:
            gate = PlantedToeRestart()
            for tick in range(0, 110, 10):
                self.assertFalse(self.allow(gate, tick, gaps=gaps, heights=heights))
        gate = PlantedToeRestart()
        for step in range(6):
            self.assertFalse(self.allow(gate, step*10, gaps=(.09-step*.006, .21)))

    def test_single_bounded_window_and_gap_recheck_during_recovery(self):
        gate = PlantedToeRestart()
        releases = [self.allow(gate, t) for t in range(0, 500, 10)]
        self.assertEqual(sum(releases), 12)
        self.assertFalse(self.allow(gate, 520))
        gate = PlantedToeRestart()
        for t in range(0, 40, 10):
            self.allow(gate, t)
        self.assertFalse(self.allow(gate, 40, gaps=(.02, .21)))

    def test_no_borrowed_settling_across_missing_tick_or_foot_switch(self):
        for tick, side in ((40, 0), (30, 1)):
            gate = PlantedToeRestart()
            for t in (0, 10, 20):
                self.assertFalse(self.allow(gate, t))
            self.assertFalse(self.allow(gate, tick, side))
        self.assertNotIn(PLANTED_RESTART_EVAL, MODES)
