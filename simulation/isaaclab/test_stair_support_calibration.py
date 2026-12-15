# Author: Codex (IIC)
"""Tick boundaries and load/transfer accounting for the offline calibration."""
import unittest

import numpy as np

from simulation.isaaclab.stair_support_calibration import measure_event, qualified_prefix


class TestSupportCalibration(unittest.TestCase):
    def event(self, ticks=75, *, other_load=50., edge=False, terminal="hardware_limit_exceeded", slip_tick=None):
        force = np.full(ticks, 50.)
        samples = np.zeros((ticks, 2, 1, 3))
        samples[:, 0, 0, 1] = force
        if slip_tick is not None:
            samples[slip_tick, 0, 0, 2] = 50. * .07
        points = np.zeros((ticks, 8))
        points[:, 0] = force
        points[:, 1] = 1.01 if edge else 1.15
        points[:, 2] = 512.
        points[:, 6] = 1.
        lane = dict(slot=64, course="up", going_m=.30, lane_world_y_m=512., outcome=terminal,
                    support={"support_threshold_n": 10.},
                    course_geometry={"geometry": {"start_x_m": 1., "width_m": 1.3}})
        return measure_event(lane, "iic_tread_1", 0, 1, .04, samples, points,
                             np.arange(1, ticks+1), force + other_load, 0)

    def test_150ms_boundary_and_terminal_tick(self):
        self.assertEqual(self.event(74)["pass_150ms"], 0)
        self.assertEqual(self.event()["pass_150ms"], 1)
        self.assertEqual(self.event(75, terminal="foot_side_collision")["qualified_ms"], 148)

    def test_sequential_credit_stops_on_the_first_missed_step(self):
        rows = [{"slot": 0, "pass_150ms": value} for value in (1, 0, 1)]
        rows.append({"slot": 1, "pass_150ms": 0})
        self.assertEqual(qualified_prefix(rows, 150), {"first_step_episodes": 1, "ordered_steps": 1})

    def test_independent_gates(self):
        self.assertEqual(self.event(edge=True)["qualified_ms"], 0)
        self.assertEqual(self.event(other_load=51.)["qualified_ms"], 0)
        self.assertEqual(self.event(slip_tick=40)["qualified_ms"], 80)


if __name__ == "__main__":
    unittest.main()
