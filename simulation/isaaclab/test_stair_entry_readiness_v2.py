# Author: Codex (IIC)
import unittest

import numpy as np

from simulation.isaaclab.stair_entry_readiness import Edge
from simulation.isaaclab.stair_entry_readiness_v2 import BoundedStairEntryReadiness, FirstTread, measured_depth_of_tread
from simulation.isaaclab.test_stair_entry_readiness import CAMERA, render_flight


class BoundedFirstTreadTest(unittest.TestCase):
    def setUp(self):
        self.gate = BoundedStairEntryReadiness(1, CAMERA)
        self.gate.phase[0] = "step"
        self.gate.anchor[0] = [.20, -.80, -.10, 0.]
        self.gate.tread[0] = FirstTread(.20, .47, -.80, -.10, 0., 0, .06, 0, .07)
        self.request = np.array([[.40, 0., 0.]])
        self.quat = np.array([1., 0., 0., 0.])

    def run_tick(self, tick, foot, *, visible=True):
        self.gate.frame_tick = tick
        self.gate.valid_frame[:] = True
        self.gate.edge[0] = Edge(.20, 0., .06, -.10, -.80) if visible else None
        return self.gate.command(tick, self.request, np.array([[0., 0., -1.]]), np.zeros((1, 3)), foot[None])

    def feet(self, left_x, left_z, right_x, right_z):
        return np.array([[left_x, .09, left_z, *self.quat], [right_x, -.09, right_z, *self.quat]])

    def test_estimates_back_edge_from_successive_observed_levels(self):
        for rise in (-.15, .15):
            with self.subTest(rise=rise):
                d = render_flight(self.gate.stereo, rise=rise)
                self.gate.capture(0 if rise < 0 else 17, d[None], self.quat[None])
                self.assertAlmostEqual(self.gate.tread_depth[0], .27, delta=.045)
                empty = np.full_like(d, np.nan)
                self.assertIsNone(measured_depth_of_tread(self.gate.stereo, empty, self.quat, self.gate.edge[0]))

    def test_right_foot_can_qualify_even_if_old_swing_choice_was_left(self):
        feet = self.feet(.04, -.665, .27, -.765)
        self.gate.swing[0] = 0
        self.run_tick(0, self.feet(.04, -.665, .05, -.72))
        self.run_tick(10, feet)
        for t in (20, 30, 40):
            self.run_tick(t, feet)
        self.assertEqual(self.gate.phase[0], "traverse")
        self.assertEqual(self.gate.last[0]["swing_foot"], 1)
        self.assertAlmostEqual(self.gate.last[0]["toe_clearance_m"], .007, places=5)

    def test_two_feet_one_drop_lower_cannot_authorize_first_support(self):
        feet = self.feet(.60, -.865, .65, -.865)
        self.gate.swing[0] = 1
        for tick in range(0, 150, 10):
            self.run_tick(tick, feet, visible=False)
        self.assertEqual(self.gate.phase[0], "step")
        self.assertEqual(self.gate.last[0]["reason"], "first_tread_localization_lost")

    def test_step_keeps_steering_and_operator_stop_has_priority(self):
        feet = self.feet(.05, -.665, .03, -.665)
        self.run_tick(0, feet, visible=False)
        out = self.run_tick(10, feet, visible=False)
        self.assertGreater(out[0, 1], 0.)
        self.assertGreater(out[0, 2], 0.)
        self.request[:] = 0.
        self.assertTrue((self.run_tick(20, feet) == 0.).all())


if __name__ == "__main__":
    unittest.main()
