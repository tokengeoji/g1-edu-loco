# Author: Codex
"""Exercise the shared robot teleop controller against the local policy target."""

import unittest

from simulation.teleop.walk import Controller, MODES, PolicyVelocity, handle_key


class PolicyKeyboardTest(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.target = PolicyVelocity(lambda: self.now)
        self.controller = Controller(self.target, clock=lambda: self.now)

    def test_repeated_input_changes_the_goal_only_at_dispatch_and_expires(self):
        handle_key(self.controller, "j")
        handle_key(self.controller, "e")
        self.now = 0.05
        handle_key(self.controller, "j")
        self.assertEqual(self.target.velocity, (0, 0, 0.30))
        self.now = 0.11
        handle_key(self.controller, "j")
        self.assertAlmostEqual(self.target.velocity[2], 0.33)
        self.now = 1.11
        self.controller.tick()
        self.assertIsNone(self.controller.moving_key)
        self.assertEqual(self.target.velocity, (0, 0, 0))

    def test_fixed_straight_speed_and_simulator_only_mode_reporting(self):
        controller = Controller(self.target, clock=lambda: self.now, straight_speed=0.18)
        handle_key(controller, "+")
        for mode in MODES:
            with self.subTest(mode=mode):
                handle_key(controller, ",")
                self.assertEqual(self.target.velocity, (-0.18, 0, 0))
                self.assertIn("실기체", handle_key(controller, mode))
                handle_key(controller, "\r")
                self.assertEqual(self.target.velocity, (0, 0, 0))
        self.assertIn("평지 보행", handle_key(controller, "f"))
        self.assertNotIn("FSM=500", handle_key(controller, "f"))

    def test_help_and_stop_clear_motion_and_do_not_renew_the_command(self):
        for key in ("?", "\x1b", "k", "K", " "):
            with self.subTest(key=key):
                handle_key(self.controller, "J")
                self.assertEqual(self.target.velocity, (0, 0.10, 0))
                handle_key(self.controller, key)
                self.assertEqual(self.target.velocity, (0, 0, 0))
                self.assertIsNone(self.controller.moving_key)

    def test_timed_velocity_updates_only_until_the_original_input_deadline(self):
        controller = Controller(self.target, clock=lambda: self.now, timed_velocity=True)
        handle_key(controller, "i")
        self.now = 0.7
        controller.tick()
        self.assertAlmostEqual(self.target.valid_until, 1.0)
        self.now = 1.01
        self.assertEqual(self.target.velocity, (0, 0, 0))
        controller.tick()
        self.assertIsNone(controller.moving_key)


if __name__ == "__main__":
    unittest.main()
