# Author: Codex (IIC)
"""Synthetic foot paths only, without a robot or physics engine."""
from contextlib import redirect_stderr
import io
import unittest
from unittest.mock import patch

from . import __main__ as cli
from .single_step import SingleStep


LEVEL = ((0., -.75), (0., -.75))
SPLIT = ((.16, -.57), (-.1, -.75))


def raised(height, right=False):
    pair = ((.16, -.75+height), (-.1, -.75))
    return pair[::-1] if right else pair


class StepTest(unittest.TestCase):
    def setUp(self):
        self.step = SingleStep(18)
        self.clock = 0

    def observe(self, feet, dt=5, quiet=False):
        self.clock += dt
        with patch(__package__ + ".single_step.soles", return_value=feet):
            self.step.observe(self.clock*1_000_000, None, None, quiet)
        return self.step.phase

    def ready(self):
        self.assertFalse(self.step.start())
        self.observe(LEVEL)
        self.assertEqual(self.observe(LEVEL, 201, True), "ready")
        self.assertTrue(self.step.start())
        self.assertFalse(self.step.start())

    def test_both_leads_and_no_restart(self):
        self.ready()
        for feet in (SPLIT, SPLIT[::-1]):
            self.assertEqual(self.observe(feet), "climb")
            self.assertEqual(self.observe(feet, 0), "climb")
            self.assertEqual(self.observe(feet, 51), "settle")
            self.assertFalse(self.step.start())
            self.observe(LEVEL)
            self.assertEqual(self.observe(LEVEL, 1000), "settle")
            self.assertEqual(self.observe(LEVEL, 5, True), "ready")
            self.assertIn("한 단 상승 추정", self.step.note)
            self.assertEqual(self.observe(LEVEL, 5000, True), "ready")
            self.assertTrue(self.step.start())

    def test_variable_rise_is_inferred_afresh_on_either_side(self):
        self.step = SingleStep()
        self.ready()
        for height, right in ((.13, False), (.20, True), (.10, True)):
            self.assertIsNone(self.step.rise)
            for z in (.05, height, height+.04, height+.03, height):
                self.assertEqual(self.observe(raised(z, right)), "climb")
            self.assertEqual(self.observe(raised(height, right), 0), "climb")
            self.assertEqual(self.observe(raised(height, right), 49), "climb")
            self.assertEqual(self.observe(raised(height, right), 1), "settle")
            self.assertAlmostEqual(self.step.rise, height)
            self.assertEqual(self.step.lead, int(right))
            self.assertFalse(self.step.start())
            self.observe(LEVEL)
            self.assertEqual(self.observe(LEVEL, 210, True), "ready")
            self.assertIn("한 단 상승 추정", self.step.note)
            self.assertTrue(self.step.start())

    def test_paused_apex_and_slow_descent_are_not_landings(self):
        self.step = SingleStep()
        self.ready()
        for height in (.12, .16, .19, .19, .19, .18, .16, .15, .14, .13, .12, .11, .09, .09):
            self.assertEqual(self.observe(raised(height), 55), "climb")
        self.assertIsNone(self.step.rise)
        self.step.cancel("시간 만료")
        self.assertEqual(self.step.phase, "waiting")
        self.assertFalse(self.step.start())

    def test_peak_does_not_transfer_between_feet_or_swings(self):
        self.step = SingleStep()
        self.ready()
        for feet in (raised(.26), raised(.21), raised(.21), LEVEL,
                     raised(.14), raised(.14), raised(.22), raised(.16, True), raised(.16, True)):
            self.assertEqual(self.observe(feet, 60), "climb")
        self.assertIsNone(self.step.rise)

    def test_continuous_input_clears_prior_step(self):
        self.step = SingleStep()
        self.ready()
        self.observe(raised(.22))
        self.observe(raised(.16))
        self.assertEqual(self.observe(raised(.16), 55), "settle")
        self.observe(LEVEL)
        self.step.continuous()
        self.assertEqual(self.step.phase, "waiting")
        self.assertIsNone(self.step.level_since)
        self.assertIsNone(self.step.rise)
        self.assertIsNone(self.step.placement)
        self.assertIn("연속 전진", self.step.note)
        self.assertEqual(self.observe(LEVEL, 250, True), "waiting")
        self.assertFalse(self.step.start())
        self.assertEqual(self.observe(LEVEL, 201, True), "ready")

    def test_knee_lift_or_passing_swing_is_not_enough(self):
        self.ready()
        for feet in (((0., -.57), (0., -.75)), ((-.15, -.57), (.15, -.75)),
                     SPLIT, LEVEL, SPLIT[::-1], LEVEL):
            self.assertEqual(self.observe(feet, 55), "climb")
        self.step.cancel("시간 만료")
        self.assertEqual(self.observe(SPLIT, 1000, True), "waiting")
        self.assertFalse(self.step.start())

    def test_overshoot_loss_of_stance_and_no_advance(self):
        self.ready()
        self.observe(SPLIT)
        self.observe(SPLIT, 60)
        self.assertEqual(self.observe(SPLIT[::-1]), "waiting")
        self.assertIn("미확인", self.step.note)
        self.ready()
        self.observe(SPLIT)
        self.observe(SPLIT, 60)
        no_shift = (SPLIT[0], SPLIT[0])
        self.observe(no_shift)
        self.observe(no_shift, 900, True)
        self.assertIn("상승 미확인", self.step.note)
        self.assertEqual(self.observe(LEVEL, 5, False), "waiting")

    def test_wrong_environment_or_height_rejected_before_client(self):
        with patch.object(cli, "connect") as connect, redirect_stderr(io.StringIO()):
            for backend, target, args in (("cuda", "", ["nan"]), ("cuda", "", ["21"]),
                                          ("cuda", "", ["18", "--dry-run"]),
                                          ("cuda", "mujoco", ["18"]), ("", "", ["18"])):
                with patch.dict(cli.os.environ, G1_B0_BACKEND=backend, G1_TELEOP_TARGET=target), \
                        self.assertRaises(SystemExit):
                    cli.main(["--single-step"]+args)
            connect.assert_not_called()
