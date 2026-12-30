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
