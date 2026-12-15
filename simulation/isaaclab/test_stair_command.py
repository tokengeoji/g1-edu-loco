# Author: Codex (IIC)
"""Check that operator clocks and paired distance probes do not reveal scene state."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from simulation.isaaclab.stair_command import OPERATOR_CLOCK_PROTOCOL, operator_clock_command, verify_archived_commands
from simulation.isaaclab.stair_course import Course, CourseTracker
from simulation.isaaclab.stair_safe_step_eval import trial_grid


class OperatorTests(unittest.TestCase):
    def test_external_script_is_independent_of_pose_arrival_and_seed(self):
        with patch.dict(os.environ, G1_STAIR_COMMAND_PROTOCOL=OPERATOR_CLOCK_PROTOCOL):
            for kind in ("up", "down", "continuous"):
                course = Course(kind, .2)
                tracker = CourseTracker(course, 35., ((0,1), (2,3)))
                for tick, speed in ((0,0.), (499,0.), (500,.5), (2949,.5), (2950,0.), (3949,0.),
                                    (3950,.5), (6149,.5), (6150,0.), (12000,0.)):
                    tracker.tick = tick
                    for arrived in (None, 1.):
                        tracker.landing_first_reached_s = arrived
                        self.assertEqual(tracker.velocity_command(None), [speed,0.,0.])
                        self.assertEqual(course.velocity_command(None,accepted_tick=tick), [speed,0.,0.])
        with self.assertRaises(ValueError):
            operator_clock_command(-1)

    def test_frozen_speed_arm_changes_only_the_initial_forward_window(self):
        from simulation.isaaclab.stair_approach_speed import FirstBurstTracker, configure_courses

        with patch.dict(os.environ, G1_STAIR_COMMAND_PROTOCOL=OPERATOR_CLOCK_PROTOCOL):
            for speed in (.25, .35, .50):
                course = Course("up", .20, safe_finish=True)
                configure_courses([course], speed)
                tracker = FirstBurstTracker(course, 35., ((0, 1), (2, 3)))
                for tick in range(12001):
                    tracker.tick = tick
                    expected = operator_clock_command(tick)
                    if 500 <= tick < 2950:
                        expected[0] = speed
                    for arrived in (None, 1.):
                        tracker.landing_first_reached_s = arrived
                        self.assertEqual(tracker.velocity_command(None), expected)
                self.assertEqual(course.metadata()["speed_m_s"], speed)
                self.assertIn("first-burst", course.metadata()["command_protocol"])

    def test_every_route_allows_the_common_command_to_land(self):
        for block in ("nominal0","nominal1","heldout10","heldout20","distance20"):
            for row in trial_grid(block):
                route = Course(row["course"], row["rise_m"], going_m=row["going_m"], approach_m=row["first_riser_x_m"])
                distance = 4.65 if row["course"] == "continuous" else 2.45
                x = distance + row["reset_delta"]["x_m"]
                self.assertLessEqual(route.truth["finish_x_m"], x)
                self.assertLessEqual(x, route.truth["landing_end_x_m"])

    def test_distance_probe_crosses_only_distance_and_depth(self):
        rows = trial_grid("distance20")
        self.assertEqual(len(rows), 48)
        for kind in ("up", "down", "continuous"):
            for seed in {r["seed"] for r in rows}:
                pair = [r for r in rows if r["course"] == kind and r["seed"] == seed]
                self.assertEqual({r["reset_delta"]["x_m"] for r in pair}, {pair[0]["reset_delta"]["x_m"]})
                self.assertEqual({r["friction"] for r in pair},{(1.,1.)})
                self.assertEqual({r["delay_exposures"] for r in pair},{0})
                self.assertEqual({r["first_riser_x_m"] for r in pair},{.59,1.11})
                self.assertEqual({r["mode"] for r in pair},{"normal","sham","swapped","masked"})

    def test_verifier_detects_early_stop_in_archived_commands(self):
        ticks = np.arange(0, 6500, 10)
        command = np.array([operator_clock_command(tick) for tick in ticks])
        lane = dict(slot=0, policy_steps=len(ticks), course_geometry=dict(command_protocol=OPERATOR_CLOCK_PROTOCOL))
        receipt = dict(physics_dt_s=.002, lanes=[lane])
        with TemporaryDirectory() as folder:
            file = Path(folder)/"episodes.npz"
            def save():
                np.savez(file, action_episode_tick=ticks, action_slot=np.zeros_like(ticks), action_command=command)
            save()
            verify_archived_commands(file, receipt, OPERATOR_CLOCK_PROTOCOL)
            command[290, 0] = 0.
            save()
            with self.assertRaisesRegex(ValueError, "unexpected command cue"):
                verify_archived_commands(file, receipt, OPERATOR_CLOCK_PROTOCOL)
