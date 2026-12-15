# Author: Codex
"""Exercise model switching, camera mounts and the direct-command watchdog with pinned assets."""

import unittest

import numpy as np

from simulation.mujoco.terrain_depth import CAMERA
from simulation.session.world import World


class WorldTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = World()

    def test_walk_keeps_course_and_watchdog_across_clients(self):
        world = self.world
        world.set_scene("stairs", steps=2, step_height=0.11)
        world.set_mode("walk")
        self.assertEqual(world.truth["step_count"], 2)
        self.assertAlmostEqual(world.model.geom("iic_tread_2").pos[2] * 2, .22)
        self.assertGreaterEqual(world.model.camera(CAMERA).id, 0)
        now = [3.0]
        world.controller.clock = world.controller.client.clock = lambda: now[0]
        self.assertEqual(world.key("8")["pending_key"], "8")
        self.assertEqual(world.key("\r")["fsm_id"], 501)
        world.move(.3, 0, 0)
        for _ in range(10):
            world.step()
        existing = world.model
        self.assertGreater(world.set_mode("walk")["sim_time_s"], 0)
        self.assertIs(world.model, existing)
        now[0] += 1.1
        self.assertEqual(world.status()["command"], [0, 0, 0])
        self.assertEqual(world.key("J")["command"], [0, .1, 0])
        self.assertEqual(world.pause()["command"], [0, 0, 0])
        with self.assertRaises(ValueError):
            world.move(.1, 0, 0)
        self.assertEqual(world.resume()["command"], [0, 0, 0])
        world.move(.2, 0, 0)
        self.assertFalse(world.stop()["paused"])
        self.assertEqual(world.status()["command"], [0, 0, 0])
        self.assertEqual(len(world.health()["joints"]), 12)

    def test_confirmed_fsm_modes_and_attach_do_not_reset_the_walking_model(self):
        world = self.world
        world.set_scene("flat")
        world.set_mode("walk")
        original = world.model
        self.assertEqual(world.key("f")["fsm_id"], 502)
        self.assertEqual(world.key("i")["key_outcome"], "blocked")
        for key, expected in (("8", 501), ("2", 802), ("1", 4), ("b", 502)):
            with self.subTest(key=key):
                previous = world.fsm_id
                if previous in (4, 502):
                    with self.assertRaises(ValueError):
                        world.move(.1, 0, 0)
                else:
                    world.move(.1, 0, 0)
                self.assertEqual(world.key(key)["fsm_id"], previous)
                self.assertEqual(world.key("\r")["key_outcome"], "confirmed")
                self.assertEqual(world.fsm_id, expected)
        self.assertIs(original, world.model)
        world.key("7")
        self.assertEqual(world.key("\r")["key_outcome"], "unsupported")
        self.assertEqual(world.fsm_id, 502)
        world.key("8")
        world.key("\r")
        world.set_idle_controller("policy")
        world.key("4")
        self.assertEqual(world.key("\r")["key_outcome"], "confirmed")
        self.assertEqual(world.idle_controller, "stand")

    def test_field_mode_readback_and_stationary_run_commands(self):
        world = World()
        for mode, fsm in (("2", 802), ("8", 501), ("2", 802)):
            world.key(mode)
            self.assertEqual(world.key("\r")["fsm_id"], fsm)
            world.key("v")
            reply = world.key("\r")
            self.assertEqual(reply["fsm_id"], fsm)
            self.assertIn("500 진입 미확인", reply["message"])
            self.assertEqual(world.key("i")["key_outcome"], "blocked")
            world.key(mode)
            world.key("\r")
            start = world.data.qpos[:2].copy()
            for key, direction in (("i", 1), (",", -1)):
                response = world.key(key)
                self.assertEqual(response["key_outcome"], "accepted")
                self.assertEqual(response["command"], [direction * .3, 0, 0])
                world.step()
                expected = [direction * .3, 0, 0] if fsm == 501 else [0, 0, 0]
                self.assertEqual(world.status()["applied_command"], expected)
                world.key("k")
            if fsm == 802:
                world.move(.3, 0, 0)
                for _ in range(10):
                    world.step()
                self.assertEqual(world.status()["applied_command"], [0, 0, 0])
                self.assertLess(np.linalg.norm(world.data.qpos[:2] - start), .01)
            world.stop()

    def test_contact_standing_and_release_have_no_pose_reset(self):
        world = World()
        self.assertEqual(world.fsm_id, 502)
        self.assertEqual(world.truth["terrain"], "flat")
        self.assertFalse(world.status()["pose_constrained"])
        now = [5.]
        world.controller.clock = world.controller.client.clock = lambda: now[0]

        def ticks(count, moving=False):
            for i in range(count):
                if moving and i % 10 == 0:
                    world.key("i")
                world.step()
                now[0] += .02

        pelvis = world.data.qpos[:2].copy()
        initial_time = world.data.time
        ticks(250)
        self.assertAlmostEqual(world.data.time - initial_time, 5.)
        self.assertLess(np.linalg.norm(world.data.qpos[:2] - pelvis), .005)
        self.assertTrue(world.standing_hold)
        self.assertGreater(np.linalg.norm(world.data.ctrl), 0)
        epoch = world.pose_epoch
        world.key("8")
        world.key("\r")
        ticks(130, moving=True)
        self.assertGreater(world.data.qpos[0] - pelvis[0], .30)
        moving_pose = world.data.qpos.copy()
        world.key("k")
        np.testing.assert_array_equal(world.data.qpos, moving_pose)
        ticks(175)
        self.assertTrue(world.standing_hold)
        self.assertIsNone(world.outcome)
        after = world.data.qpos[:2].copy()
        ticks(100)
        self.assertLess(np.linalg.norm(world.data.qpos[:2] - after), .01)
        self.assertEqual(world.pose_epoch, epoch)
        world.set_idle_controller("policy")
        ticks(1)
        self.assertFalse(world.standing_hold)
        self.assertEqual(world.status()["controller_backend"], "unitree_rl_gym_12dof")

    def test_policy_runs_on_selected_ramp_and_switches_back(self):
        world = self.world
        world.set_scene("ramp", slope_deg=8)
        world.set_mode("policy")
        self.assertTrue(world.paused)
        self.assertAlmostEqual(world.truth["angle_deg"], 8)
        self.assertGreaterEqual(world.model.camera(CAMERA).id, 0)
        world.step()
        self.assertEqual(world.data.time, 0)
        world.resume()
        world.step()
        self.assertAlmostEqual(world.data.time, .02)
        self.assertEqual(world.depth.shape, (18, 32))
        world.set_mode("scene")
        self.assertEqual(world.data.time, 0)
        self.assertEqual(world.truth["terrain"], "ramp")
        self.assertEqual(len(world.health()["joints"]), 29)

    def test_reject_invalid_commands_before_changing_world(self):
        world = self.world
        world.set_scene("flat")
        original = world.model
        for terrain, options in (("stairs", {"steps": True}), ("stairs", {"steps": 10**10}),
                                 ("ramp", {"slope_deg": float("nan")}), ("flat", {"step_depth": .3})):
            with self.subTest(terrain=terrain, options=options), self.assertRaises(ValueError):
                world.set_scene(terrain, **options)
        self.assertIs(original, world.model)
        with self.assertRaises(ValueError):
            world.move(.1, 0, 0)
        world.set_mode("walk")
        for vx in (True, "1.0", float("inf"), 11):
            with self.subTest(vx=vx), self.assertRaises(ValueError):
                world.move(vx, 0, 0)
        self.assertEqual(world.status()["command"], [0, 0, 0])
