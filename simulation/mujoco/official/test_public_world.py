# Author: Codex (IIC)
"""Check the field-mode adapter with local MuJoCo physics and recorded native state names."""

import queue
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from public_world import PublicWorld


class FieldReplayTest(unittest.TestCase):
    def test_velocity_standby_and_unconfirmed_walk(self):
        # Isolate the SDK adapter from the g1_ctrl process and its DDS transport.
        world = PublicWorld.__new__(PublicWorld)
        world.model = mujoco.MjModel.from_xml_string("""
            <mujoco><worldbody><body name="pelvis" pos="0 0 1"><freejoint/>
            <geom type="sphere" size=".1"/></body></worldbody></mujoco>""")
        world.data = mujoco.MjData(world.model)
        world.pelvis = world.model.body("pelvis").id
        world.period = world.model.opt.timestep
        world.q = world.v = world.motors = np.array([], dtype=int)
        world.quat, world.gyro, world.acc = world.data.qpos[3:7], np.zeros(3), np.zeros(3)
        world.limits = np.array([[-1., 1.]] * 3)
        world.last_motor = None
        world.rejected_time_s = None
        world.limit_audit = Mock()
        world.limit_audit.observe.return_value = True
        world.limit_audit.report.return_value = {"state_within_limits": True}
        world.checkpoint = Mock()
        world.joint_limits = Mock()
        world.joint_limits.velocity = np.empty(0)
        world.joint_limits.limit_position_commands.side_effect = lambda q, previous, dt: q
        world.joint_limits.limit_effort.side_effect = lambda tau, dq: tau
        world.applied_q = np.empty(0)
        world.bridge = Mock()
        world.bridge.read.return_value = None
        world.process = Mock()
        world.process.poll.return_value = None
        world.transitions = queue.SimpleQueue()
        world.buttons = world.mode_button = 0
        world.command = np.zeros(3)
        world.entered = time.monotonic()
        world.stand_duration = 3.
        world.transition_deadline = None
        world.native_state, world.target, world.stand_id = "Velocity", 501, 4
        world.startup_support = False
        mujoco.mj_forward(world.model, world.data)

        world.move([.3, 0, 0])
        world.step()
        self.assertEqual(world.bridge.publish.call_args.args[-3:], (.3, 0., 0.))
        world.set_fsm(500)
        self.assertEqual(world.fsm_id, 501)
        self.assertEqual(world.target, 501)

        world.data.qvel[0] = .3
        pose = world.data.qpos.copy()
        world.set_fsm(802)
        self.assertTrue(world.startup_support)
        self.assertFalse(world.data.qvel.any())
        world.transitions.put("Passive")
        world.step()
        world.transitions.put("FixStand")
        world.step()
        self.assertEqual(world.fsm_id, 802)
        for speed in (.3, -.3, 0.):
            world.move([speed, 0, 0])
            world.step()
            self.assertEqual(world.status()["command"], [speed, 0., 0.])
            self.assertEqual(world.status()["limited_command_target"], [0., 0., 0.])
            self.assertEqual(world.bridge.publish.call_args.args[-3:], (0., 0., 0.))
            np.testing.assert_array_equal(world.data.qpos, pose)
        world.set_fsm(500)
        self.assertEqual(world.fsm_id, 802)
        world.set_fsm(501)
        self.assertEqual(world.fsm_id, 802)
        world.transitions.put("Velocity")
        world.step()
        self.assertEqual(world.fsm_id, 501)
        # Release support only when the native controller supplies motor gains.
        self.assertTrue(world.startup_support)
        world.entered -= 1
        world.bridge.read.return_value = (0., 0., 1., 0., 0.)
        world.step()
        self.assertFalse(world.startup_support)
        world.move([-.3, 0, 0])
        world.step()
        self.assertEqual(world.bridge.publish.call_args.args[-3:], (-.3, 0., 0.))
        world.move([0, 0, 0])
        world.step()
        self.assertEqual(world.bridge.publish.call_args.args[-3:], (0., 0., 0.))


INSTALLED_SCENE = Path("/opt/unitree_mujoco/unitree_robots/g1/scene_29dof.xml")


class GuardedViewerTest(unittest.TestCase):
    def test_viewer_command_uses_the_checked_simulation(self):
        import g1_walk

        scene = Path("edited-29dof.xml")
        args = ["g1-sim", "viewer", "--scene", str(scene)]
        with patch.object(sys, "argv", args), patch.object(g1_walk, "serve") as serve:
            g1_walk.main()
        serve.assert_called_once_with(scene, False, "custom")


@unittest.skipUnless(INSTALLED_SCENE.is_file(), "requires installed G1 EDU simulation assets")
class PublicMotorLimitsTest(unittest.TestCase):
    def setUp(self):
        # Exercise the real 29 motors and MJCF contacts, substituting only DDS
        # and the external native controller (whose commands we generate below).
        dds = patch("public_world.PublicDDS")
        start = patch.object(PublicWorld, "_start_controller")
        dds.start()
        start.start()
        self.addCleanup(dds.stop)
        self.addCleanup(start.stop)
        self.world = PublicWorld(INSTALLED_SCENE)
        self.addCleanup(self.world.close)
        self.world._update_state = Mock()
        self.world.bridge.read.return_value = None
        self.world.native_state = "FixStand"

    def test_held_packet_slews_each_tick_and_effort_is_limited(self):
        w = self.world
        i = 12  # waist yaw
        q0 = w.applied_q.copy()
        q = q0.copy()
        q[i] = 1e4
        zero = np.zeros_like(q)
        w.bridge.read.return_value = q, zero, np.ones_like(q), zero, np.full_like(q, 1e4)
        for step in range(1, 11):
            w.step()
            expected = min(q0[i] + step * w.period * w.joint_limits.velocity[i], w.joint_limits.upper[i])
            self.assertAlmostEqual(w.applied_q[i], expected)
            self.assertTrue(np.all(np.abs(w.data.ctrl[w.motors]) <= w.joint_limits.effort))
        status = w.status()
        self.assertEqual(status["waist_requested_target_rad"][0], 1e4)
        self.assertAlmostEqual(status["waist_target_rad"][0], w.applied_q[i])
        self.assertFalse(status["hardware_limits"]["fault_latched"])

        # Passive damping owns velocity, not the position target in that packet.
        w.bridge.read.return_value = q, np.full_like(q, 1e4), zero, np.full_like(q, .01), zero
        w.native_state, w.target = "Passive", 1
        w.step()
        self.assertEqual(w.status()["waist_target_rad"], [None, None, None])
        np.testing.assert_allclose(w.data.ctrl[w.motors], .01 * w.joint_limits.velocity)

    def test_overshoot_rolls_back_and_latches_until_reset(self):
        w = self.world
        w.startup_support = False
        i = 12
        w.data.qpos[w.q[i]] = w.joint_limits.upper[i] - 1e-5
        w.data.qvel[w.v[i]] = 1.
        mujoco.mj_forward(w.model, w.data)
        last_q, last_v = w.data.qpos.copy(), w.data.qvel.copy()
        elapsed = w.data.time
        w.step()
        fault = w.status()["hardware_limits"]
        self.assertTrue(fault["fault_latched"])
        self.assertGreater(fault["rejected_time_s"], elapsed)
        self.assertGreater(fault["position_rad"]["max_excess"], 0)
        np.testing.assert_array_equal(w.data.qpos, last_q)
        np.testing.assert_array_equal(w.data.qvel, last_v)
        self.assertEqual(w.data.time, elapsed)
        self.assertFalse(w.data.ctrl.any())
        with self.assertRaisesRegex(ValueError, "g1-sim reset"):
            w.set_fsm(501)
        with self.assertRaisesRegex(ValueError, "g1-sim reset"):
            w.move([.1, 0, 0])
        w.step()
        self.assertEqual(w.data.time, elapsed)
        w.reset()
        self.assertFalse(w.status()["hardware_limits"]["fault_latched"])
        self.assertTrue(w.status()["hardware_limits"]["state_within_limits"])
