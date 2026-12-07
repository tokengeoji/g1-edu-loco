# Author: Codex (IIC)
"""Check the field-mode adapter with local MuJoCo physics and recorded native state names."""

import queue
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import Mock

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
