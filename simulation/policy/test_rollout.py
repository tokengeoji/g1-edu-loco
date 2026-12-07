# Author: Codex (IIC)
"""Check the coordinate frame of the stair policy's torso observations."""
import unittest
from unittest.mock import Mock, patch

import mujoco
import numpy as np

from simulation.policy import rollout


class TorsoObservationTest(unittest.TestCase):
    def test_gyro_uses_torso_axes_when_principal_inertia_axes_are_rotated(self):
        robot = rollout.VirtualG1.__new__(rollout.VirtualG1)
        robot.model = mujoco.MjModel.from_xml_string("""
            <mujoco><worldbody><body><freejoint/>
              <inertial pos="0 0 0" quat="0.7071 0 0 0.7071" mass="1" diaginertia=".1 .2 .25"/>
              <body><joint/><geom type="sphere" size=".01"/></body>
            </body></worldbody></mujoco>""")
        robot.data = mujoco.MjData(robot.model)
        robot.torso = 1
        robot.qidx, robot.vidx = [7], [6]
        robot.camera = Mock()
        robot.default, robot.action_scale = np.zeros(1), np.ones(1)
        rates = np.array([0.4, 0.7, 1.1])
        robot.data.qvel[3:6] = rates
        mujoco.mj_forward(robot.model, robot.data)

        policy = Mock()
        policy.action.return_value = np.zeros(1)
        with patch.object(rollout, "SIGNS", np.ones(1)):
            robot.observe(policy, np.zeros(3))
        gyro, gravity = policy.action.call_args.args[:2]
        np.testing.assert_allclose(gyro, rates)
        np.testing.assert_allclose(gravity, [0., 0., -1.])
