# Author: Codex (IIC)
"""Check the coordinate frame of the stair policy's torso observations."""
import unittest
from unittest.mock import Mock, patch

import mujoco
import numpy as np

from simulation.policy import rollout
from simulation.policy.interactive_view import PolicyView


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


class HardwareBoundedStepTest(unittest.TestCase):
    def setUp(self):
        robot = rollout.VirtualG1.__new__(rollout.VirtualG1)
        robot.model = mujoco.MjModel.from_xml_string("""
            <mujoco><option timestep="0.002" gravity="0 0 0"/>
            <worldbody><body><joint name="hinge" type="hinge"/>
            <geom type="sphere" size=".2" mass="1"/></body></worldbody>
            <actuator><motor joint="hinge" ctrlrange="-.03 .04"/></actuator></mujoco>""")
        robot.data = mujoco.MjData(robot.model)
        robot.data.qpos[0] = .2
        mujoco.mj_forward(robot.model, robot.data)
        robot.qidx, robot.vidx, robot.motor = [0], [0], [0]
        robot.previous_target = robot.data.qpos.copy()
        robot.kp, robot.kd = np.array([100.]), np.array([0.])
        robot.limits = rollout.G1JointLimits(lower=np.array([-1.]), upper=np.array([1.]),
                                             velocity=np.array([1.]), effort=np.array([3.]))
        robot.ctrl_lower, robot.ctrl_upper = robot.model.actuator_ctrlrange.T
        robot.audit = rollout.G1LimitAudit(["hinge"])
        robot.command_clips = {"position_joint_updates": 0, "target_rate_joint_updates": 0,
                               "torque_joint_substeps": 0}
        robot.limit_stop_time = None
        robot.checkpoint = rollout.G1StepCheckpoint(robot.model)
        self.robot = robot

    def test_clips_target_and_limits_each_substep_to_motor_ctrlrange(self):
        robot = self.robot
        self.assertTrue(robot.step(np.array([3.])))
        np.testing.assert_allclose(robot.previous_target, [.22])
        np.testing.assert_allclose(robot.data.ctrl, [.04])
        self.assertEqual(robot.command_clips, {"position_joint_updates": 1, "target_rate_joint_updates": 1,
                                               "torque_joint_substeps": 10})

    def test_rejects_first_speed_violation_and_retains_previous_state(self):
        robot = self.robot
        robot.data.qvel[0] = .99
        robot.data.qfrc_applied[0] = 100.
        self.assertFalse(robot.step(np.array([.2])))
        self.assertAlmostEqual(robot.limit_stop_time, .002)
        self.assertEqual(robot.data.time, 0.)
        np.testing.assert_array_equal(robot.data.qpos, [.2])
        np.testing.assert_array_equal(robot.data.qvel, [.99])
        self.assertFalse(robot.step(np.array([0.])))
        self.assertEqual(robot.data.time, 0.)
        report = robot.audit.report()
        self.assertFalse(report["state_within_limits"])
        self.assertEqual(report["velocity_rad_s"]["joint"], "hinge")

    def test_nonfinite_pd_effort_is_never_written_to_controls(self):
        robot = self.robot
        robot.kp[:] = np.nan
        with self.assertRaises(ValueError):
            robot.step(np.array([.22]))
        np.testing.assert_array_equal(robot.data.ctrl, [0.])
        self.assertEqual(robot.data.time, 0.)

    def test_viewer_edits_do_not_reach_controller_state_or_model(self):
        robot = self.robot
        robot.truth = {}
        with patch("mujoco.viewer.launch_passive") as launch, PolicyView(robot, False) as view:
            gui_model, gui_data = launch.call_args.args
            gui_model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_LIMIT
            gui_data.qpos[:] = 9
            gui_data.qvel[:] = 80
            gui_data.ctrl[:] = 42
            gui_data.xfrc_applied[:] = 10
            view.draw("PAUSED")
            self.assertEqual(robot.model.opt.disableflags, 0)
            np.testing.assert_array_equal(robot.data.qpos, [.2])
            np.testing.assert_array_equal(robot.data.qvel, [0.])
            np.testing.assert_array_equal(robot.data.ctrl, [0.])
            self.assertFalse(robot.data.xfrc_applied.any())
            np.testing.assert_array_equal(gui_data.qpos, robot.data.qpos)
