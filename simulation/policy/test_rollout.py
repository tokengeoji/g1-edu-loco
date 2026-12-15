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
        robot.camera = Mock()
        robot.camera.exposure_due.return_value = False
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

    def test_rejected_candidate_is_rolled_back_if_recorder_fails(self):
        robot = self.robot
        robot.data.qvel[0] = .99
        robot.data.qfrc_applied[0] = 100.
        robot.trace = Mock()
        robot.trace.policy_rows = {"inference_id": [0]}
        robot.trace_command = np.zeros(3)
        robot.trace.physics.finish.side_effect = OSError("unavailable recorder")
        with self.assertRaises(OSError):
            robot.step(np.array([.2]))
        self.assertAlmostEqual(robot.limit_stop_time, .002)
        self.assertEqual(robot.data.time, 0.)
        np.testing.assert_array_equal(robot.data.qpos, [.2])
        np.testing.assert_array_equal(robot.data.qvel, [.99])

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


class StairDepthTest(unittest.TestCase):
    def make_camera(self, wall_x, occluder=False):
        camera = rollout.HeadDepth({
            "pattern_cfg": {"width": 64, "height": 36, "focal_length": 1.0,
                            "horizontal_aperture": 1.9829685, "vertical_aperture": 1.1152440},
            "offset": {"pos": [0., 0., 0.], "rot": [1., 0., 0., 0.]},
            "min_distance": .1, "update_period": .02,
            "noise_pipeline": {"depth_normalization": {"depth_range": [0., 2.5]}},
        })
        # Column 32 crosses y=-0.00775 at x=.5 from the left eye. The ray
        # to the same wall point from the right eye crosses y=-0.033 there.
        block = '<geom type="box" pos=".5 -.033 0" size=".002 .003 .15"/>' if occluder else ""
        model = mujoco.MjModel.from_xml_string(f"""
            <mujoco><worldbody><body name="torso"><freejoint/>
              <geom type="sphere" size=".01"/></body>
              <geom type="box" pos="{wall_x + .01} 0 0" size=".01 6 6"/>{block}
            </worldbody></mujoco>""")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        return camera, model, data

    def test_stereo_overlap_quantization_and_vga_field(self):
        camera, model, data = self.make_camera(1.0134)
        camera.capture(model, data, 1)
        self.assertAlmostEqual(camera.last_axial_m[18, 32], 1.013)
        self.assertTrue(np.isnan(camera.last_axial_m[18, 0]))
        camera, model, data = self.make_camera(1.0134, occluder=True)
        camera.capture(model, data, 1)
        self.assertTrue(np.isnan(camera.last_axial_m[18, 32]))

    def test_axial_window_and_separate_encoder_saturation(self):
        for wall in [.29, 3.001]:
            camera, model, data = self.make_camera(wall)
            inputs = camera.capture(model, data, 1)
            self.assertTrue(np.isnan(camera.last_axial_m).all())
            np.testing.assert_array_equal(inputs, np.ones((18, 32), np.float32))
        camera, model, data = self.make_camera(2.9)
        inputs = camera.capture(model, data, 1)
        self.assertAlmostEqual(float(camera.last_axial_m[18, 32]), 2.9, places=5)
        self.assertEqual(inputs[9, 16], 1.)

    def test_slanted_ray_hits_wide_tread_near_its_front(self):
        camera, _, _ = self.make_camera(1.)
        model = mujoco.MjModel.from_xml_string("""
            <mujoco><worldbody><body name="torso" pos="0 0 1" euler="0 45 0">
              <freejoint/><geom type="sphere" size=".01"/></body>
              <geom name="tread" type="box" pos="1 0 .05" size=".2 .65 .05"/>
            </worldbody></mujoco>""")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        torso = model.body("torso").id
        row, col = 18, 32
        index = row * camera.shape[1] + col
        optical = camera.directions[index]
        direction = data.xmat[torso].reshape(3, 3) @ optical
        distance = (.1 - data.xpos[torso, 2]) / direction[2]
        point = data.xpos[torso] + distance * direction
        self.assertTrue(.8 < point[0] < 1.0 and abs(point[1]) < .65)
        camera.capture(model, data, torso)
        self.assertEqual(camera.geomids[index], model.geom("tread").id)
        self.assertAlmostEqual(camera.last_axial_m[row, col], round(distance * optical[0], 3))

    def test_30hz_exposures_are_held_for_50hz_inference(self):
        camera, model, data = self.make_camera(1.)
        actual = []
        for tick in range(61):
            data.time = tick * .002
            camera.update(model, data, 1)
            if tick % 10 == 0:
                camera.capture(model, data, 1)
                actual.append(camera.last_inference_time_s)
        np.testing.assert_allclose(actual, [0., 0., .034, .034, .068, .1, .1])
        self.assertEqual(camera.report()["frames_captured"], 4)
        self.assertEqual(camera.report()["inferences_reusing_previous_exposure"], 3)
