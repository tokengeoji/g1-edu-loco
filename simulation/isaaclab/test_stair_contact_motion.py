import math
import unittest
from unittest.mock import Mock, patch

import numpy as np

from simulation.isaaclab.stair_contact_motion import LEGACY, MATERIAL, POST, RULE_IDS, ContactMotion
from simulation.isaaclab.stair_contacts import enable_cpu_contact_reports
from simulation.isaaclab.stair_slip import DT, LoadedFootSlip, slip_criteria
from simulation.isaaclab.stair_slip_replay import replay_loads


class ContactMotionTests(unittest.TestCase):
    def test_direct_tensor_views_enable_cpu_reports_only(self):
        cpu = Mock(device="cpu")
        enable_cpu_contact_reports(cpu)
        cpu.carb_settings.set_bool.assert_called_once_with("/physics/disableContactProcessing", False)
        gpu = Mock(device="cuda:0")
        enable_cpu_contact_reports(gpu)
        gpu.carb_settings.set_bool.assert_not_called()

    def test_rolling_about_a_fixed_sole_point_and_symmetric_translation(self):
        angle = .018
        fixed = np.array([[.08, 53.64, .05]])
        p0 = np.array([[0., 53.64, .13, 1., 0., 0., 0.]])
        relative = p0[0, :3] - fixed[0]
        cs, sn = math.cos(angle), math.sin(angle)
        ry = np.array([[cs, 0., sn], [0., 1., 0.], [-sn, 0., cs]])
        p1 = np.r_[fixed[0] + ry @ relative, math.cos(angle/2), 0., math.sin(angle/2), 0.][None]
        zeros = np.zeros((1, 6))
        for slide in (0., -.006, .006):
            shifted = p1.copy()
            shifted[0, 0] += slide
            point = fixed + [[slide, 0., 0.]]
            for sign in (1, -1):
                shifted[:, 3:] *= sign
                motion = ContactMotion(MATERIAL, p0, shifted, zeros, zeros, DT)
                self.assertAlmostEqual(motion.tangent_speeds(0, point, np.array([[0., 0., 1.]]))[0],
                                       abs(slide) / DT, places=10)

    def test_impact_uses_same_tick_and_uses_normal_projection(self):
        old_pose = np.array([[0., 0., .001, 1., 0., 0., 0.]])
        pose = old_pose.copy()
        pose[0, 2] = 0.
        previous = np.array([[3., 0., -4., 0., 0., 0.]])
        current = np.zeros((1, 6))
        for method, expected in ((LEGACY, 3.), (POST, 0.), (MATERIAL, 0.)):
            motion = ContactMotion(method, old_pose, pose, previous, current, DT)
            speed = motion.tangent_speeds(0, np.zeros((1,3)), np.array([[0., 0., 1.]]))
            self.assertEqual(float(speed[0]), expected)

    def test_offline_replay_uses_stored_method_independent_of_current_env(self):
        records = np.zeros((10, 2, 1, 3))
        records[:, :, :, :2] = 100.
        with patch.dict("os.environ", {"G1_STAIR_SLIP_ESTIMATOR": MATERIAL}):
            self.assertEqual(slip_criteria()["rule_id"], RULE_IDS[MATERIAL])
            self.assertEqual(LoadedFootSlip().report()["slip_rule_id"], RULE_IDS[MATERIAL])
            for method in (LEGACY, MATERIAL, POST):
                old = replay_loads(np.arange(1, 11), records, 35., 10, method)
                self.assertEqual(old["slip_rule_id"], RULE_IDS[method])
