# Author: Codex (IIC)
"""Regression checks for conservative G1 bounds and strict state acceptance."""
from pathlib import Path
import unittest

import mujoco
import numpy as np

from simulation.mujoco.g1_hardware import G1JointLimits, G1LimitAudit


class HardwareLimitsTest(unittest.TestCase):
    def test_intersection_uses_motor_names_in_any_policy_order(self):
        source = Path("/opt/unitree_mujoco/unitree_robots/g1/g1_29dof.xml")
        if not source.exists():
            source = Path(__file__).resolve().parents[1] / "vendor/unitree_mujoco/unitree_robots/g1/g1_29dof.xml"
        model = mujoco.MjModel.from_xml_path(str(source))
        names = [model.joint(j).name for j in reversed(model.actuator_trnid[:, 0])]
        j = model.joint("right_elbow_joint").id
        model.jnt_range[j, 1] = 1.0
        limits = G1JointLimits.from_model(model, names)
        for side in ("left", "right"):
            i = names.index(f"{side}_knee_joint")
            self.assertEqual(limits.lower[i], 0)
            self.assertEqual(limits.upper[i], np.deg2rad(165))
            self.assertEqual(limits.effort[i], 120)
            self.assertEqual(limits.velocity[i], 20)
            self.assertEqual(limits.velocity[names.index(f"{side}_hip_roll_joint")], 20)
        self.assertEqual(limits.upper[names.index("right_elbow_joint")], 1.0)
        self.assertEqual(model.actuator("left_knee").ctrlrange[1], 120)

    def test_boundary_is_closed_and_first_representable_excess_fails(self):
        limit = G1JointLimits(*(np.array([n], dtype=float) for n in (-1, 1, 2, 3)))
        for field, value in enumerate((1., 2., 3.)):
            sample = [np.array([v]) for v in (1., 2., -3.)]
            audit = G1LimitAudit(["joint"])
            self.assertTrue(audit.observe(limit, *sample))
            sample[field][0] = -np.nextafter(value, np.inf)
            self.assertFalse(audit.observe(limit, *sample))
            self.assertFalse(audit.report()["state_within_limits"])
        audit = G1LimitAudit(["joint"])
        self.assertFalse(audit.observe(limit, np.array([np.nan]), np.zeros(1), np.zeros(1)))
        self.assertIsNone(audit.report()["position_rad"]["max_excess"])
        np.testing.assert_array_equal(limit.limit_effort([2.], np.array([2.])), [0.])
        np.testing.assert_array_equal(limit.limit_effort([-2.], np.array([2.])), [-2.])


if __name__ == "__main__":
    unittest.main()
