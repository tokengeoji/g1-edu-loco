# Author: Codex (IIC)
"""Geometry and scoring regression fixtures. Positions set by tests are not policy rollouts."""
import unittest

import mujoco
import numpy as np

from simulation.mujoco.terrain_scene import add_terrain, continuous_height_at
from simulation.policy.descent import ContinuousProgress


class ContinuousCourseTest(unittest.TestCase):
    def setUp(self):
        spec = mujoco.MjSpec()
        self.course = add_terrain(spec, "stairs_up_down", step_height=.05, step_depth=.35, steps=4)
        for name in ("left", "right", "torso"):
            body = spec.worldbody.add_body(name=name, pos=[0., 0., .8])
            body.add_freejoint()
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[.02, 0, 0], mass=1.)
        self.model = spec.compile()
        self.model.opt.timestep = .002
        self.data = mujoco.MjData(self.model)
        self.monitor = ContinuousProgress(self.model, self.course, [1, 2], 3)
        mujoco.mj_forward(self.model, self.data)

    def test_optical_height_and_fall_reference_share_the_physical_boxes(self):
        samples = [(.2, "iic_approach", 0.), (2.9, "iic_upper_platform", .20),
                   (4.85, "iic_landing", 0.), (5.8, "iic_floor", -.02)]
        for k in range(4):
            samples.extend([(.85 + (.5 + k) * .35, f"iic_tread_{k+1}", (k+1)*.05),
                            (3.25 + (.5 + k) * .35, f"iic_down_tread_{k+1}", (3-k)*.05)])
        for x, name, z in samples:
            for y, expected, expected_z in ((0., name, z), (.67, "iic_floor", -.02)):
                geom = np.full(1, -1, dtype=np.int32)
                distance = mujoco.mj_ray(self.model, self.data, np.array([x, y, 2.]), np.array([0., 0., -1.]),
                                         None, 1, -1, geom)
                self.assertEqual(self.model.geom(geom[0]).name, expected)
                self.assertAlmostEqual(2. - distance, expected_z)
                self.assertAlmostEqual(float(continuous_height_at(self.course, x, y)), expected_z)

    def solver_intervals(self, sides, x, z, count, torso_x=None):
        # Seat small test masses on chosen surfaces for known, positive solver-load intervals.
        for _ in range(count):
            for i in range(2):
                self.data.qpos[7*i:7*i+3] = [x, .12 * (2*i - 1), z + (.0199 if i in sides else .45)]
            self.data.qpos[14:17] = [torso_x if torso_x is not None else x, 0., z + .8]
            self.data.qvel[:] = 0.
            mujoco.mj_forward(self.model, self.data)
            mujoco.mj_step(self.model, self.data)
            self.monitor.observe(self.model, self.data)

    def test_continuous_order_and_strict_lower_hold(self):
        for k in range(4):
            self.solver_intervals([k % 2], .85 + (.5+k)*.35, (k+1)*.05, 20)
        self.assertEqual(self.monitor.ascent.ordered_levels, 4)
        self.assertIsNone(self.monitor.upper_support_s)
        self.solver_intervals([1], 2.7, .20, 19)
        self.assertIsNone(self.monitor.upper_support_s)
        self.solver_intervals([1], 2.7, .20, 1)
        self.assertIsNotNone(self.monitor.upper_support_s)
        self.assertIsNone(self.monitor.upper_crossed_s)
        for k in range(4):
            self.solver_intervals([(1+k) % 2], 3.25 + (.5+k)*.35, (3-k)*.05, 20)
        self.assertIsNotNone(self.monitor.upper_crossed_s)
        self.assertEqual(self.monitor.descent.ordered_levels, 4)
        self.solver_intervals([0, 1], 4.9, 0., 3)
        self.assertIsNone(self.monitor.lower_hold_started_s)
        self.monitor.stop_commanded = True
        self.solver_intervals([0, 1], 4.9, 0., 200)
        self.solver_intervals([1], 4.9, 0., 1)
        self.assertEqual(self.monitor.stopped_steps, 0)
        self.solver_intervals([0, 1], 4.9, 0., 499)
        self.assertFalse(self.monitor.stabilized)
        self.solver_intervals([0, 1], 4.9, 0., 1)
        self.assertTrue(self.monitor.stabilized)
        self.assertEqual(self.monitor.destination_outcome(), "landing_stabilized")

    def test_skipped_flights_and_course_exit(self):
        self.solver_intervals([0, 1], 4.9, 0., 25)
        self.assertEqual(self.monitor.ascent.ordered_levels, 0)
        self.assertEqual(self.monitor.descent.ordered_levels, 0)
        self.assertEqual(self.monitor.destination_outcome(), "incomplete_ascent")
        self.solver_intervals([1], 5.8, -.02, 1)
        self.assertIsNotNone(self.monitor.floor_contact_s)


if __name__ == "__main__":
    unittest.main()
