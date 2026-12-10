# Author: Codex (IIC)
"""Check descent surfaces and guard-independent path scoring in MuJoCo."""
import unittest

import mujoco
import numpy as np

from simulation.mujoco.terrain_scene import add_terrain, descent_height_at
from simulation.policy.descent import DescentProgress


class DescentTest(unittest.TestCase):
    def setUp(self):
        spec = mujoco.MjSpec()
        self.course = add_terrain(spec, "stairs_down", step_height=.15, steps=4)
        # Two free spheres supply independent feet for the real contact-force tests.
        for side, x in (("left", -2.), ("right", -3.)):
            body = spec.worldbody.add_body(name=side, pos=[x, 0., 1.])
            body.add_freejoint()
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[.02, 0, 0], mass=1.)
        self.model = spec.compile()
        self.model.opt.timestep = .002
        self.data = mujoco.MjData(self.model)
        self.progress = DescentProgress(self.model, self.course,
                                        [self.model.body(s).id for s in ("left", "right")])
        mujoco.mj_forward(self.model, self.data)

    def test_geometry_matches_measured_vertical_rays(self):
        samples = [(0., 0., "iic_upper_approach", .60),
                   *((.85 + (.5+i)*.35, 0., f"iic_tread_{i+1}", (3-i)*.15) for i in range(4)),
                   (2.26, 0., "iic_landing", 0.), (3.26, 0., "iic_floor", -.02),
                   (.50, .66, "iic_floor", -.02), (-1.01, 0., "iic_floor", -.02)]
        for x, y, geom, z in samples:
            geom_id = np.array([-1], dtype=np.int32)
            distance = mujoco.mj_ray(self.model, self.data, np.array([x, y, 1.]),
                                     np.array([0., 0., -1.]), None, 1, -1, geom_id)
            self.assertEqual(self.model.geom(geom_id[0]).name, geom)
            self.assertAlmostEqual(1. - distance, z)
            self.assertAlmostEqual(float(descent_height_at(self.course, x, y)), z)

    def test_no_shortcuts_credit_and_both_start_feet(self):
        for initial_foot in range(2):
            progress = DescentProgress(self.model, self.course, [1, 2])
            force = np.zeros((4, 2))
            force[-1] = 3. * progress.threshold_n
            for _ in range(80):
                progress.record_support(force)
            self.assertEqual(progress.ordered_levels, 0)
            for level in range(4):
                force[:] = 0.
                force[level, (initial_foot + level) % 2] = progress.threshold_n
                for _ in range(19):
                    progress.record_support(force)
                self.assertEqual(progress.ordered_levels, level)
                progress.record_support(force)
                self.assertEqual(progress.ordered_levels, level + 1)

    def test_lower_landing_distinct_from_floor_exit(self):
        # Seat either sphere pair on the coplanar final tread and landing. Then place them on the lower floor.
        for x, z, outside in ((2.6, 0., False), (3.5, -.02, True)):
            for i in range(2):
                addr = 7*i
                self.data.qpos[addr:addr+3] = [x, i*.15, z+.0199]
            self.data.qvel[:] = 0.
            mujoco.mj_forward(self.model, self.data)
            mujoco.mj_step(self.model, self.data)
            self.progress.observe(self.model, self.data)
            self.assertEqual(self.progress.floor_contact_s is not None, outside)
            self.assertEqual(self.progress.ordered_levels, 0)


if __name__ == "__main__":
    unittest.main()
