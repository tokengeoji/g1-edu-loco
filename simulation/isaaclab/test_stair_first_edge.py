# Author: Codex (IIC)
"""Regression tests for accepted-tick toe height and flight-phase definitions."""
import unittest

import numpy as np

from simulation.isaaclab.stair_first_edge import EdgeLane, FOOT_NAMES, SoleGeometry


class FirstEdgeTests(unittest.TestCase):
    def setUp(self):
        self.lane = EdgeLane(.85)

    def step(self, x, z, loaded=False, hit=None):
        right = [x, z, x+.001, z-.005]
        left = [.20, .01, .20, .01]
        self.lane.update(self.lane.last_tick+1, np.array([left, right]), [30., 30. if loaded else 0.], 20., hit)

    def test_interpolation_and_unloaded_peak(self):
        self.step(.50, .01, True)
        self.step(.55, .12)
        self.step(.60, .03, True)
        self.step(.70, .08)
        self.step(.84, .07)
        self.step(.86, .05)
        r = self.lane.report('complete', None)
        self.assertEqual(r['method'], 'crossing_interpolated')
        self.assertEqual(r['foot'], FOOT_NAMES[1])
        self.assertAlmostEqual(r['toe_z_at_edge_m'], .06)
        self.assertAlmostEqual(r['peak_to_edge_m'], .149)
        self.assertAlmostEqual(r['peak_to_edge_ms'], 3)

    def test_physx_contact_at_edge_and_no_geometric_crossing(self):
        self.step(.4, .01, True)
        self.step(.68, .075)
        hit = dict(accepted_tick=3, surface='iic_tread_1', link=FOOT_NAMES[1], point_w=[.85, 0., .043])
        self.step(.849, .038, True, hit)
        r = self.lane.report('foot_side_collision', hit)
        self.assertEqual(r['method'], 'edge_contact_tick')
        self.assertAlmostEqual(r['toe_z_at_edge_m'], .038)
        self.assertEqual(r['first_tread_contact_point_w_m'], [.85, 0., .043])
        self.assertAlmostEqual(r['peak_to_edge_m'], .169)

    def test_fall_before_edge_is_censored(self):
        self.step(.45, .01, True)
        self.step(.60, .05)
        r = self.lane.report('fall', None)
        self.assertEqual(r['method'], 'censored')
        self.assertIsNone(r['toe_z_at_edge_m'])
        self.assertIsNone(r['peak_to_edge_m'])
        self.assertIsNone(r['first_tread_contact_point_w_m'])

    def test_native_cube_and_spheres(self):
        shapes = [(np.eye(3), np.array([.0,.0,-.01]), .02, False),
                  (np.eye(3), np.array([.1,.0,-.02]), .005, True)]
        geometry = SoleGeometry(shapes)
        # Rotate 180 degrees about link x. Both offset and radius matter.
        values = geometry.measure(np.array([[.50, 0., .10, 0., 1., 0., 0.]]))
        np.testing.assert_allclose(values[0], [.605, .115, .605, .09])


if __name__ == '__main__':
    unittest.main()
