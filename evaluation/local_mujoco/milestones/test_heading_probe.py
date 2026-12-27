import unittest
import numpy as np

from heading_probe import reconstruct


class TestHeading(unittest.TestCase):
    def test_tilted_constant_yaw_rate(self):
        # At fixed pitch and roll, yaw angular velocity is parallel to world up.
        g = np.array([.2, .3, -np.sqrt(.87)])
        for rate in (-.7, .4):
            gravity = np.tile(g,(101,1))
            angle = reconstruct(gravity,-rate*gravity)
            np.testing.assert_allclose(angle,np.arange(101)*.02*rate,atol=1.e-10)

    def test_roll_and_vertical_pitch(self):
        g = np.tile([0.,0.,-1.],(10,1))
        np.testing.assert_array_equal(reconstruct(g,np.tile([1.,0.,0.],(10,1))),np.zeros(10))
        g[-1] = [1.,0.,0.]
        with self.assertRaises(ValueError):
            reconstruct(g, np.zeros_like(g))
