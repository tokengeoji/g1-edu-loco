import unittest
import numpy as np

from heading_probe import reconstruct


class TestHeading(unittest.TestCase):
    def test_heading_columns_reset_and_exclude_future_samples(self):
        from heading_probe import critic_heading
        data = np.zeros((4,796),dtype=np.float32)
        data[:,793] = [1,1,1,2]
        data[:,795] = [44,64,84,48]
        data[:,:24].reshape(-1,8,3)[:,:,2] = .25
        data[:,24:48].reshape(-1,8,3)[:,:,2] = -1.
        a = critic_heading(data)
        np.testing.assert_allclose(a[:,788],np.sin([.02,.12,.22,.04]),atol=1.e-7)
        self.assertTrue(np.array_equal(a[:,:788],data[:,:788]))
        data[2,23] = .1
        np.testing.assert_array_equal(critic_heading(data)[:2],a[:2])
        data[1,0] = 5.
        with self.assertRaises(ValueError):
            critic_heading(data)

    def test_scale_and_newest_sample(self):
        from heading_pairs import readings
        x = np.zeros((53,896),dtype=np.float32)
        x[:,24:48].reshape(53,8,3)[:,:,2] = -1.
        x[50:,69] = .5
        x[-1,23] = .25
        result = readings(x)
        np.testing.assert_allclose(result[-1], np.rad2deg(.01))
        x[-1,0] = 1.
        with self.assertRaises(ValueError):
            readings(x)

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
