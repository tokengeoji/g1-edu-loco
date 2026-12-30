# Author: Codex (IIC)
"""Offline geometry checks using the SDK2 joint order."""
from math import cos, sin
import unittest

import numpy as np

from .sole_geometry import soles


class SoleGeometry(unittest.TestCase):
    def test_level_and_independent_legs(self):
        q = np.zeros(29)
        identity = (1., 0., 0., 0.)
        left, right = soles(q, identity)
        self.assertEqual(left, right)
        np.testing.assert_allclose(left, (.034997673903219, -.791863752422211), atol=1.e-12, rtol=0)
        q[:6] = [-1., 0., 0., 1.2, -.2, 0.]
        raised, other = soles(q, identity)
        self.assertGreater(raised[0], left[0])
        self.assertGreater(raised[1], left[1])
        self.assertEqual(other, right)
        q[6:12], q[:6] = q[:6].copy(), 0.
        self.assertEqual(soles(q, identity), (left, raised))

    def test_full_chain_matches_urdf(self):
        # Reference from independent homogeneous transforms of the pinned URDF
        # origins and axes, including all waist joints and four spheres per foot.
        q = [-.52, .1, -.22, .63, .13, .11, -.86, -.18, .25, 1.12, -.33, -.09,
             .25, .12, -.27] + [0.]*14
        result = soles(q, [.98, -.08, .11, .13])
        np.testing.assert_allclose(result, ((-.179109619596997, -.772350487507619),
                                            (-.014199717316388, -.519124953075084)),
                                   atol=1.e-12, rtol=0)

    def test_global_yaw_and_torso_pitch_cancel(self):
        q = np.zeros(29)
        q[6] = -.4
        baseline = soles(q, (1., 0., 0., 0.))
        q[14] = .3
        c, s = cos(.15), sin(.15)
        # World yaw followed by waist pitch. Quaternion sign is arbitrary.
        a, b = cos(.6), sin(.6)
        quat = -np.array([a*c, -b*s, a*s, b*c])
        np.testing.assert_allclose(soles(q, quat), baseline, atol=1.e-12, rtol=0)

    def test_invalid_pose_and_vertical_forward_axis(self):
        identity = (1., 0., 0., 0.)
        q = np.zeros(29)
        for joints, quat in ((q[:28], identity), (q[:, None], identity),
                             ([float("nan")] + [0.]*28, identity),
                             (q, identity[:3]), (q, (0.,)*4), (q, (float("inf"), 0., 0., 0.)),
                             (q, (.70710678, 0., .70710678, 0.))):
            with self.subTest(shape=np.shape(joints), quat=quat), self.assertRaises(ValueError):
                soles(joints, quat)
