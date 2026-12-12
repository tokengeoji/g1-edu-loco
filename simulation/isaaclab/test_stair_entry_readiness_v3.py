# Author: Codex (IIC)
import unittest

import numpy as np

from simulation.isaaclab.stair_entry_descent_map_probe import OpticalMapProbe
from simulation.isaaclab.stair_entry_readiness_v2 import FirstTread
from simulation.isaaclab.stair_entry_readiness_v3 import OrdinalStairEntryReadiness
from simulation.isaaclab.test_stair_entry_readiness import CAMERA


class RegisteredDescentTest(unittest.TestCase):
    def setUp(self):
        self.q = np.array([1., 0., 0., 0.])
        self.land = np.array([[.27, .10, -.765, *self.q], [.06, -.10, -.665, *self.q]])
        self.obs = {"front": .20, "back": .47, "z": -.80, "rise": -.10,
                    "slope": 0., "ordinal": 3, "capture_tick": 0, "center": 0.}
        self.test_map = OpticalMapProbe()

    def sample(self, feet, tick):
        self.test_map.readback = dict(self.obs,capture_tick=tick)
        self.test_map.optical_foot_samples(feet, self.q, tick)

    def test_same_sole_seen_airborne_then_three_fresh_samples_over_first(self):
        air = self.land.copy()
        air[0,2] += .06
        self.sample(air,0)
        for t in (17,34):
            self.sample(self.land,t)
            self.assertLess(self.test_map.consecutive[0],3)
        self.sample(self.land,50)
        self.assertEqual(self.test_map.consecutive.tolist(),[3,0])

    def test_swing_to_second_tread_cannot_pass(self):
        self.sample(self.land+np.array([[0.,0.,.07,0.,0.,0.,0.],[0.,0.,0.,0.,0.,0.,0.]]),0)
        second = self.land.copy()
        second[0,:3] += [.27,0.,-.10]
        for t in (17,34,50,67,84):
            self.sample(second,t)
        self.assertEqual(self.test_map.consecutive.tolist(),[0,0])

    def test_new_invalid_exposure_resets_landing_and_air_samples(self):
        gate = OrdinalStairEntryReadiness(1,CAMERA)
        gate.tread[0] = FirstTread(.20,.47,-.80,-.10,0.,0,0.,0,0.)
        gate.phase[0] = "step"
        gate.optical[0].seen_air[:] = True
        gate.optical[0].consecutive[:] = 2
        gate.capture(0,np.full((1,36,64),np.nan),self.q[None],self.land[None])
        self.assertFalse(gate.optical[0].seen_air.any())
        self.assertFalse(gate.optical[0].consecutive.any())
        self.assertIsNone(gate.optical[0].readback)
        # A second callback at the same tick cannot supply another independent exposure.
        gate.optical[0].consecutive[:] = 2
        gate.capture(0,np.ones((1,36,64)),self.q[None],self.land[None])
        self.assertEqual(gate.optical[0].consecutive.tolist(),[2,2])

    def test_no_airborne_witness_cannot_pass_despite_apparent_static_contact(self):
        for t in (0,17,34,50,67):
            self.sample(self.land,t)
        self.assertFalse(self.test_map.consecutive.any())

    def test_missing_lateral_center_discards_prior_swing(self):
        air = self.land.copy()
        air[0, 2] += .06
        self.sample(air, 0)
        self.assertTrue(self.test_map.seen_air[0])
        self.test_map.readback = dict(self.obs, center=None)
        self.test_map.optical_foot_samples(self.land, self.q, 17)
        for tick in (34, 50, 67, 84):
            self.sample(self.land, tick)
        self.assertFalse(self.test_map.seen_air.any())
        self.assertFalse(self.test_map.consecutive.any())

    def test_missing_current_policy_foot_pose_revokes_camera_support(self):
        air = self.land.copy()
        air[0, 2] += .06
        self.sample(air, 0)
        for tick in (17, 34, 50):
            self.sample(self.land, tick)
        self.assertEqual(self.test_map.consecutive[0], 3)
        gate = OrdinalStairEntryReadiness(1, CAMERA)
        gate.phase[0] = "step"
        gate.tread[0] = FirstTread(.20,.47,-.80,-.10,0.,0,0.,0,0.)
        gate.optical[0] = self.test_map
        gate.frame_tick = 50
        gate.valid_frame[:] = True
        command = gate.command(50, [[.3, 0., 0.]], [[0., 0., -1.]], [[0., 0., 0.]],
                               np.full((1, 2, 7), np.nan))
        np.testing.assert_array_equal(command, [[0., 0., 0.]])
        self.assertEqual(gate.phase, ["step"])
        self.assertEqual(gate.last[0]["reason"], "unavailable_sole_pose")
        self.assertFalse(self.test_map.seen_air.any())
        self.assertFalse(self.test_map.consecutive.any())


if __name__ == "__main__":
    unittest.main()
