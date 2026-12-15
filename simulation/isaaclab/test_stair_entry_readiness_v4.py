"""Check causal waypoints, rollback, sensor loss and finite recovery."""
import unittest
from types import SimpleNamespace

import numpy as np

from simulation.isaaclab.stair_entry_readiness import Edge
from simulation.isaaclab.stair_entry_readiness_v2 import FirstTread
from simulation.isaaclab.stair_entry_readiness_v4 import FootOdometry, WaypointEntryReadiness, WAYPOINTS
from simulation.isaaclab.stair_random_command import RandomSpeedSchedule, WAYPOINT_ENTRY
from simulation.isaaclab.stair_vector_collect import _command_horizon
from simulation.isaaclab.test_stair_entry_readiness import CAMERA


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.gate = WaypointEntryReadiness(1, CAMERA)
        self.feet = np.array([[.02, .09, -.77, 1., 0., 0., 0.], [.02, -.09, -.77, 1., 0., 0., 0.]])
        self.gravity = np.array([0., 0., -1.])
        self.gyro = np.zeros(3)

    def step(self, tick, *, frame=True):
        self.gate.valid_frame[0] = frame
        self.gate.frame_tick = tick
        return self.gate.command(tick, np.array([[.4, 0, 0]]), self.gravity[None], self.gyro[None], self.feet[None])[0]

    def test_course_horizons_and_old_schedule_restore(self):
        courses = [SimpleNamespace(kind=k, horizon_s=t, pre_waypoint_horizon_s=None)
                   for k,t in (("up",12.),("continuous",24.))]
        self.assertEqual(_command_horizon(courses, dict(mode=WAYPOINT_ENTRY)), 1500)
        self.assertEqual([c.horizon_s for c in courses], [18.,30.])
        self.assertEqual(_command_horizon(courses, None), 1200)
        old = RandomSpeedSchedule(75,31001,0)
        new = RandomSpeedSchedule(75,31001,0,waypoints=True)
        for tick in range(0,2950,10):
            np.testing.assert_array_equal(old.requested(tick), new.requested(tick))
        self.assertTrue((new.requested(6150)[:,0] >= .25).all())

    def test_odometry_is_material_displacement_without_world_position(self):
        odom = FootOdometry()
        odom.update(self.feet, self.gravity, self.gyro)
        self.feet[0,0] -= .012
        self.feet[1,0] += .013
        odom.update(self.feet, self.gravity, self.gyro)
        self.assertAlmostEqual(odom.distance, .012)
        self.feet[1,0] = np.nan
        self.assertFalse(odom.update(self.feet, self.gravity, self.gyro))
        self.assertAlmostEqual(odom.distance, .012)

    def test_common_waypoint_dwell_and_final_stop_remain_closed_loop(self):
        self.gate.phase[0] = "traverse"
        self.gate.origin[0] = 0.
        self.gate.odometry[0].distance = WAYPOINTS[0]-.10
        self.assertAlmostEqual(self.step(0)[0], .15, places=5)
        self.gate.odometry[0].distance = WAYPOINTS[0]+.001
        for tick in range(10,1270,10):
            self.assertEqual(self.step(tick)[0], 0.)
        self.assertEqual(self.step(1270)[0], 0.)
        self.gate.edge[0] = Edge(.60, 0., 0., -.10, -.85)
        self.gate.tread_depth[0] = .275
        for tick in (1280,1290,1300):
            self.assertEqual(self.step(tick)[0], 0.)
        self.assertGreater(self.step(1310)[0], .25)
        self.gate.odometry[0].distance = WAYPOINTS[1]+.001
        for tick in range(1320,2780,10):
            self.assertEqual(self.step(tick)[0], 0.)
        self.assertEqual(self.gate.waypoint[0], 1)

    def test_realign_cannot_substitute_next_equal_height_riser(self):
        self.gate.phase[0] = "align"
        self.gate.retry_count[0] = 1
        self.gate.origin[0] = .85
        self.gate.odometry[0].distance = .65
        self.gate.tread_depth[0] = .26
        self.gate.edge[0] = Edge(.46, 0., 0., .05, -.72)
        for tick in (0, 10, 20, 30):
            self.assertEqual(self.step(tick)[0], 0.)
        self.assertEqual(self.gate.phase[0], "align")
        self.gate.odometry[0].distance = .55
        self.gate.edge[0] = Edge(.30, 0., 0., .05, -.72)
        for tick in (40, 50, 60):
            out = self.step(tick)
        self.assertEqual(self.gate.phase[0], "step")
        self.assertGreater(out[0], 0.)

    def test_true_localization_loss_never_authorizes_blind_forward(self):
        self.gate.phase[0] = "align"
        for tick in range(0,760,10):
            np.testing.assert_array_equal(self.step(tick,frame=False), np.zeros(3))
        self.assertTrue(self.gate.aborted[0])
        self.assertEqual(self.gate.last[0]["reason"],"entry_reacquisition_failed")

    def test_retreat_requires_both_feet_on_same_departure(self):
        target = FirstTread(.25, .53, -.70, .105, 0., 0, 0., 0, 0.)
        self.assertTrue(self.gate._on_departure(0, target, self.feet, self.gravity))
        self.feet[0,2] += .08
        self.assertFalse(self.gate._on_departure(0, target, self.feet, self.gravity))
        self.feet[0,2] -= .08
        self.gate.crossed[0,0] = True
        self.assertFalse(self.gate._on_departure(0, target, self.feet, self.gravity))


if __name__ == "__main__":
    unittest.main()
