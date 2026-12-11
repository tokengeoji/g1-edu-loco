# Author: Codex (IIC)
import unittest

from simulation.isaaclab.stair_lane_layout import lane_center_y, recorded_lane_y


class LaneLayoutTests(unittest.TestCase):
    def test_centered_75_keeps_every_floor_and_camera_separate(self):
        centers = [lane_center_y(i, "centered") for i in range(75)]
        self.assertEqual(centers[:5], [0., 8., -8., 16., -16.])
        self.assertEqual(max(map(abs, centers)), 296.)
        self.assertTrue(all(b-a == 8. for a,b in zip(sorted(centers), sorted(centers)[1:])))
        render_centers = {lane_center_y(i,"centered") for i in range(75,225)}
        self.assertFalse(set(centers) & render_centers)

    def test_old_receipts_and_explicit_centers(self):
        self.assertEqual(lane_center_y(64, "legacy"), 512.)
        self.assertEqual(recorded_lane_y({"slot":64}), 512.)
        self.assertEqual(recorded_lane_y({"slot":64,"lane_world_y_m":-256.}), -256.)
        with self.assertRaises(ValueError):
            lane_center_y(64, "unknown")
