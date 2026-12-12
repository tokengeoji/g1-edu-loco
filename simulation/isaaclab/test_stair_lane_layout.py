# Author: Codex (IIC)
import unittest
from unittest.mock import patch

from simulation.isaaclab.stair_lane_layout import lane_center_y, lane_elevation, recorded_lane_y, render_offsets


class LaneLayoutTests(unittest.TestCase):
    def test_centered_75_keeps_every_floor_and_camera_separate(self):
        centers = [lane_center_y(i, "centered") for i in range(75)]
        self.assertEqual(centers[:5], [0., 8., -8., 16., -16.])
        self.assertEqual(max(map(abs, centers)), 296.)
        self.assertTrue(all(b-a == 8. for a,b in zip(sorted(centers), sorted(centers)[1:])))
        render_centers = {lane_center_y(i,"centered") for i in range(75,225)}
        self.assertFalse(set(centers) & render_centers)

    def test_compact_native_and_render_copies_have_disjoint_floors(self):
        layout = "compact-yz-v1"
        centers = [(lane_center_y(i, layout), lane_elevation(i, layout)) for i in range(225)]
        self.assertEqual(len(set(centers)), 225)
        self.assertEqual(max(abs(y) for y, z in centers[:75]), 56.)
        self.assertEqual(max(abs(z) for y, z in centers[:75]), 16.)
        for i, (y, z) in enumerate(centers):
            for other_y, other_z in centers[i + 1:]:
                self.assertTrue(abs(y - other_y) >= 8. or abs(z - other_z) >= 8.)

    def test_both_axes_follow_render_copy_and_legacy_uses_zero_elevation(self):
        import torch
        for layout in ("legacy", "centered", "compact-yz-v1"):
            with patch.dict("os.environ", G1_STAIR_LANE_LAYOUT=layout):
                n = 75
                y = torch.tensor([lane_center_y(i, layout) for i in range(n)])
                z = torch.tensor([lane_elevation(i, layout) for i in range(n)])
                for copy_index in (0, 1, 2):
                    indices = range(copy_index*n, (copy_index+1)*n)
                    target = torch.tensor([(lane_center_y(i, layout),lane_elevation(i, layout)) for i in indices])
                    delta = render_offsets(y, n, copy_index, target[:,0].tolist())
                    self.assertTrue(torch.equal(torch.stack((y,z),dim=1)+delta,target))

    def test_old_receipts_and_explicit_centers(self):
        self.assertEqual(lane_center_y(64, "legacy"), 512.)
        self.assertEqual(recorded_lane_y({"slot":64}), 512.)
        self.assertEqual(recorded_lane_y({"slot":64,"lane_world_y_m":-256.}), -256.)
        with self.assertRaises(ValueError):
            lane_center_y(64, "unknown")
