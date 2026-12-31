# Author: Codex (IIC)
"""Check that exports describe the same live world and the exact ONNX encoder observations."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from g1_recording.session import read_json, read_jsonl
from simulation.mujoco.terrain_depth import CAMERA, HEIGHT, WIDTH
from simulation.session.camera import capture_camera
from simulation.session.world import World


class TestCamera(unittest.TestCase):
    def setUp(self):
        self.world = World()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.z16 = np.full((HEIGHT, WIDTH), 1234, dtype=np.uint16)
        self.z16[0, :] = 0
        rgb = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        render = patch("simulation.mujoco.terrain_depth.render_head_camera", return_value=(rgb, self.z16))
        render.start()
        self.addCleanup(render.stop)

    def capture(self, name):
        return capture_camera(self.world, self.root, name)

    def test_walk_snapshot_preserves_pose_and_writes_depth_for_geometry(self):
        world = self.world
        world.step()
        pose, clock = world.data.qpos.copy(), world.data.time
        info = self.capture("live")
        out = self.root / "live" / "depth"
        self.assertEqual(info, read_json(out / "capture.json"))
        self.assertEqual(info["policy_camera"], {"status": "unused_by_controller"})
        self.assertEqual(info["fsm_id"], 502)
        self.assertEqual(info["inspection_camera"]["valid_pixels"], (HEIGHT - 1) * WIDTH)
        manifest = read_json(out / "manifest.json")
        self.assertTrue(manifest["complete"])
        self.assertEqual(manifest["depth_scale_m"], .001)
        frame = next(read_jsonl(out / "frames.jsonl"))
        self.assertEqual(frame["simulation_time_s"], clock)
        np.testing.assert_array_equal(np.load(out / frame["file"]), self.z16)
        cam = world.model.camera(CAMERA).id
        np.testing.assert_allclose(read_json(out / "calibration.json")["translation_m"], world.data.cam_xpos[cam])
        self.assertFalse((out / "policy_input.npy").exists())
        with self.assertRaises(FileExistsError):
            self.capture("live")
        self.assertEqual(world.data.time, clock)
        np.testing.assert_array_equal(world.data.qpos, pose)

    def test_policy_snapshot_matches_the_last_encoder_call_and_source_times(self):
        world = self.world
        world.set_mode("policy")
        self.assertEqual(self.capture("before")["policy_camera"]["status"], "awaiting_first_inference")
        world.resume()
        with patch.object(world.policy.encoder, "run", wraps=world.policy.encoder.run) as run:
            for _ in range(8):
                world.step()
            exact = next(iter(run.call_args.args[1].values()))
        world.pause()
        info = self.capture("after")
        out = self.root / "after" / "depth"
        policy = info["policy_camera"]
        self.assertEqual(policy["status"], "sampled")
        np.testing.assert_allclose(policy["frame_sim_times_s"], [0., 0., 0., 0., 0., 0., .034, .134])
        self.assertAlmostEqual(info["sim_time_s"] - policy["sample_sim_time_s"], .026)
        np.testing.assert_array_equal(np.load(out / "policy_input.npy"), exact)
        raw = np.load(out / "policy_depth_m.npy")
        np.testing.assert_array_equal(raw, world.robot.camera.last_axial_m)
        self.assertEqual(exact.shape, (1, 8, 18, 32))
        # Reconstruct the newest encoder frame from the exported optical depths.
        cropped = np.nan_to_num(raw[18:, 16:-16], nan=2.5)
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(cropped, 1, mode="reflect"), (3, 3))
        kernel = np.exp(-0.5 * np.arange(-1, 2) ** 2)
        blurred = np.einsum("rcij,i,j->rc", windows, kernel, kernel) / kernel.sum() ** 2
        np.testing.assert_allclose(np.clip(blurred / 2.5, 0, 1), exact[0, -1], rtol=0, atol=1.2e-7)
