# Author: Codex
"""Compare asymmetric lane resets to independent released actor sensor histories."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from simulation.isaaclab.stair_policy import OBS_TERMS
from simulation.isaaclab.stair_vector_depth import VectorStairInputs


class LaneSensors(unittest.TestCase):
    @patch.dict(os.environ, G1_STAIR_OBS_NOISE="clean", G1_STAIR_STEREO_FILTER="legacy")
    def test_local_exposures_and_complete_histories_match_independent_episodes(self):
        config = {"observations": {"policy": {k: {"scale": 1.} for k in OBS_TERMS}},
                  "scene": {"camera": {"noise_pipeline": {"depth_normalization": {"depth_range": [0., 3.]}}}}}
        with patch("simulation.isaaclab.stair_vector_depth.load_config", return_value=config):
            batch = VectorStairInputs(None, 2, "cpu")
            reference = [VectorStairInputs(None, 1, "cpu") for _ in range(2)]
        reads = []
        def read(sim, pose, ids):
            reads.append((tick, ids.tolist()))
            return pixels[ids], {}
        world = SimpleNamespace(camera=SimpleNamespace(read=read), sim=None, state={"torso_pose": None})
        origin = [0, 0]
        for tick in range(101):
            if tick == 15:
                batch.suspend_lanes(torch.tensor([0]))
            if tick == 20:
                origin[0] = tick
                batch.reset_lanes(torch.tensor([0]), tick)
                reference[0].reset()
            pixels = torch.tensor([.8 + tick / 100., 1.4 + tick / 100.]).reshape(2, 1, 1).expand(-1, 36, 64)
            batch.capture_lanes(world, tick)
            for lane, policy in enumerate(reference):
                age = tick - origin[lane]
                if policy.exposure_due(age):
                    policy.capture(pixels[lane:lane+1], age)
            if tick % 10:
                continue
            body = [torch.full((2, width), tick / 100. + i) for i, width in enumerate([3, 3, 3, 29, 29])]
            body_batch, depth_batch = batch.observe(tick, *body)
            for lane, policy in enumerate(reference):
                expected_body, expected_depth = policy.observe(tick - origin[lane], *(x[lane:lane+1] for x in body))
                torch.testing.assert_close(body_batch[lane:lane+1], expected_body, rtol=0, atol=0)
                torch.testing.assert_close(depth_batch[lane:lane+1], expected_depth, rtol=0, atol=0)
            action = torch.full((2, 29), tick / 100.)
            batch.record_actions(action)
            for lane, policy in enumerate(reference):
                policy.record_actions(action[lane:lane+1])
        lane_ticks = [[t for t, ids in reads if lane in ids] for lane in range(2)]
        self.assertEqual(lane_ticks, [[0, 20, 37, 54, 70, 87], [0, 17, 34, 50, 67, 84, 100]])
        self.assertEqual(batch.lane_exposure_count, 13)
        self.assertEqual(batch.rtx_reads, len(set(lane_ticks[0] + lane_ticks[1])))
