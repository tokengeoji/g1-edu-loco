# Author: Codex (IIC)
"""Integration checks with fixed released weights and the pinned MuJoCo model, when installed."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from simulation.policy import rollout
from simulation.policy.check_episode import validate

XML = Path("/opt/unitree_mujoco/unitree_robots/g1/g1_29dof.xml")


@unittest.skipUnless(XML.is_file() and (rollout.DEFAULT_MODEL / "exported/actor.onnx").is_file(),
                     "requires verified lab SIM assets")
class RecordingTest(unittest.TestCase):
    def simulate(self, folder, seconds, traced, delay=0):
        folder.mkdir()
        args = argparse.Namespace(output=folder, xml=XML, checkpoint=rollout.DEFAULT_MODEL, terrain="stairs",
                                  terrain_settings={}, seconds=seconds, speed=.5, viewer=False, full_trace=traced,
                                  source_commit=None, seed=None, initial_y_m=0., initial_knee_offset_rad=0.,
                                  landing_hold_s=0., depth_delay_ticks=delay)
        result = rollout.run(args, None)
        (folder / "result.json").write_text(json.dumps(result))
        return result

    def test_zero_time_and_no_inferences(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "zero"
            self.simulate(path, 0., True)
            self.assertEqual(validate(path)["inferences"], 0)

    def test_accepted_state_when_first_candidate_is_rejected(self):
        # Inject a fault into a private candidate. This fixture checks the rollback and recording path.
        original = rollout.mujoco.mj_step
        def invalid(model, data):
            original(model, data)
            data.qvel[model.joint("left_knee_joint").dofadr[0]] = 21.
        with TemporaryDirectory() as temp, patch.object(rollout.mujoco, "mj_step", invalid):
            path = Path(temp) / "rejected"
            self.simulate(path, .02, True)
            record = validate(path)
            self.assertEqual((record["inferences"], record["candidate_steps"], record["accepted_steps"]), (1, 1, 0))

    def test_one_tick_delay_does_not_change_capture_times(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "delay"
            result = self.simulate(path, .14, True, delay=1)
            self.assertEqual(validate(path)["frames"], 5)
            manifest = json.loads((path / "manifest.json").read_text())
            self.assertEqual(manifest["camera"], result["policy_depth_sensor"])
            self.assertEqual(manifest["camera"]["frames_captured"], manifest["frames"])
