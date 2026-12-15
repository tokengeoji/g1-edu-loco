# Author: Codex (IIC)
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from simulation.isaaclab.stair_random_command import (
    BOUNDED_ENTRY, ENTRY, ORDINAL_ENTRY, RANDOM, EpisodeCommands, RandomSpeedSchedule,
    apply_pending_curriculum, load_curriculum, milestone_command_spec,
)


class SpeedTests(unittest.TestCase):
    def test_chained_milestone_replays_original_speed_targets_and_starts_new_phase_counts(self):
        spec = dict(mode=RANDOM, seed=31001, rollout=235)
        primary = EpisodeCommands(75, {}, milestone_command_spec(spec, 75))
        primary.counts[2]["approach"] = 19
        recorded = json.loads(json.dumps(primary.metadata()))
        repeat = EpisodeCommands(75, {}, milestone_command_spec(recorded, 75))
        np.testing.assert_array_equal(primary.schedule.targets, repeat.schedule.targets)
        self.assertEqual(recorded["phase_decisions"][2], {"approach": 19})
        self.assertEqual(repeat.counts[2], {})
        self.assertIsNone(milestone_command_spec(None, 75))
        for change in ({"rollout": 236}, {"blend_ticks": 125}, {"targets_m_s": recorded["targets_m_s"][::-1]}):
            with self.assertRaisesRegex(ValueError, "lane speeds"):
                milestone_command_spec(dict(recorded, **change), 75)
        with self.assertRaisesRegex(ValueError, "lane speeds"):
            milestone_command_spec(recorded, 74)
        with self.assertRaisesRegex(ValueError, "Unknown command schedule"):
            milestone_command_spec(dict(spec, ignored_input=1), 75)

    def test_replay_independence_and_change_during_forward(self):
        s = RandomSpeedSchedule(75, 31001, 230)
        np.testing.assert_array_equal(s.targets, RandomSpeedSchedule(75, 31001, 230).targets)
        self.assertFalse(np.array_equal(s.targets, RandomSpeedSchedule(75, 31001, 231).targets))
        self.assertEqual(len(np.unique(s.requested(500)[:, 0])), 75)
        commands = np.stack([s.requested(t) for t in range(500, 2950, 10)])
        self.assertTrue((commands[:, :, 1:] == 0).all())
        self.assertGreaterEqual(commands[:, :, 0].min(), .25)
        self.assertLessEqual(commands[:, :, 0].max(), .50)
        self.assertTrue((np.ptp(commands[:, :, 0], axis=0) > .001).all())
        self.assertLess(np.abs(np.diff(commands[:, :, 0], axis=0)).max(), .016)
        for t in (0, 499, 2950, 3949, 6150):
            self.assertFalse(s.requested(t).any())
        self.assertFalse(np.array_equal(s.requested(500), s.requested(3950)))

    def test_activation_and_resume_have_the_same_parent(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / "training-command-curriculum.json"
            phase = dict(schema=1, mode=ENTRY, parent_update=230, parent_sha256="a" * 64)
            marker.write_text(json.dumps(phase))
            self.assertEqual(load_curriculum(root, {"ppo_updates": 230}, "file", lambda _: "a" * 64), phase)
            with self.assertRaises(ValueError):
                load_curriculum(root, {"ppo_updates": 230}, "file", lambda _: "b" * 64)
            child = {"ppo_updates": 231, "training_command_curriculum": phase}
            self.assertEqual(load_curriculum(root, child, "file", lambda _: "b" * 64), phase)
            modified = dict(schema=1, mode=BOUNDED_ENTRY, parent_update=231, parent_sha256="b" * 64, previous=phase)
            marker.write_text(json.dumps(modified))
            self.assertEqual(load_curriculum(root, child, "file", lambda _: "b" * 64), modified)
            with self.assertRaises(ValueError):
                load_curriculum(root, child, "file", lambda _: "d" * 64)
            marker.unlink()
            with self.assertRaises(ValueError):
                load_curriculum(root, child, "file", lambda _: "b" * 64)

    def test_boundary_adopts_reviewed_checkpoint_once(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = dict(schema=1, mode=BOUNDED_ENTRY, parent_update=231, parent_sha256="a"*64)
            p = {"ppo_updates": 232}
            next_phase = dict(schema=1, mode=ORDINAL_ENTRY, parent_update=232, parent_sha256="b"*64, previous=old)
            (root/"training-command-next.json").write_text(json.dumps(next_phase))
            def write(path, value):
                path.write_text(json.dumps(value))
            def apply(current, digest):
                return apply_pending_curriculum(root, p, None, current, lambda _: digest, write)
            self.assertEqual(apply(old, "c"*64), old)
            self.assertFalse((root/"training-command-curriculum.json").exists())
            self.assertEqual(apply(old, "b"*64), next_phase)
            self.assertEqual(apply(next_phase, "b"*64), next_phase)
            p["training_command_curriculum"] = old
            self.assertEqual(load_curriculum(root, p, None, lambda _: "b"*64), next_phase)

    def test_final_completion_requires_active_curriculum_and_two_safe_panels(self):
        from simulation.isaaclab.stair_train import RobustFinish
        with TemporaryDirectory() as folder:
            verifier = RobustFinish.__new__(RobustFinish)
            verifier.output, verifier.model = Path(folder), Path(folder)
            marker = {"mode": BOUNDED_ENTRY}
            (verifier.output / "training-command-curriculum.json").write_text(json.dumps(marker))
            path = verifier.output / "behavior.pt"
            with patch("torch.load", return_value={"progress": {}}):
                self.assertEqual(verifier._curriculum_completion(path, "sha"), (False, []))
            ok = [{"outcome": "complete"}] * 75
            meta = {"episode_archive": {"receipt_path": "trace.json"}}
            with (patch("torch.load", return_value={"progress": {"training_command_curriculum": marker}}),
                  patch("simulation.isaaclab.stair_width_evaluation.isolated_rollout", return_value=(ok, meta)) as run,
                  patch("simulation.isaaclab.stair_train.complete_conditions", side_effect=[({1}, {1}), (set(), {1})])):
                allowed, checks = verifier._curriculum_completion(path, "sha")
                self.assertFalse(allowed)
                self.assertEqual([item["command_experiment"]["seed"] for item in checks], [31002, 31003])
                self.assertEqual(run.call_count, 2)


if __name__ == "__main__":
    unittest.main()
