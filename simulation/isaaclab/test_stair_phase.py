# Author: Codex (IIC)
"""Continual PPO lineage across an incompatible stair-course change."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from simulation.isaaclab.stair_course import GAIT_RULE_ID, GEOMETRY_PROFILE
from simulation.isaaclab.stair_train import check_phase_lineage, load_phase_parent, new_phase_progress, nominal_width


class PhaseCheckpointTests(TestCase):
    def test_carries_training_state_without_carrying_previous_credits(self):
        progress = dict(ppo_updates=94, optimizer_steps=1880, transitions=716670,
                        rollouts_attempted=94, rollout_retries=2, checkpoint_sequence=109,
                        gait_rule_id="old-rule", geometry_profile="old-profile",
                        status="completed", completion_checkpoint="old.pt", challenger_evaluated=True,
                        recovery_attempts=15, recovery_promotions=6, last_recovery_update=90)
        actor = torch.nn.Linear(2, 2)
        optimizer = torch.optim.Adam(actor.parameters(), lr=0.0001)
        actor(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        rng = torch.Generator().manual_seed(42).get_state()
        saved = dict(mean_policy=actor.state_dict(), critic=actor.state_dict(),
                     log_std=torch.full((29,), -2.0), optimizer=optimizer.state_dict(),
                     torch_rng=rng, cuda_rng=rng.clone(), progress=progress,
                     recovery_state={"prior_geometry_targets": 87}, recovery_decision={"accepted": True})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "parent.pt"
            torch.save(saved, path)
            payload, parent = load_phase_parent(path)
            self.assertEqual(parent["sha256"], sha256(path.read_bytes()).hexdigest())
            self.assertEqual(parent["path"], str(path.resolve()))
        self.assertEqual(payload.keys(), {"mean_policy", "critic", "optimizer", "log_std", "torch_rng", "cuda_rng"})
        self.assertEqual(parent["geometry_profile"], "old-profile")
        torch.testing.assert_close(payload["mean_policy"], saved["mean_policy"])
        torch.testing.assert_close(payload["critic"], saved["critic"])
        torch.testing.assert_close(payload["log_std"], saved["log_std"])
        torch.testing.assert_close(payload["optimizer"], saved["optimizer"])
        self.assertTrue(torch.equal(payload["torch_rng"], rng) and torch.equal(payload["cuda_rng"], rng))
        child = new_phase_progress(parent, 80, 60)
        for counter in ("ppo_updates", "optimizer_steps", "transitions", "rollouts_attempted", "rollout_retries"):
            self.assertEqual(child[counter], progress[counter])
        self.assertEqual(child["checkpoint_sequence"], 110)
        self.assertEqual((child["geometry_profile"], child["gait_rule_id"]), (GEOMETRY_PROFILE, GAIT_RULE_ID))
        self.assertEqual((child["physical_envs"], child["nominal_eval_envs"]), (80, 60))
        self.assertEqual(child["phase_parent_sha256"], parent["sha256"])
        self.assertEqual(child["phase_start_ppo_updates"], 94)
        check_phase_lineage(child, {"phase_parent": parent})
        with self.assertRaisesRegex(ValueError, "geometry phase"):
            check_phase_lineage(child, {"phase_parent": {"sha256": "unrelated"}})
        with self.assertRaisesRegex(ValueError, "geometry phase"):
            check_phase_lineage(progress, {"phase_parent": parent})
        self.assertFalse({"completion_checkpoint", "challenger_evaluated", "recovery_attempts",
                          "recovery_promotions", "last_recovery_update"}.intersection(child))

    def test_rejects_incomplete_external_policy(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "actor-only.pt"
            torch.save(dict(mean_policy={}), path)
            with self.assertRaisesRegex(ValueError, "full continual PPO"):
                load_phase_parent(path)

    def test_resumed_phase_keeps_exact_nominal_matrix(self):
        spec = dict(num_envs=80, nominal_envs=60, geometry_profile=GEOMETRY_PROFILE, tread_goings_m=[.25, .30])
        self.assertEqual(nominal_width(spec, dict(spec, num_envs=120), True), 60)
        with self.assertRaises(ValueError):
            nominal_width(spec, dict(spec, geometry_profile="legacy"), True)
