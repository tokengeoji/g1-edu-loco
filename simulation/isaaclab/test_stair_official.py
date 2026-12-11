# Author: Codex (IIC)
"""Fail-closed, recoverable frozen boundaries on the official PPO path."""
from copy import deepcopy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from simulation.isaaclab import stair_official as official
from simulation.isaaclab.stair_episode_archive import file_sha256
from simulation.isaaclab.stair_slip import SAFE_GAIT_RULE_ID
from simulation.isaaclab.stair_train import INITIAL_STD, replace_json, sync_directory
from simulation.isaaclab.stair_verification import actor_digest


class OfficialBoundaries(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)
        actor = torch.nn.Linear(3, 4)
        self.actor = actor_digest(actor.state_dict())
        self.payload = dict(mean_policy=actor.state_dict(), optimizer={"state": {}}, log_std=torch.full((29,), math.log(INITIAL_STD)),
                            progress=dict(initialization_mode=official.MODE, command_protocol=official.OPERATOR_CLOCK_PROTOCOL,
                                          ppo_updates=0, optimizer_steps=0, transitions=0))
        self.rolling = self.output / "rolling.pt"
        torch.save(self.payload, self.rolling)

    def test_zero_rejects_nonempty_adam_wrong_import_or_old_progress(self):
        official.validate_zero(self.payload, self.actor, INITIAL_STD)
        with self.assertRaises(ValueError):
            official.validate_zero(self.payload, "wrong import", INITIAL_STD)
        for keys, value in ((("optimizer", "state"), {0: {}}), (("progress", "transitions"), 1),
                            (("progress", "command_protocol"), "arrival-latched-v1")):
            checkpoint = deepcopy(self.payload)
            checkpoint[keys[0]][keys[1]] = value
            with self.assertRaises(ValueError):
                official.validate_zero(checkpoint, self.actor, INITIAL_STD)

    def test_resume_restores_missing_pin_and_rejects_conflicting_candidate(self):
        pin, _ = official.pin_boundary(self.output, self.rolling, 0, self.actor, sync_directory)
        self.assertTrue(pin.samefile(self.rolling))
        official.pin_boundary(self.output, self.rolling, 0, self.actor, sync_directory)
        with self.assertRaises(ValueError):
            official.pin_boundary(self.output, self.rolling, 0, "wrong live policy", sync_directory)

    def test_absolute_clock_and_strict_rule_required(self):
        with patch.dict("os.environ", {"G1_STAIR_COMMAND_PROTOCOL": "arrival-latched-v1"}):
            with self.assertRaisesRegex(ValueError, "operator-clock-v1"):
                official.provenance(self.output, SAFE_GAIT_RULE_ID)
        with patch.dict("os.environ", {"G1_STAIR_COMMAND_PROTOCOL": official.OPERATOR_CLOCK_PROTOCOL}):
            with self.assertRaisesRegex(ValueError, "SAFE_FINISH"):
                official.provenance(self.output, "legacy")

    def test_recorded_frozen_evaluation_is_idempotent_and_missing_evidence_blocks_progress(self):
        pin, _ = official.pin_boundary(self.output, self.rolling, 0, self.actor, sync_directory)
        tree = self.output / "partial-traces" / "run"
        tree.mkdir(parents=True)
        data = tree / "episodes.npz"
        data.write_bytes(b"test sample")
        receipt = tree / "receipt.json"
        raw = dict(dataset=dict(path=data.name, sha256=file_sha256(data)),
                   checkpoint_sha256=file_sha256(pin), behavior_policy_sha256=self.actor)
        replace_json(receipt, raw)
        archive = dict(checkpoint_sha256=file_sha256(pin), behavior_policy_sha256=self.actor,
                       status="recorded", policy_mode="student_mean", started_slots=75,
                       receipt_path="run/receipt.json", receipt_sha256=file_sha256(receipt),
                       dataset_sha256=raw["dataset"]["sha256"])
        record = dict(ppo_updates=0, checkpoint_sha256=file_sha256(pin), student_only=True,
                      gait_rule_id=SAFE_GAIT_RULE_ID, primary=[{} for i in range(75)], required=list(range(75)),
                      covered=[], primary_metadata=dict(episode_archive=archive))
        write = lambda: official.seal_boundary(self.output, pin, 0, self.actor, 75, replace_json)
        path = self.output / "latest-evaluation.json"
        replace_json(path, record)
        write()
        write()
        official.verify_prior_boundary(self.output, 0, 75)
        archive["started_slots"] = 74
        replace_json(path, record)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            write()
        receipt.write_text("corrupt")
        with self.assertRaisesRegex(ValueError, "preceding"):
            official.verify_prior_boundary(self.output, 0, 75)
