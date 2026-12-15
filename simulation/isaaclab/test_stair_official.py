# Author: Codex (IIC)
"""Fail-closed, recoverable frozen boundaries on the official PPO path."""
from copy import deepcopy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from simulation.isaaclab import stair_official as official
from simulation.isaaclab.stair_episode_archive import file_sha256
from simulation.isaaclab.stair_official_reward_ab import ordered_landing_events, without_approach_credit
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

    def test_approach_ablation_aligns_action_keys_and_keeps_other_rewards(self):
        dataset = self.output / "terms.npz"
        np.savez(dataset, action_slot=[1, 0], action_episode_tick=[0, 0], action_accepted_tick=[3, 5],
                 action_reward_terms=[[-2., .25], [1., .125]])
        lanes = [dict(slot=i, course="up", outcome="foot_side_collision",
                      course_geometry={"reward_weights": {"approach": .25}},
                      support={"ascent_levels": i, "descent_levels": 0}) for i in range(2)]
        receipt = self.output / "receipt.json"
        receipt.write_text(json.dumps(dict(lanes=lanes, reward_names=["other", "approach"],
                                           dataset=dict(path=dataset.name, sha256=file_sha256(dataset)))))
        reward = torch.tensor([1.125, -1.75])
        batch = dict(slot=torch.tensor([0, 1]), episode_tick=torch.zeros(2, dtype=torch.long),
                     accepted_tick=torch.tensor([5, 3]), terminal=torch.ones(2, dtype=torch.bool),
                     value=torch.zeros(2), next_value=torch.zeros(2), reward=reward, advantage=reward, returns=reward)
        changed, evidence = without_approach_credit(batch, receipt)
        for key in ("reward", "advantage", "returns"):
            torch.testing.assert_close(changed[key], torch.tensor([1., -2.]))
            torch.testing.assert_close(batch[key], reward)
        self.assertEqual([row["approach_credit"] for row in evidence], [.125, .25])
        with self.assertRaises(ValueError):
            without_approach_credit(dict(batch, accepted_tick=torch.tensor([3, 5])), receipt)

    def test_first_foothold_is_paid_once_and_requires_ordered_contact(self):
        ticks = np.arange(1, 22)
        lanes, loads = [], []
        for slot, later_tick in enumerate((None, 20, 21)):
            force = np.zeros((21, 2, 2, 3))
            force[:, :, 0, :2] = 100.
            if later_tick:
                force[later_tick - 1, 1, 1, 0] = 1.
            loads.append(force)
            lanes.append(dict(slot=slot, course="up", rise_m=.2, going_m=.25, accepted_ticks=21,
                              outcome="collector_cut", support=dict(support_threshold_n=30.,
                              ascent_support_times_s=[[.04, .04]])))
        path = self.output / "loads.npz"
        np.savez(path, physics_slot=np.repeat(np.arange(3), 21), physics_accepted_tick=np.tile(ticks, 3),
                 physics_foot_surface_load=np.concatenate(loads))
        receipt = self.output / "receipt.json"
        receipt.write_text(json.dumps(dict(surface_names=["iic_tread_1", "iic_tread_2"], physics_dt_s=.002,
                               lanes=lanes, dataset=dict(path=path.name, sha256=file_sha256(path)), checkpoint_sha256="test")))
        result = ordered_landing_events(receipt)
        self.assertEqual([row["credit_tick"] for row in result["lanes"]], [20, None, 20])
        self.assertEqual(result["total_reward_delta"], 1.)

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
