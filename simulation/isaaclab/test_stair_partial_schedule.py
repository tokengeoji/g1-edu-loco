# Author: Codex (IIC)
"""Exercise on-disk milestone replay scheduling independently of Isaac physics."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from simulation.isaaclab import stair_train as train


def lane(level, *, complete=False):
    return dict(slot=0, course="up", rise_m=.05, going_m=.25, accepted_ticks=100, policy_steps=10,
                rejected_candidate=None, outcome="complete" if complete else "foot_side_collision",
                support=dict(ascent_levels=level, upper_support_s=None, upper_crossed_s=None,
                             descent_levels=0, gait_rule_id=train.GAIT_RULE_ID))


class InterleavedChecksTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)
        self.weights = self.output / "checkpoint.pt"
        self.weights.write_bytes(b"pinned policy")
        self.milestones = train.ConditionMilestones(self.output, interleave=True)

    def observe(self, mode, run, level, **extra):
        return self.milestones.observe(self.weights, [lane(level)], gait_rule_id=train.GAIT_RULE_ID,
            run=run, mode=mode, metadata={"reset_deltas": [{"x_m": .125}]}, **extra)

    def nominal(self, grades, *, interleave=True):
        def conditions(reports, courses):
            required = {("up", 50, 250)}
            return required if reports[0]["outcome"] == "complete" else set(), required

        evaluate = Mock(side_effect=[([report], {"reset_profile": "release"}) for report in grades])
        with patch.object(train, "complete_conditions", side_effect=conditions):
            passed = train.run_periodic_evaluation(self.output, self.weights, {"ppo_updates": 7},
                evaluate, [], lambda event: None, self.milestones, interleave=interleave)
        return passed, [call.args[0] for call in evaluate.call_args_list]

    def test_partial_primary_is_pinned_and_does_not_start_a_replay(self):
        passed, stages = self.nominal([lane(1)])
        self.assertFalse(passed)
        self.assertEqual(stages, ["primary"])
        pending, = self.milestones.pending()
        self.assertEqual(pending.with_name("behavior.pt").read_bytes(), b"pinned policy")
        self.assertIsNone(json.loads((self.output / "latest-evaluation.json").read_text())["confirmation"])
        self.assertFalse((self.output / f"{train.GAIT_COMPLETION}.json").exists())

    def test_full_primary_immediately_requires_two_complete_resets(self):
        passed, stages = self.nominal([lane(4,complete=True),lane(4,complete=True)])
        self.assertTrue(passed)
        self.assertEqual(stages, ["primary","confirmation"])
        result = json.loads((self.output / f"{train.GAIT_COMPLETION}.json").read_text())
        self.assertTrue(result["confirmed"])
        self.assertFalse(result["robust_verified"])

    def test_failed_immediate_full_confirmation_cannot_graduate(self):
        passed, stages = self.nominal([lane(4,complete=True),lane(1)])
        self.assertFalse(passed)
        self.assertEqual(stages, ["primary","confirmation"])
        self.assertFalse((self.output / f"{train.GAIT_COMPLETION}.json").exists())

    def test_oldest_partial_across_modes_one_per_update_and_none_at_restart(self):
        first = self.observe("sampled", "rollout-0001", 1)
        second = self.observe("deterministic", "update-0002", 1)
        new_observation = self.observe("sampled", "rollout-0003", 2)
        retries = [self.observe("sampled", f"rollout-000{i}", 2) for i in (4,5)]
        for i, receipt in enumerate([first,second,new_observation,*retries], 1):
            os.utime(receipt, ns=(i*1000,i*1000))
        # The rolling name now refers to different bytes than every queued pin.
        replacement = self.output / "new.pt"
        replacement.write_bytes(b"new policy")
        replacement.replace(self.weights)
        restarted = train.ConditionMilestones(self.output, interleave=True)
        seen = []

        def replay(receipt, current):
            self.assertEqual(current.read_bytes(), b"new policy")
            self.assertEqual(receipt.with_name("behavior.pt").read_bytes(), b"pinned policy")
            self.assertEqual(json.loads(receipt.read_text())["metadata"]["reset_deltas"], [{"x_m":.125}])
            seen.append(receipt)
            # A novel independent pass queues another observation without recursion.
            return restarted.confirm(receipt, [lane(3)], {"reset_deltas": [{"x_m":.125}]})

        for event in ("resume","ppo_retry","ppo_update","resume","ppo_update"):
            train.service_partial_checks(restarted, self.weights, replay, interleave=True, event=event)
        self.assertEqual(seen, [first, second])
        pending = restarted.pending(oldest_first=True)
        self.assertEqual(pending[:3], [new_observation,*retries])
        self.assertGreater(len(pending),3)

    def test_repeat_discovery_can_require_an_immediate_full_check_after_restart(self):
        self.observe("deterministic", "original", 1)
        full = self.observe("deterministic", "late-full-nominal", 1, full_nominal=True)
        restarted = train.ConditionMilestones(self.output, interleave=True)
        replay = Mock()
        train.service_partial_checks(restarted, self.weights, replay, interleave=True, event="resume")
        replay.assert_called_once_with(full, self.weights)

    def test_eager_schedule_remains_default_for_nominal_partials(self):
        passed, stages = self.nominal([lane(1),lane(1)], interleave=False)
        self.assertFalse(passed)
        self.assertEqual(stages, ["primary","confirmation"])
