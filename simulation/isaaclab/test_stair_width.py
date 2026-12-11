# Author: Codex (IIC)
"""Regressions for resizing a running stair policy while preserving its original test population."""
from collections import Counter
from unittest import TestCase

from simulation.isaaclab.stair_course import initial_batch
from simulation.isaaclab.stair_train import nominal_width, observed_width


class StairWidthTests(TestCase):
    def test_resume_preserves_every_other_setting(self):
        original = dict(num_envs=20, seed=31, eval_every=5, approach_teacher=True,
                        reset_profile="release", env_yaml_sha256="model")
        for width in (20, 40, 60):
            requested = dict(original, num_envs=width)
            self.assertEqual(nominal_width(original, requested, True), 20)
            if width != 20:
                with self.assertRaises(ValueError):
                    nominal_width(original, requested, False)
            for key in set(original) - {"num_envs"}:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    nominal_width(original, dict(requested, **{key: "different"}), True)

    def test_whole_course_blocks_keep_weights_and_original_order(self):
        signature = lambda c: (c.kind, c.rise_m)
        original = list(map(signature, initial_batch(20)))
        for n in (40, 60):
            slots = list(map(signature, initial_batch(n)))
            self.assertEqual(slots, original * (n // 20))
            self.assertEqual(len(set(slots)), 12)
            self.assertEqual(Counter(k for k, _ in slots),
                             {"up": n * 2 // 5, "down": n * 2 // 5, "continuous": n // 5})

    def test_pending_repeats_follow_historical_witnesses_after_resize(self):
        self.assertEqual(observed_width({}, 20), 20)
        for width in (20, 40, 60):
            groups = {"a": [dict(slot=i) for i in range(0, width, 2)],
                      "b": [dict(slot=i) for i in range(1, width, 2)]}
            self.assertEqual(observed_width(dict(observed_witnesses=groups), 20), width)
            self.assertEqual(observed_width(dict(metadata=dict(physical_envs=width),
                                                 observed_witnesses=groups), 20), width)
            with self.assertRaises(ValueError):
                observed_width(dict(metadata=dict(physical_envs=width+1), observed_witnesses=groups), 20)
            groups["a"][0]["slot"] = 1
            with self.assertRaises(ValueError):
                observed_width(dict(observed_witnesses=groups), 20)

    def test_exact_decision_replay_and_corruption(self):
        import torch
        from simulation.isaaclab.stair_train import check_behavior_log_prob, collected_decisions, distribution

        # A deliberately shape-dependent math fixture deterministically exercises the alternate replay path.
        def shape_dependent(body, depth):
            return body + len(body) * 0.01

        batch = dict(episode_tick=torch.tensor([0, 0, 0, 10, 10, 20]),
                     slot=torch.tensor([0, 1, 2, 0, 2, 2]),
                     terminal=torch.tensor([False, True, False, True, False, True]),
                     body_history=torch.zeros(6, 29), depth_history=torch.zeros(6, 8),
                     raw_action=torch.ones(6, 29))
        std = torch.zeros(29)
        groups = collected_decisions(batch)
        self.assertEqual(groups, [slice(0, 3), slice(3, 5), slice(5, 6)])
        batch["old_log_prob"] = torch.cat([distribution(shape_dependent, std, batch, g).log_prob(batch["raw_action"][g])
                                           for g in groups])
        chunked = distribution(shape_dependent, std, batch, slice(None)).log_prob(batch["raw_action"])
        stats = check_behavior_log_prob(shape_dependent, std, batch, chunked)
        self.assertEqual(stats["pre_update_log_prob_replay"], "collected_decisions")
        self.assertEqual(stats["pre_update_log_prob_max_abs_error"], 0)
        self.assertGreater(stats["pre_update_chunk_log_prob_max_abs_error"], 3e-4)
        self.assertEqual(check_behavior_log_prob(shape_dependent, std, batch, batch["old_log_prob"])
                         ["pre_update_log_prob_replay"], "batched")
        batch["old_log_prob"][0] += .001
        with self.assertRaises(AssertionError):
            check_behavior_log_prob(shape_dependent, std, batch, chunked)
        batch["slot"][4] = 1
        with self.assertRaises(ValueError):
            check_behavior_log_prob(shape_dependent, std, batch, chunked)
