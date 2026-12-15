# Author: Codex (IIC)
from collections import Counter
import unittest

from simulation.isaaclab.stair_mixed_run import (
    ANCHOR, BASE, COUNTS, DECAY, anchor_decision, gate, numerical_stop,
)
from simulation.isaaclab.stair_stable_train import GOINGS, HEIGHTS, KINDS, make_panel


class MixedRunTests(unittest.TestCase):
    def test_mixed_training_preserves_width_and_going_balance(self):
        for stage, target in COUNTS.items():
            for block in range(2, 14):
                courses = make_panel("train", stage, 75, block, mixed=True)
                for direction, counts in zip(KINDS, target, strict=True):
                    for h, count in zip(HEIGHTS[:stage + 1], counts, strict=True):
                        cells = [c for c in courses if c.kind == direction and c.rise_m == h]
                        self.assertEqual(Counter(c.going_m for c in cells), {g: count // 5 for g in GOINGS})
                self.assertEqual({c.kind for c in courses if c.steps == 12}, {"up", "down"})

    def test_promotion_height_and_two_pass_gate(self):
        panels = []
        for h in range(3):
            courses = make_panel("promotion", 2, 75, 3, mixed=True, gate_height=h)
            self.assertEqual({c.rise_m for c in courses}, {HEIGHTS[h]})
            panels.append({"by_course": {d: dict(first_step_rate=1., fraction_steps=1., safe_rate=1.) for d in KINDS}})
        self.assertEqual(gate(panels, 2, 0)["next_stage"], 2)
        self.assertEqual(gate(panels, 2, 1)["next_stage"], 3)
        panels[0]["by_course"]["up"]["first_step_rate"] = .39
        self.assertFalse(gate(panels, 2, 1)["passes"])

    def test_anchor_requires_five_complete_windows_of_current_coefficient(self):
        series = [dict(update=BASE+i+1, official_anchor_coef=ANCHOR, official_anchor_to_abs_policy_loss=.31)
                  for i in range(14)]
        self.assertEqual(anchor_decision(series[:-1]), (ANCHOR, .31, False))
        self.assertEqual(anchor_decision(series), (DECAY, .31, False))
        new = [dict(r, update=r["update"]+14, official_anchor_coef=DECAY) for r in series]
        self.assertEqual(anchor_decision(series+new[:4]), (DECAY, None, False))
        self.assertEqual(anchor_decision(series+new), (DECAY, .31, True))

    def test_ev_drop_and_nonfinite(self):
        good = dict(rollout_return=15., post_update_exact_kl=.006, official_anchor_loss=.001,
                    official_anchor_to_abs_policy_loss=.1, value_loss=.03, policy_loss=-.01,
                    value_explained_variance=.85)
        weak = dict(good, value_explained_variance=.54)
        self.assertIsNone(numerical_stop(weak, [good]*10+[weak]))
        self.assertEqual(numerical_stop(weak, [good]*10+[weak]*2), 'explained_variance_drop')
        self.assertEqual(numerical_stop(dict(good, value_loss=float('nan')), []), 'nonfinite_training_metric')
