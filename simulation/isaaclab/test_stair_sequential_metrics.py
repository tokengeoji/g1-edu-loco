# Author: Codex
"""Independent reward reconstruction, per-direction rates and behavior-value tests."""
import json
import unittest

import torch

from simulation.isaaclab.stair_sequential import TERMS, panel
from simulation.isaaclab.stair_sequential_metrics import critic_metrics, evaluation_metrics, rollout_metrics


def report(slot, outcome, passed, reached, edge, support):
    success = outcome == "complete"
    terms = dict(step=1.5 * passed, destination=4. * success, standing=.5 + .5 * success,
                 failure=-10. if outcome not in ("deadline", "complete") else 0.,
                 time=-2., unfinished=-2. if outcome == "deadline" else 0.,
                 edge_penetration=-.08 * edge, feet_slide=-.008 * 1.5, action_rate=-.0001 * 100.)
    return dict(slot=slot, policy_steps=500, outcome=outcome, reward_terms=terms, reward=sum(terms.values()),
                support=dict(max_step_reached=passed, reached=reached, edge_feet=edge, support_feet=support,
                             slide_speed=1.5, action_delta_sq=100., destination=success, start_standing=True))


class StairMetricsTests(unittest.TestCase):
    def test_unequal_support_counts_and_reach_without_pass(self):
        rows = [report(0, "complete", 4, [True] * 4, 1, 2),
                report(1, "deadline", 0, [False] * 4, 0, 0),
                report(2, "fall", 1, [True, True, False, False], 0, 8),
                report(3, "hardware_limit_exceeded", 0, [True, False, False, False], 0, 0)]
        metrics = evaluation_metrics(rows, panel(1, 4))
        json.dumps(metrics, allow_nan=False)
        up, down = (metrics["directions"][k] for k in ("up", "down"))
        self.assertEqual(up["reach_rates"], [1., 1., .5, .5])
        self.assertEqual(up["pass_rates"], [1., .5, .5, .5])
        self.assertEqual(up["completion_rate"], .5)
        self.assertEqual(up["edge_violation_rate"], .1)
        self.assertEqual(up["failures"]["fall"], 1)
        self.assertEqual(down["failures"]["hardware_limit_exceeded"], 1)
        self.assertEqual(down["failures"]["deadline"], 1)
        self.assertIsNone(down["edge_violation_rate"])
        self.assertEqual(set(metrics["reward_means"]), set(TERMS))
        self.assertEqual(metrics["reward_means"]["time"], -.004)
        self.assertAlmostEqual(metrics["regularization_to_positive"], (.08 + .012 * 4 + .01 * 4) / 14)
        self.assertEqual(metrics["reward_max_error"], 0.)
        rows[0]["reward_terms"]["feet_slide"] *= 2
        rows[0]["reward"] = sum(rows[0]["reward_terms"].values())
        with self.assertRaisesRegex(ValueError, "physical events"):
            evaluation_metrics(rows, panel(1, 4))

    def test_pre_reset_progress_at_window_boundary(self):
        # Lane 0 received first-step and standing rewards in the previous window.
        # Its terminal report must count that progress, but never charge it again.
        courses = panel(1, 2)
        initial = dict(level=torch.tensor([1, 0]), destination=torch.tensor([0, 0]),
                       start_paid=torch.tensor([1, 0]))
        z = torch.zeros((2, 2), dtype=torch.long)
        terms = torch.zeros(2, 2, len(TERMS), dtype=torch.float64)
        terms[..., TERMS.index("time")] = -.004
        terms[0, 0, TERMS.index("failure")] = -10.
        data = dict(reward_terms=terms, reason=torch.tensor([[2, 0], [0, 0]]),
                    episode_tick=torch.tensor([[770, 10], [0, 20]]),
                    level=torch.tensor([[1, 0], [0, 0]]), destination=z.bool(),
                    start_paid=torch.tensor([[True, False], [False, False]]),
                    reached=torch.zeros(2, 2, 4, dtype=torch.bool), edge_feet=z, support_feet=z,
                    slide_speed=z, action_delta_sq=z.clone(), value=z.float(), returns=z.float())
        data["reached"][0, 0, 0] = True
        metrics = rollout_metrics(courses, data.copy(), initial)
        json.dumps(metrics, allow_nan=False)
        self.assertEqual(metrics["directions"]["up"]["pass_rates"], [1., 0., 0., 0.])
        self.assertEqual(metrics["directions"]["up"]["failures"]["course_exit"], 1)
        self.assertIsNone(metrics["directions"]["down"]["completion_rate"])
        self.assertIsNone(metrics["regularization_to_positive"])
        self.assertEqual(metrics["reward_sums"]["step"], 0.)
        self.assertEqual(metrics["reward_sums"]["standing"], 0.)
        self.assertIsNone(metrics["explained_variance"])
        data["action_delta_sq"][1, 0] = 5
        with self.assertRaisesRegex(ValueError, "after reset"):
            rollout_metrics(courses, data.copy(), initial)

    def test_critic_prediction_and_return_scale(self):
        y = torch.tensor([-1., 1.])
        metrics = critic_metrics(y * 3 + 2, y)
        self.assertEqual(metrics["explained_variance"], -3.)
        self.assertEqual(metrics["critic_vs_gae"]["prediction_mean"], 2.)
        self.assertEqual(metrics["critic_vs_gae"]["return_std"], 1.)
        self.assertAlmostEqual(metrics["critic_vs_gae"]["rmse"], 8.**.5)
        with self.assertRaises(FloatingPointError):
            critic_metrics(y, y * torch.inf)
