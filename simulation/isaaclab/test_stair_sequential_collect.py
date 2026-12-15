# Author: Codex
"""Fixed-window PPO clock, bootstrap and original decision-shape regressions."""
from types import SimpleNamespace
from unittest import TestCase

import torch
from torch import nn

from simulation.isaaclab.stair_critic_context import EXTENDED_WIDTH, StairCritic
from simulation.isaaclab.stair_gpu_judge import SequentialGPUJudge
from simulation.isaaclab.stair_sequential import TERMS, panel
from simulation.isaaclab.stair_sequential_collect import SequentialCollector
from simulation.isaaclab.stair_train import collected_decisions
from simulation.isaaclab.stair_vector_collect import critic_input


class BoundaryPolicy:
    def observe(self, tick, body):
        if self.observations and tick != self.observations[-1] + 10:
            raise AssertionError("policy history pushed twice at one boundary")
        self.observations.append(tick)
        return body.clone(), body[:, :2].clone()

    def record_actions(self, raw):
        self.action_ticks.append(self.observations[-1])


class ScriptedEnv:
    device = "cpu"

    def __init__(self):
        self.courses = panel(1, 4)
        self.lanes = range(4)
        self.gpu_tracker = SequentialGPUJudge(self.courses, [35.] * 4, self.device)
        self.state = dict(torso_pose=torch.zeros(4, 7), torso_vel=torch.zeros(4, 6), foot_pose=torch.zeros(4, 2, 7))
        self.state["torso_pose"][:, 3] = 1.

    def gpu_reset(self, policy, seed, rollout):
        self.tick = 0
        self.gpu_tracker.reset(self.gpu_tracker.ids, [35.] * 4)
        policy.observations, policy.action_ticks = [], []
        policy.rtx_reads, policy.lane_exposure_count = 1, 4

    def observe(self):
        return dict(body=(1. + self.gpu_tracker.tick.float())[:, None].expand(-1, 768))

    def gpu_step(self, raw, policy):
        # One hardware rejection on substep 7, then a deadline and a success
        # on substep 10 of decision 2. Reward ledger for the deadline lane
        # models a robot that has already reached the destination.
        reason = torch.tensor({0: [1, 0, 0, 0], 10: [0, 6, 5, 0]}.get(self.tick, [0] * 4))
        terminal_tick = torch.where(reason == 1, 7, torch.where(reason != 0, 20, 0))
        terms = torch.zeros(4, len(TERMS), dtype=torch.float64)
        arrived = reason >= 5
        terms[:, TERMS.index("time")] = -.004
        terms[reason == 1, TERMS.index("failure")] = -10.
        terms[arrived, TERMS.index("step")] = 6.
        terms[arrived, TERMS.index("destination")] = 4.
        terms[reason == 5, TERMS.index("standing")] = .5
        hw = torch.stack((reason == 1, reason == 1, reason == -1), dim=1)
        self.gpu_tracker.tick += 10
        self.gpu_tracker.tick[reason != 0] = 0
        self.tick += 10
        zero = torch.zeros_like(reason)
        return dict(reward_terms=terms, reason=reason, hardware=hw, terminal_tick=terminal_tick,
                    level=4 * arrived, reached=arrived[:, None].expand(-1, 4),
                    destination=arrived, start_paid=zero.bool(), edge_feet=zero,
                    support_feet=zero, slide_speed=zero, action_delta_sq=zero)


class ClockValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = 0.

    def forward(self, features):
        return features[:, :1] + self.offset


def zero_mean(body, depth):
    return torch.zeros(len(body), 29)


class SequentialCollectorTests(TestCase):
    def test_mid_tick_auto_reset_and_window_bootstrap(self):
        env, policy = ScriptedEnv(), BoundaryPolicy()
        collector = SequentialCollector(env, policy)
        collector.reset(17, 0)
        value = ClockValue()
        scale = torch.zeros(29)
        batch, meta = collector.collect(value, scale, zero_mean, steps=2)
        self.assertEqual(policy.action_ticks, [0, 10])
        self.assertEqual(policy.observations, [0, 10, 20])
        self.assertEqual(batch["terminal_tick"].tolist(), [7, 0, 0, 0, 0, 20, 20, 0])
        self.assertEqual(batch["episode_tick"].tolist(), [0, 0, 0, 0, 0, 10, 10, 10])
        self.assertEqual(batch["next_value"].tolist(), [0, 11, 11, 11, 11, 0, 0, 21])
        self.assertEqual(batch["batch_cut"].tolist(), [False] * 4 + [True, False, False, True])
        self.assertEqual(len(batch["returns"]), meta["transitions"])
        self.assertEqual(meta["transitions"], 8)
        self.assertTrue(batch["valid"].all())
        self.assertEqual(collected_decisions(batch), [slice(0, 4), slice(4, 8)])
        self.assertEqual(meta["hardware_terminations"], dict(total=1, position=1, torque=1, speed=0))
        self.assertEqual(meta["success_terminated"], 1)
        self.assertEqual(meta["reward_sums"]["unfinished"], 0.)
        # Every actual terminal cuts off later episodes' advantage contributions.
        torch.testing.assert_close(batch["returns"][batch["terminal"]], batch["reward"][batch["terminal"]])
        old_body = batch["body_history"].clone()
        value.offset = 100.
        next_batch, next_meta = collector.collect(value, scale, zero_mean, steps=1)
        torch.testing.assert_close(batch["body_history"], old_body)
        self.assertEqual(policy.observations, [0, 10, 20, 30])
        self.assertEqual(policy.action_ticks, [0, 10, 20])
        self.assertEqual(next_batch["episode_tick"].tolist(), [10, 0, 0, 20])
        self.assertEqual(next_batch["value"].tolist(), [111., 101., 101., 121.])
        self.assertEqual(next_meta["start_tick"], meta["end_tick"])
        collector.reset(17, 25)
        after_eval, _ = collector.collect(value, scale, zero_mean, steps=1)
        self.assertEqual(after_eval["episode_tick"].tolist(), [0] * 4)
        self.assertEqual(policy.observations, [0, 10])

    def test_privileged_critic_matches_original_vector_reference(self):
        env = ScriptedEnv()
        torch.manual_seed(31)
        env.state["torso_vel"].normal_()
        env.state["foot_pose"].normal_()
        judge = env.gpu_tracker
        judge.tick[:] = torch.tensor([0, 17, 109, 388])
        judge.value_load.normal_()
        judge.value_slip_speed.normal_()
        body = torch.randn(4, 768)
        critic = StairCritic(nn.Linear(EXTENDED_WIDTH, 1))
        collector = SequentialCollector(env, BoundaryPolicy())
        env.trackers = [SimpleNamespace(slip=None, weight=float(w), value_load=load.numpy(), value_slip_speed=slip.numpy())
                        for w, load, slip in zip(judge.weight, judge.value_load, judge.value_slip_speed)]
        env.accepted_ticks = judge.tick.numpy()
        self.assertEqual(collector.static[:, :3].tolist(), [[1., 0., 0.], [0., 1., 0.]] * 2)
        reference = critic_input(body, env, env.courses, critic)
        torch.testing.assert_close(collector._critic_input(body, critic), reference, rtol=0., atol=0.)
