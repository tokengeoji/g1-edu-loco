"""Adaptive rollback, checkpoint migration and fresh-only warm-up contracts."""
from copy import deepcopy
import math
import random
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from simulation.isaaclab.stair_train import PPOUpdateRejected, distribution, ppo_update
from simulation.isaaclab.stair_ppo_optimizer import (
    CRITIC_LR, MAX_LOG_STD_CHANGE, MIGRATION_WARMUP, MODE, POLICY_LR, POLICY_LR_MAX, PREVIOUS_SCALE_LR,
    PREVIOUS_SPLIT_MODE, SCALE_LR, SCALE_LR_MIN, STD_MAX, STD_MIN, WARMUP_ROLLOUTS,
    finish_adaptive_step, gaussian_shift, restore_ppo_optimizer, split_official_optimizer,
)


class SmallPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(3, 3)
        self.actor = nn.Sequential(nn.Linear(7, 29))

    def forward(self, body, depth):
        return self.actor(torch.cat((body, self.encoder(depth)), dim=-1))


def fixture():
    net, critic = SmallPolicy(), nn.Sequential(nn.Linear(4, 1))
    scale = nn.Parameter(torch.full((29,), math.log(.05)))
    opt = torch.optim.Adam([*net.parameters(), *critic.parameters(), scale])
    return net, critic, scale, opt


def batch_for(net, critic, scale):
    batch = dict(body_history=torch.randn(16, 4), depth_history=torch.randn(16, 3), critic_input=torch.randn(16, 4),
                 returns=torch.randn(16), advantage=torch.randn(16))
    with torch.no_grad():
        dist = distribution(net, scale, batch, slice(None))
        batch["raw_action"] = dist.sample()
        batch["old_log_prob"] = dist.log_prob(batch["raw_action"])
        batch["value"] = critic(batch["critic_input"]).flatten()
    return batch


class AdaptivePPO(TestCase):
    def setUp(self):
        torch.manual_seed(137)

    def test_twenty_update_warmup_resumes_with_frozen_public_anchor(self):
        actor, critic, scale, opt = fixture()
        reference = deepcopy(actor).requires_grad_(False)
        split_official_optimizer(opt, actor, critic, scale, fresh=True, warmup_updates=20)
        stats = ppo_update(actor, critic, scale, opt, batch_for(actor, critic, scale),
                           official_reference=reference, anchor_coef=.02)
        self.assertTrue(stats["critic_only"])
        self.assertLess(stats["official_anchor_loss"], 1e-10)
        n, c, s, recovered = fixture()
        restore_ppo_optimizer(recovered, deepcopy(opt.state_dict()), n, c, s)
        self.assertEqual(recovered.param_groups[0]["warmup_remaining"], 19)
        self.assertEqual(recovered.param_groups[0]["warmup_total"], 20)

    def test_warmup_fits_only_critic_despite_nonzero_policy_gradient(self):
        net, critic, scale, opt = fixture()
        split_official_optimizer(opt, net, critic, scale, fresh=True)
        actor_before = deepcopy(net.state_dict())
        value_before = deepcopy(critic.state_dict())
        for left in range(WARMUP_ROLLOUTS - 1, -1, -1):
            stats = ppo_update(net, critic, scale, opt, batch_for(net, critic, scale))
            self.assertTrue(stats["critic_only"])
            self.assertEqual(stats["warmup_rollouts_remaining"], left)
            self.assertEqual(stats["post_update_exact_kl"], 0)
            self.assertTrue(all(torch.equal(a, net.state_dict()[k]) for k, a in actor_before.items()))
            self.assertTrue(torch.equal(scale.detach(), torch.full((29,), math.log(.05))))
        self.assertFalse(torch.equal(value_before["0.weight"], critic[0].weight))
        self.assertNotIn(scale, opt.state)
        self.assertFalse(ppo_update(net, critic, scale, opt, batch_for(net, critic, scale))["critic_only"])
        self.assertIn(scale, opt.state)

    def test_old_moments_split_and_new_checkpoint_load_exactly(self):
        net, critic, scale, opt = fixture()
        ppo_update(net, critic, scale, opt, batch_for(net, critic, scale))
        old = {p:deepcopy(s) for p,s in opt.state.items()}
        split_official_optimizer(opt, net, critic, scale, fresh=False)
        self.assertEqual(opt.param_groups[0]["warmup_remaining"], MIGRATION_WARMUP)
        for p, state in old.items():
            for key, expected in state.items():
                torch.testing.assert_close(opt.state[p][key], expected, rtol=0, atol=0)
        n, c, s, recovered = fixture()
        restore_ppo_optimizer(recovered, deepcopy(opt.state_dict()), n, c, s)
        self.assertEqual(recovered.state_dict()["param_groups"], opt.state_dict()["param_groups"])
        for p, q in zip([*net.parameters(),*critic.parameters(),scale], [*n.parameters(),*c.parameters(),s], strict=True):
            for key in opt.state[p]:
                self.assertTrue(torch.equal(opt.state[p][key], recovered.state[q][key]))

    def test_mixed_rejection_replays_at_both_accepted_rates(self):
        n, c, s, opt = fixture()
        split_official_optimizer(opt, n, c, s, fresh=False)
        opt.param_groups[0]["warmup_remaining"] = 0
        batch = batch_for(n, c, s)
        from simulation.isaaclab import stair_train
        # Force one full, rejected update and compare the accepted branch with an
        # independent one-shot proposal at half rate using the same RNG and parameters.
        before = deepcopy((n, c, s, opt))
        rng = torch.get_rng_state()
        real = stair_train.kl_divergence
        results = [torch.full((len(batch["returns"]),), .02)]
        def exact(old, new):
            return results.pop() if results else real(old, new)
        with patch.object(stair_train, "kl_divergence", side_effect=exact):
            actual = ppo_update(n, c, s, opt, batch)
        other_n, other_c, other_s, other_opt = before
        other_opt.param_groups[0]["lr"] = POLICY_LR / 2
        other_opt.param_groups[2]["lr"] = SCALE_LR / 2
        torch.set_rng_state(rng)
        baseline = ppo_update(other_n, other_c, other_s, other_opt, batch)
        self.assertEqual(actual["optimizer_steps"], baseline["optimizer_steps"])
        self.assertEqual(len(actual["rejected_ppo_candidates"]), 1)
        self.assertEqual(actual["learning_rate"], POLICY_LR / 2)
        self.assertEqual(actual["next_learning_rate"], POLICY_LR / 2)
        self.assertEqual(actual["next_log_std_lr"], SCALE_LR / 2)
        self.assertEqual(actual["critic_lr"], CRITIC_LR)
        for a,b in zip([*n.parameters(), *c.parameters(), s], [*other_n.parameters(), *other_c.parameters(), other_s], strict=True):
            self.assertTrue(torch.equal(a,b))
            for key in opt.state[a]:
                self.assertTrue(torch.equal(opt.state[a][key], other_opt.state[b][key]))

    def test_exhausted_proposals_restore_parameters_moments_and_rng(self):
        net, critic, scale, opt = fixture()
        split_official_optimizer(opt, net, critic, scale, fresh=False)
        ppo_update(net, critic, scale, opt, batch_for(net, critic, scale))
        # Start near the scheduler floor so two failing candidates exercise full rollback.
        opt.param_groups[0]["lr"] = 2e-8
        batch = batch_for(net, critic, scale)
        snapshot = deepcopy(opt.state_dict())
        params = [*net.parameters(), *critic.parameters(), scale]
        weights = [p.detach().clone() for p in params]
        rng = torch.get_rng_state()
        with patch("simulation.isaaclab.stair_train.kl_divergence", return_value=torch.full((16,), .02)):
            with self.assertRaises(PPOUpdateRejected):
                ppo_update(net, critic, scale, opt, batch)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(p, w) for p, w in zip(params, weights, strict=True)))
        current = opt.state_dict()
        self.assertEqual(current["param_groups"], snapshot["param_groups"])
        for key, state in snapshot["state"].items():
            for field, expected in state.items():
                self.assertTrue(torch.equal(current["state"][key][field], expected))

    def test_small_accepted_exact_kl_increases_policy_rate(self):
        n,c,s,opt = fixture()
        split_official_optimizer(opt,n,c,s,fresh=False)
        opt.param_groups[0]["warmup_remaining"] = 0
        finish_adaptive_step(opt, POLICY_LR, .001, .01, [])
        self.assertEqual(opt.param_groups[0]["lr"], POLICY_LR*1.25)
        self.assertEqual(opt.param_groups[1]["lr"], CRITIC_LR)

    def test_two_group_migration_keeps_parameter_moments_and_warms_once_across_restore(self):
        from simulation.isaaclab.stair_ppo_recovery_trial import split_historical_optimizer
        n, c, s, old = fixture()
        ppo_update(n, c, s, old, batch_for(n, c, s))
        split_historical_optimizer(old, n, c, s, fresh=False)
        old.param_groups[1]["lr"] = .001
        before = {p:deepcopy(st) for p,st in old.state.items()}
        saved = deepcopy(old.state_dict())
        fresh = torch.optim.Adam([*n.parameters(), *c.parameters(), s])
        restore_ppo_optimizer(fresh, saved, n, c, s)
        split_official_optimizer(fresh, n, c, s, fresh=False)
        self.assertEqual([g["role"] for g in fresh.param_groups], ["actor_encoder", "critic", "log_std"])
        self.assertEqual([g["lr"] for g in fresh.param_groups], [POLICY_LR, .001, SCALE_LR])
        self.assertEqual(fresh.param_groups[0]["warmup_remaining"], MIGRATION_WARMUP)
        for p, st in before.items():
            for k, v in st.items():
                self.assertTrue(torch.equal(v, fresh.state[p][k]))
        start_weights = [p.detach().clone() for p in [*n.parameters(), s]]
        for left in range(MIGRATION_WARMUP - 1, -1, -1):
            stats = ppo_update(n, c, s, fresh, batch_for(n, c, s))
            self.assertTrue(stats["critic_only"])
            self.assertEqual(stats["warmup_rollouts_remaining"], left)
            snapshot = deepcopy(fresh.state_dict())
            restore_ppo_optimizer(fresh, snapshot, n, c, s)
            split_official_optimizer(fresh, n, c, s, fresh=False)
            self.assertEqual(fresh.param_groups[0]["warmup_remaining"], left)
            for p, old_weight in zip([*n.parameters(), s], start_weights, strict=True):
                self.assertTrue(torch.equal(p, old_weight))
                self.assertTrue(torch.equal(fresh.state[p]["step"], before[p]["step"]))
        stats = ppo_update(n, c, s, fresh, batch_for(n, c, s))
        self.assertFalse(stats["critic_only"])
        self.assertGreater(stats["max_actor_head_change"], 0)
        self.assertGreater(fresh.state[s]["step"], before[s]["step"])

    def test_std_bounds_on_legacy_migration_native_resume_and_adam_minibatches(self):
        n, c, s, opt = fixture()
        with torch.no_grad():
            s[:15].fill_(-11.)
            s[15:].fill_(3.)
        split_official_optimizer(opt, n, c, s, fresh=False)
        self.assertAlmostEqual(s[0].item(), math.log(STD_MIN), places=6)
        self.assertAlmostEqual(s[-1].item(), math.log(STD_MAX), places=6)
        saved = deepcopy(opt.state_dict())
        with torch.no_grad():
            s[0] = -7.
            s[-1] = 7.
        restore_ppo_optimizer(opt, saved, n, c, s)
        self.assertAlmostEqual(s[0].item(), math.log(STD_MIN), places=6)
        self.assertAlmostEqual(s[-1].item(), math.log(STD_MAX), places=6)
        opt.param_groups[0]["warmup_remaining"] = 0
        stats = ppo_update(n, c, s, opt, batch_for(n, c, s))
        self.assertGreaterEqual(stats["min_action_std"], STD_MIN - 1e-7)
        self.assertLessEqual(stats["max_action_std"], STD_MAX + 1e-7)
        for bad in (float("nan"), float("inf"), 0., .01000001):
            broken = deepcopy(saved)
            broken["param_groups"][1]["lr"] = bad
            with self.assertRaises(ValueError):
                restore_ppo_optimizer(opt, broken, n, c, s)

    def test_minibatch_kl_rejects_before_next_adam_and_restores_seed_moments(self):
        n,c,s,opt = fixture()
        split_official_optimizer(opt,n,c,s,fresh=False)
        opt.param_groups[0]["warmup_remaining"] = 0
        batch = batch_for(n,c,s)
        baseline = deepcopy((n, c, s, opt))
        rng = torch.get_rng_state()
        original = torch.expm1
        calls = 0
        def force_second_kl(log_ratio):
            nonlocal calls
            calls += 1
            return original(log_ratio) + (.04 if calls == 2 else 0.)
        with patch.object(torch, "expm1", side_effect=force_second_kl):
            result = ppo_update(n,c,s,opt,batch)
        reject, = result["rejected_ppo_candidates"]
        self.assertEqual(reject["reason"],"minibatch_kl")
        self.assertEqual(reject["discarded_minibatches"],1)
        self.assertGreater(reject["minibatch_kl"],.025)
        self.assertIsNone(reject["exact_kl"])
        n0,c0,s0,opt0=baseline
        opt0.param_groups[0]["lr"] /= 2
        opt0.param_groups[2]["lr"] /= 2
        torch.set_rng_state(rng)
        ppo_update(n0,c0,s0,opt0,batch)
        for p,q in zip([*n.parameters(), *c.parameters(), s], [*n0.parameters(), *c0.parameters(), s0], strict=True):
            self.assertTrue(torch.equal(p,q))
            for key,v in opt.state[p].items():
                self.assertTrue(torch.equal(v,opt0.state[q][key]))


    def test_v2_upgrade_preserves_moments_rates_and_existing_warmup(self):
        n, c, s, old = fixture()
        ppo_update(n, c, s, old, batch_for(n, c, s))
        split_official_optimizer(old, n, c, s, fresh=False)
        old.param_groups[0].update(schedule=PREVIOUS_SPLIT_MODE, lr=4.37e-6)
        old.param_groups[1]["lr"] = 7e-4
        old.param_groups[2]["lr"] = PREVIOUS_SCALE_LR
        for remaining, historical_rate in ((2, PREVIOUS_SCALE_LR), (0, 4.1e-5), (1, 3e-10)):
            old.param_groups[2]["lr"] = historical_rate
            checkpoint = deepcopy(old.state_dict())
            checkpoint["param_groups"][0]["warmup_remaining"] = remaining
            n2, c2, s2, opt = fixture()
            restore_ppo_optimizer(opt, checkpoint, n2, c2, s2)
            split_official_optimizer(opt, n2, c2, s2, fresh=False)
            self.assertEqual(opt.param_groups[0]["schedule"], MODE)
            self.assertEqual(opt.param_groups[0]["warmup_remaining"], remaining)
            self.assertEqual([g["lr"] for g in opt.param_groups],
                             [4.37e-6, 7e-4, min(SCALE_LR, max(SCALE_LR_MIN, historical_rate))])
            for key, state in opt.state_dict()["state"].items():
                for field, v in state.items():
                    torch.testing.assert_close(v, checkpoint["state"][key][field], rtol=0, atol=0)
            opt.param_groups[2]["lr"] = SCALE_LR / 8
            restore_ppo_optimizer(opt, deepcopy(opt.state_dict()), n2, c2, s2)
            split_official_optimizer(opt, n2, c2, s2, fresh=False)
            self.assertEqual(opt.param_groups[0]["warmup_remaining"], remaining)
            self.assertEqual(opt.param_groups[2]["lr"], SCALE_LR / 8)
            for bad in (SCALE_LR_MIN/2, SCALE_LR*1.001, float("nan"), float("inf")):
                invalid = deepcopy(opt.state_dict())
                invalid["param_groups"][2]["lr"] = bad
                with self.assertRaises(ValueError):
                    restore_ppo_optimizer(opt, invalid, n2, c2, s2)

    def test_real_scale_only_rejections_preserve_actor_rate_across_repeated_rollouts(self):
        n, c, s, opt = fixture()
        split_official_optimizer(opt, n, c, s, fresh=False)
        opt.param_groups[0]["warmup_remaining"] = 0
        n.requires_grad_(False)
        rejections = 0
        for _ in range(4):
            batch = batch_for(n, c, s)
            dist = distribution(n, s, batch, slice(None))
            with torch.no_grad():
                # Score a rare but valid tail action. The sampled KL is sensitive to
                # exploration variance even though the entire policy mean is fixed.
                batch["raw_action"] = dist.mean + 5 * dist.stddev
                batch["old_log_prob"] = dist.log_prob(batch["raw_action"])
                batch["advantage"].zero_()
            old_actor_rate, old_scale_rate = opt.param_groups[0]["lr"], opt.param_groups[2]["lr"]
            stats = ppo_update(n, c, s, opt, batch)
            self.assertEqual(stats["mean_shift_kl"], 0.)
            self.assertEqual(stats["mean_only_kl"], 0.)
            self.assertAlmostEqual(stats["mean_std_before"], float(dist.stddev[0].double().mean()), places=8)
            self.assertEqual(stats["learning_rate"], old_actor_rate)
            self.assertGreaterEqual(stats["next_learning_rate"], old_actor_rate)
            self.assertEqual(stats["proposed_log_std_lr"], old_scale_rate)
            self.assertGreater(stats["next_log_std_lr"], 0.)
            self.assertLessEqual(stats["next_log_std_lr"], 3e-4)
            self.assertLessEqual(stats["next_learning_rate"], POLICY_LR_MAX)
            for attempt in stats["rejected_ppo_candidates"]:
                self.assertEqual(attempt["backtrack_groups"], ["log_std"])
                self.assertLess(attempt["mean_shift_kl"], 1e-10)  # Same weights at different matrix multiplication batch shapes.
                self.assertGreater(attempt["scale_only_kl"], 0.)
            if stats["rejected_ppo_candidates"]:
                rejections += len(stats["rejected_ppo_candidates"])
                self.assertLess(stats["next_log_std_lr"], old_scale_rate)
                self.assertEqual(stats["next_log_std_lr"], stats["accepted_log_std_lr"])
            restore_ppo_optimizer(opt, deepcopy(opt.state_dict()), n, c, s)
        self.assertGreaterEqual(rejections, 2)

    def test_29d_scale_kl_bound_with_amplified_v2_moments_and_both_signs(self):
        for sign in (-1, 1):
            n, c, s, opt = fixture()
            split_official_optimizer(opt, n, c, s, fresh=False)
            opt.param_groups[0].update(schedule=PREVIOUS_SPLIT_MODE, warmup_remaining=0)
            opt.param_groups[2]["lr"] = PREVIOUS_SCALE_LR
            # An old, mature Adam accumulator just after a nonzero gradient.
            # |m|=.1, v=.001 yields >3 nominal steps on the first new step.
            opt.state[s] = dict(step=torch.tensor(10000.), exp_avg=torch.full_like(s, sign * .1),
                                exp_avg_sq=torch.full_like(s, .001))
            restored = deepcopy(opt.state_dict())
            restore_ppo_optimizer(opt, restored, n, c, s)
            split_official_optimizer(opt, n, c, s, fresh=False)
            n.requires_grad_(False)
            batch = batch_for(n, c, s)
            batch["advantage"].zero_()
            start = s.detach().clone()
            with patch("simulation.isaaclab.stair_train.ENTROPY_COEFFICIENT", 0.):
                stats = ppo_update(n, c, s, opt, batch)
            delta = (s.detach() - start).double()
            self.assertTrue(torch.allclose(delta, torch.full_like(delta, -sign * MAX_LOG_STD_CHANGE), atol=2e-7, rtol=0))
            analytic = 29 * .5 * (math.expm1(-2 * delta[0]) + 2 * delta[0])
            self.assertAlmostEqual(stats["scale_only_kl"], analytic, places=10)
            self.assertLess(stats["scale_only_kl"], .00105)
            self.assertAlmostEqual(stats["scale_only_kl"], stats["post_update_exact_kl"], delta=2e-6)

    def test_gaussian_decomposition_matches_joint_kl_with_mean_and_scale_changes(self):
        from simulation.policy.training_prep.ppo_rollout import raw_action_distribution
        from torch.distributions import kl_divergence
        old_mu = torch.randn((13, 29), dtype=torch.float64)
        new_mu = old_mu + .007 * torch.randn_like(old_mu)
        old_log = torch.linspace(-3.8, -2.3, 29, dtype=torch.float64)
        new_log = old_log + torch.linspace(-.006, .006, 29, dtype=torch.float64)
        shift = gaussian_shift(old_mu, new_mu, old_log, new_log)
        old = raw_action_distribution(old_mu, old_log)
        exact = kl_divergence(old, raw_action_distribution(new_mu, new_log)).mean().item()
        mean_only = kl_divergence(old, raw_action_distribution(new_mu, old_log)).mean().item()
        self.assertAlmostEqual(shift["mean_shift_kl"] + shift["scale_only_kl"], exact, places=12)
        self.assertAlmostEqual(shift["mean_only_kl"], mean_only, places=12)

    def test_exception_after_adam_restores_all_rng_parameters_and_moments(self):
        from simulation.isaaclab import stair_train
        n, c, s, opt = fixture()
        split_official_optimizer(opt, n, c, s, fresh=False)
        opt.param_groups[0]["warmup_remaining"] = 0
        ppo_update(n, c, s, opt, batch_for(n, c, s))
        batch = batch_for(n, c, s)
        params = [*n.parameters(), *c.parameters(), s]
        weights = [p.detach().clone() for p in params]
        state = deepcopy(opt.state_dict())
        cpu, python, numpy = torch.get_rng_state(), random.getstate(), np.random.get_state()
        native_fit = stair_train.fit_ppo
        def interrupted(*args):
            native_fit(*args)
            random.random()
            np.random.uniform()
            torch.rand(1)
            raise FloatingPointError("injected after tentative Adam steps")
        with patch.object(stair_train, "fit_ppo", side_effect=interrupted):
            with self.assertRaises(FloatingPointError):
                ppo_update(n, c, s, opt, batch)
        self.assertTrue(torch.equal(cpu, torch.get_rng_state()))
        self.assertEqual(python, random.getstate())
        current_np = np.random.get_state()
        np.testing.assert_array_equal(numpy[1], current_np[1])
        self.assertEqual(numpy[2:], current_np[2:])
        for p, w in zip(params, weights, strict=True):
            self.assertTrue(torch.equal(p, w))
        restored = opt.state_dict()
        self.assertEqual(restored["param_groups"], state["param_groups"])
        for key, st in restored["state"].items():
            for field, value in st.items():
                self.assertTrue(torch.equal(value, state["state"][key][field]))
