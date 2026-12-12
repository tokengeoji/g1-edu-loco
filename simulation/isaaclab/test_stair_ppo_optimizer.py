"""Adaptive rollback, checkpoint migration and fresh-only warm-up contracts."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import torch
from torch import nn

from simulation.isaaclab.stair_train import PPOUpdateRejected, distribution, ppo_update
from simulation.isaaclab.stair_ppo_optimizer import (
    CRITIC_LR, POLICY_LR, WARMUP_ROLLOUTS, finish_adaptive_step, restore_ppo_optimizer, split_official_optimizer,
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
    scale = nn.Parameter(torch.zeros(29))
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
            self.assertTrue(torch.equal(scale.detach(), torch.zeros(29)))
        self.assertFalse(torch.equal(value_before["0.weight"], critic[0].weight))
        self.assertNotIn(scale, opt.state)
        self.assertFalse(ppo_update(net, critic, scale, opt, batch_for(net, critic, scale))["critic_only"])
        self.assertIn(scale, opt.state)

    def test_old_moments_split_and_new_checkpoint_load_exactly(self):
        net, critic, scale, opt = fixture()
        ppo_update(net, critic, scale, opt, batch_for(net, critic, scale))
        old = {p:deepcopy(s) for p,s in opt.state.items()}
        split_official_optimizer(opt, net, critic, scale, fresh=False)
        self.assertEqual(opt.param_groups[0]["warmup_remaining"], 0)
        for p, state in old.items():
            for key, expected in state.items():
                torch.testing.assert_close(opt.state[p][key], expected, rtol=0, atol=0)
        n, c, s, recovered = fixture()
        restore_ppo_optimizer(recovered, deepcopy(opt.state_dict()), n, c, s)
        self.assertEqual(recovered.state_dict()["param_groups"], opt.state_dict()["param_groups"])
        for p, q in zip([*net.parameters(),*critic.parameters(),scale], [*n.parameters(),*c.parameters(),s], strict=True):
            for key in opt.state[p]:
                self.assertTrue(torch.equal(opt.state[p][key], recovered.state[q][key]))

    def test_rejected_candidates_only_change_the_policy_proposal(self):
        n, c, s, opt = fixture()
        split_official_optimizer(opt, n, c, s, fresh=False)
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
        torch.set_rng_state(rng)
        baseline = ppo_update(other_n, other_c, other_s, other_opt, batch)
        self.assertEqual(actual["optimizer_steps"], baseline["optimizer_steps"])
        self.assertEqual(len(actual["rejected_ppo_candidates"]), 1)
        self.assertEqual(actual["learning_rate"], POLICY_LR / 2)
        self.assertEqual(actual["next_learning_rate"], POLICY_LR / 1.5)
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
        finish_adaptive_step(opt, POLICY_LR, .001, .01, [])
        self.assertEqual(opt.param_groups[0]["lr"], POLICY_LR*1.25)
        self.assertEqual(opt.param_groups[1]["lr"], CRITIC_LR)
