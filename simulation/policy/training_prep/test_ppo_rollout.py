# Author: Codex (IIC)
"""Analytical fixtures for terminal/reset separation and raw-action likelihood."""
import unittest

import torch

from simulation.policy.training_prep.ppo_rollout import raw_action_distribution, stair_gae


class RolloutTest(unittest.TestCase):
    def test_terminal_invalid_reset_and_collector_cut(self):
        # Column 0 rejects a candidate after a valid action then starts a fresh episode.
        # Column 1 has an invalid reset then a live collector cut with successor V=4.
        nan = float("nan")
        r = torch.tensor([[1., nan], [-3., 2.], [5., 1.]])
        v = torch.tensor([[2., nan], [3., 1.], [4., 2.]])
        vn = torch.tensor([[3., nan], [nan, 2.], [nan, 4.]])
        terminal = torch.tensor([[False, False], [True, False], [True, False]])
        valid = torch.tensor([[True, False], [True, True], [True, True]])
        a, ret = stair_gae(r, v, vn, terminal, valid, gae_lambda=1.)
        torch.testing.assert_close(ret, torch.tensor([[-2., 0.], [-3., 7.], [5., 5.]]))
        torch.testing.assert_close(a, torch.tensor([[-4., 0.], [-6., 6.], [1., 3.]]))
        a, _ = stair_gae(r, v, vn, terminal, valid, gae_lambda=0.)
        self.assertEqual(a[0, 0].item(), 2.)
        with self.assertRaises(ValueError):
            stair_gae(r, v, vn, torch.zeros_like(terminal), valid)

    def test_probability_in_actor_coordinates(self):
        mu = torch.zeros((3, 29), dtype=torch.float64)
        sigmas = torch.linspace(0.04, 0.06, 29, dtype=torch.float64)
        distribution = raw_action_distribution(mu, sigmas.log())
        sample = mu + sigmas
        expected = -(0.5 + sigmas.log() + 0.5 * torch.log(torch.tensor(2*torch.pi, dtype=mu.dtype))).sum()
        torch.testing.assert_close(distribution.log_prob(sample), expected.expand(3))
