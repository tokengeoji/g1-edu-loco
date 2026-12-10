# Author: Codex (IIC)
"""Rollout math for a finite stair task, before minibatch normalization or PPO updates."""
import torch
from torch.distributions import Independent, Normal


def raw_action_distribution(mean, log_std):
    """Sample and score in actor order before target mapping, clipping and PD."""
    if mean.ndim < 1 or mean.shape[-1] != 29 or log_std.shape != (29,):
        raise ValueError("Expected 29 action means and one learned log standard deviation per axis")
    return Independent(Normal(mean, log_std.exp()), 1)


@torch.no_grad()
def stair_gae(reward, value, next_value, terminal, valid, *, gamma=1.0, gae_lambda=0.95):
    """[time, env] tensors. next_value is from the accepted successor before any reset.

    terminal marks success, guard/fall/exit or the finite task deadline. A collector
    batch boundary within an episode gets the actual successor value. An action that
    caused a rejected candidate is valid and terminal. A failed reset supplies no action.
    Invalid entries must be masked out of every loss and of advantage normalization.
    """
    if reward.ndim != 2 or not reward.is_floating_point() or not reward.shape[0]:
        raise ValueError("Rewards must be a nonempty [time, env] floating-point tensor")
    if any(x.shape != reward.shape or x.device != reward.device for x in (value, next_value, terminal, valid)):
        raise ValueError("Require aligned [time, env] shapes on a single device")
    if value.dtype != reward.dtype or next_value.dtype != reward.dtype:
        raise ValueError("Reward and both values must have the same floating-point type")
    if terminal.dtype != torch.bool or valid.dtype != torch.bool or not (0 <= gamma <= 1 and 0 <= gae_lambda <= 1):
        raise ValueError("Invalid masks or discount parameters")
    continuing = valid & ~terminal
    if not (torch.isfinite(reward[valid]).all() and torch.isfinite(value[valid]).all()
            and torch.isfinite(next_value[continuing]).all()):
        raise ValueError("Nonfinite valid reward, critic value or required bootstrap value")
    zero = torch.zeros_like(value[0])
    delta = reward + gamma * torch.where(continuing, next_value, 0.) - value
    carry = zero
    advantage = torch.empty_like(value)
    for i in reversed(range(len(reward))):
        carry = torch.where(valid[i], delta[i] + gamma * gae_lambda * torch.where(continuing[i], carry, zero), zero)
        advantage[i] = carry
    return advantage, torch.where(valid, value + advantage, 0.)
