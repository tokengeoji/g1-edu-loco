# Author: Codex (IIC)
"""Independently selectable reward and GAE comparisons for staged Stair experiments."""
import os


def reward_profile():
    mode = os.environ.get("G1_STAIR_REWARD_PROFILE", "legacy")
    if mode not in ("legacy", "all-support-ankle-v1", "deadline-v1"):
        raise ValueError(f"Unknown stair reward profile {mode!r}")
    return mode


def ppo_discount():
    value = float(os.environ.get("G1_STAIR_DISCOUNT", "1.0"))
    if value not in (1., .99):
        raise ValueError("Expected a supported Stair PPO discount (1.0 or 0.99)")
    return value
