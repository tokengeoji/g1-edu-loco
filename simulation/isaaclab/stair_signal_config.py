# Author: Codex (IIC)
"""Independently selectable reward and GAE comparisons for staged Stair experiments."""
import os


def canonical_profile(raw, default, choices):
    """Canonical comma-separated selection; defaults are standalone, never implicit add-ons."""
    tokens = [item.strip() for item in raw.split(",")]
    if tokens == [default]:
        return default
    if len(set(tokens)) != len(tokens) or any(t not in choices for t in tokens):
        raise ValueError(f"Invalid profile {raw!r}; expected {default!r} or distinct members of {choices}")
    return ",".join(name for name in choices if name in tokens)


def reward_profile():
    return canonical_profile(os.environ.get("G1_STAIR_REWARD_PROFILE", "legacy"), "legacy",
                             ("all-support-ankle-v1", "deadline-v1"))


def ppo_discount():
    value = float(os.environ.get("G1_STAIR_DISCOUNT", "1.0"))
    if value not in (1., .99):
        raise ValueError("Expected a supported Stair PPO discount (1.0 or 0.99)")
    return value
