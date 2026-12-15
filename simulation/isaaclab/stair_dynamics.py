# Author: Codex (IIC)
"""Independent, versioned Isaac drivetrain and support-height controls."""
import os


RESET_PROFILES = ("release", "release_grounded", "unitree_grounded")


def _choice(variable, values, explicit=None):
    selected = os.environ.get(variable, values[0]) if explicit is None else explicit
    if selected not in values:
        raise ValueError(f"{variable} must be one of {values}, got {selected!r}")
    return selected


def configured_reset_profile(explicit=None):
    return _choice("G1_STAIR_RESET_PROFILE", RESET_PROFILES, explicit)


def configured_dynamics():
    return dict(pd="explicit-500hz-v1",
                armature=_choice("G1_STAIR_ARMATURE", ("asset", "release")),
                target_limit=_choice("G1_STAIR_TARGET_LIMIT", ("position-and-slew", "position-only")))


def training_armature_profile():
    return _choice("G1_STAIR_TRAIN_ARMATURE", ("off", "release-v1"))
