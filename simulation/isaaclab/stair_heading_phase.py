# Author: Codex (IIC)
"""Bind a change in the straight-walking reward to the exact saved PPO parent."""
import json
import re


HEADING_REWARD_SPEC = dict(
    mode="straight-stair-heading-v1", axis_world_xy=[1., 0.], filter_time_constant_s=.20,
    yaw_deadband_deg=1., yaw_saturation_deg=12., yaw_max_cost_per_s=.10,
    drift_deadband_m=.04, drift_saturation_m=.12, drift_max_cost_per_s=.08,
    sway_deadband_m=.02, sway_saturation_m=.08, sway_max_cost_per_s=.04, peak_decay_time_s=.8,
    command_gate="external straight forward request",
)


def validate_heading_phase(phase, update):
    if (not isinstance(phase, dict) or set(phase) != {"schema", "parent_update", "parent_sha256", "config"}
            or phase["schema"] != 1 or type(phase["parent_update"]) is not int
            or not 0 <= phase["parent_update"] <= update or not isinstance(phase["parent_sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", phase["parent_sha256"]) or phase["config"] != HEADING_REWARD_SPEC):
        raise ValueError("Invalid heading reward phase")


def load_heading_phase(output, progress, checkpoint, file_digest):
    marker = output / "training-heading-reward.json"
    saved = progress.get("training_heading_reward")
    phase = json.loads(marker.read_text()) if marker.is_file() else saved
    if phase is None:
        return None
    validate_heading_phase(phase, progress["ppo_updates"])
    if saved is not None:
        if saved != phase:
            raise ValueError("Heading reward differs from the restored checkpoint")
    elif phase["parent_update"] != progress["ppo_updates"] or phase["parent_sha256"] != file_digest(checkpoint):
        raise ValueError("Heading reward activation requires the saved parent checkpoint")
    return phase
