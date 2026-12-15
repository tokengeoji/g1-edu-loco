# Author: Codex (IIC)
"""Audit an actual resumed PPO update against its immutable parent and behavior archive."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from simulation.isaaclab.stair_episode_archive import file_sha256
from simulation.isaaclab.stair_random_command import RandomSpeedSchedule


def parameter_change(before, after):
    if not before or before.keys() != after.keys():
        raise ValueError("Parameter inventories differ")
    deltas = [(after[k] - value).double() for k, value in before.items()]
    if any(not torch.isfinite(delta).all() for delta in deltas):
        raise ValueError("Nonfinite trained parameter")
    return {"changed_tensors": sum(int(torch.any(delta != 0)) for delta in deltas), "total_tensors": len(deltas),
            "max_abs_delta": max(delta.abs().max().item() for delta in deltas)}


def audit(parent, child, receipt_path):
    old, new = [torch.load(p, weights_only=True, map_location="cpu") for p in (parent, child)]
    previous, updated = old["progress"], new["progress"]
    activation = updated["training_command_curriculum"]
    identity = file_sha256(parent)
    doc = json.loads(receipt_path.read_text())
    raw = receipt_path.parent / doc["dataset"]["path"]
    if (identity != activation["parent_sha256"] or updated["ppo_updates"] != activation["parent_update"] + 1
            or previous["ppo_updates"] + 1 != updated["ppo_updates"] or doc["checkpoint_sha256"] != identity
            or file_sha256(receipt_path) != receipt_path.parent.name or file_sha256(raw) != doc["dataset"]["sha256"]
            or doc["policy_mode"] != "ppo_sample" or doc["status"] != "recorded"):
        raise ValueError("Parent, policy, rollouts, or curriculum identity differs")
    spec = doc["lanes"][0]["course_geometry"]["command_experiment"]
    if (spec["mode"] != activation["mode"] or spec["rollout"] != updated["rollouts_attempted"]
            or any(lane["course_geometry"]["command_experiment"] != spec for lane in doc["lanes"])):
        raise ValueError("Rollout source mismatch")
    schedule = RandomSpeedSchedule(len(doc["lanes"]), spec["seed"], spec["rollout"])
    with np.load(raw, allow_pickle=False) as data:
        slots, ticks = data["action_slot"], data["action_episode_tick"]
        body, commands, requests = data["action_body_history"], data["action_command"], data["action_requested_command"]
        actual_actions, mean = data["action_raw_action"], data["action_behavior_mean"]
        if (not np.array_equal(body[:, 69:72], commands) or not np.isfinite(data["action_old_log_prob"]).all()
                or np.array_equal(actual_actions, mean) or len(commands) != updated["transitions"] - previous["transitions"]):
            raise ValueError("Archived data are not the recorded stochastic PPO transitions")
        for t in np.unique(ticks):
            which = ticks == t
            if not np.array_equal(requests[which], schedule.requested(int(t))[slots[which]]):
                raise ValueError("Unexpected speed request")
        phases = Counter(x.decode() for x in data["action_entry_phase"])
        reasons = Counter(x.decode() for x in data["action_entry_reason"])
        vx = requests[requests[:, 0] > 0, 0]
        corrected = int(np.any(np.abs(commands - requests) > 1e-6, axis=1).sum())
    changes = {}
    for group in ("actor", "encoder"):
        selected = [{k: v for k, v in weights["mean_policy"].items() if k.startswith(group + ".")}
                    for weights in (old, new)]
        changes[group] = parameter_change(*selected)
    changes["critic"] = parameter_change(old["critic"], new["critic"])
    changes["log_std"] = parameter_change({"log_std": old["log_std"]}, {"log_std": new["log_std"]})
    steps = updated["optimizer_steps"] - previous["optimizer_steps"]
    if steps <= 0 or any(not group["changed_tensors"] for group in changes.values()):
        raise ValueError("No PPO step or unchanged trainable group")
    return dict(parent_ppo=previous["ppo_updates"], child_ppo=updated["ppo_updates"],
                parent_sha256=identity, child_sha256=file_sha256(child), optimizer_steps=steps,
                stochastic_transitions=len(slots), parameters=changes, command_experiment=spec,
                moving_requested_vx_range_m_s=[float(vx.min()), float(vx.max())],
                modified_command_decisions=corrected, phase_decisions=phases, command_reasons=reasons,
                outcomes=Counter(lane["outcome"] for lane in doc["lanes"]), receipt=str(receipt_path),
                receipt_sha256=receipt_path.parent.name, dataset_sha256=doc["dataset"]["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("parent", "child", "receipt"):
        parser.add_argument(arg, type=Path)
    arguments = parser.parse_args()
    print(json.dumps(audit(arguments.parent, arguments.child, arguments.receipt), indent=2, allow_nan=False))
