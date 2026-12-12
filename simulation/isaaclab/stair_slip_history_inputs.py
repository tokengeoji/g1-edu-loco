# Author: Codex (IIC)
"""Extract original per-case PPO innovations and physical states from sealed rollout archives."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def prepare(study):
    out = study / "replay-inputs"
    out.mkdir(exist_ok=True)
    cases = [r for r in json.loads((study / "inventory.json").read_text()) if r["outcome"] == "loaded_foot_slip"]
    if len(cases) != 94:
        raise ValueError("Expected 94 distinct nominal slips")
    for row in sorted(cases, key=lambda r: r["rollout"], reverse=True):
        path = out / f"{row['rollout']:04d}.npz"
        meta = path.with_suffix(".json")
        if meta.exists():
            if digest(path) != json.loads(meta.read_text())["cache_sha256"]:
                raise ValueError(f"Broken replay cache {path}")
            continue
        receipt = Path(row["receipt"])
        if digest(receipt) != row["receipt_sha256"]:
            raise ValueError(f"Changed receipt {receipt}")
        manifest = json.loads(receipt.read_text())
        ref = manifest["lanes"][15]
        if (ref["slot"], ref["course"], ref["rise_m"], ref["going_m"], ref["outcome"]) != (15, "up", .05, .26, "loaded_foot_slip"):
            raise ValueError("Unexpected historical condition or endpoint")
        data = receipt.parent / manifest["dataset"]["path"]
        ckpt = Path(manifest["checkpoint_path"])
        if digest(data) != manifest["dataset"]["sha256"] or digest(ckpt) != row["checkpoint_sha256"]:
            raise ValueError("Changed physical archive or source checkpoint")
        with np.load(data, allow_pickle=False) as arc:
            a = arc["action_slot"] == 15
            p = arc["physics_slot"] == 15
            cols = {k:arc[k][a] for k in ("action_episode_tick", "action_command", "action_depth_history_sha256",
                                           "action_raw_action", "action_behavior_mean")}
            cols.update({k:arc[k][p] for k in ("physics_accepted_tick", "physics_torso_pose", "physics_q", "physics_foot_pose",
                                                "physics_ascent_levels")})
        if (not np.array_equal(cols["physics_accepted_tick"], np.arange(1, 1+ref["accepted_ticks"]))
                or not np.array_equal(cols["action_episode_tick"], 10*np.arange(ref["policy_steps"]))):
            raise ValueError("Noncontiguous or incomplete original trajectory")
        np.savez_compressed(path, **cols)
        rest = manifest["reset_metadata"]["reset_deltas"]
        info = dict(rollout=row["rollout"], original_slot=15, original_width=len(manifest["lanes"]),
                    checkpoint=str(ckpt), checkpoint_sha256=row["checkpoint_sha256"], receipt=str(receipt),
                    receipt_sha256=row["receipt_sha256"], dataset_sha256=manifest["dataset"]["sha256"],
                    behavior_policy_sha256=manifest["behavior_policy_sha256"], behavior_log_std=manifest["behavior_log_std"],
                    seed=manifest["seed"], course=ref["course_geometry"], original_lane_y_m=ref["lane_world_y_m"],
                    reset_delta=None if rest is None else rest[15], initial=ref["initial_state"],
                    endpoint_tick=ref["accepted_ticks"], endpoint=ref["outcome"], cache_sha256=digest(path))
        tmp = meta.with_suffix(".tmp")
        tmp.write_text(json.dumps(info, allow_nan=False))
        tmp.replace(meta)
    print(f"Sealed replay inputs for {len(cases)} sampled episodes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    prepare(p.parse_args().study)
