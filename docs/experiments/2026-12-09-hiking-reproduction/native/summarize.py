# Author: Codex (IIC)
"""Validate native queue origins and summarize guarded PT starts from preserved run folders."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def rows(raw):
    summaries = []
    for p in sorted(raw.glob("*/joints.json")):
        directory = p.parent
        joint = json.loads(p.read_text())
        meta = json.loads((directory / "diagnostic.json").read_text())
        event = joint.get("rejected") or {}
        terrain = joint.get("initial_terrain") or {}
        with np.load(directory / "trace.npz", allow_pickle=False) as record:
            n = len(record["raw_action"]) if "raw_action" in record else 0
            row = dict(run_id=directory.name, case=meta["case"], result=joint["result"],
                       active_tile=terrain.get("origin_tile_type"), inferences=n,
                       accepted_physics_steps=joint["accepted_physics_steps"],
                       rejection_phase=event.get("phase"), rejection_field=event.get("field"),
                       joint=event.get("joint"), value=event.get("value"), lower=event.get("lower"),
                       upper=event.get("upper"), reject_sim_s=event.get("time_s"), error=joint.get("error"))
            if n:
                assert record["policy_observation"].shape == (n, 5376)
                assert record["raw_action"].shape == (n, 29)
                sources = record["delayed_source_physics_step"]
                raw_requests = record["request_rad"]
                order = [meta["native_joint_names"].index(name) for name in joint["joint_names"]]
                signs = np.array([-1 if name.startswith("waist_") else 1 for name in joint["joint_names"]])
                initial = np.array(meta["reset_request_after_native_rad"])[order] * signs
                source_values = np.concatenate((initial[None], raw_requests))
                assert sources.shape == record["delayed_rad"].shape
                assert np.all(sources >= -1)
                assert np.all(sources <= np.arange(len(sources))[:, None])
                np.testing.assert_array_equal(source_values[sources+1, np.arange(29)], record["delayed_rad"])
                assert np.isfinite(record["policy_observation"]).all() and np.isfinite(record["raw_action"]).all()
                profile = meta["terrain_profile_dx_z_m"]
                if meta["case"] != "author":
                    assert terrain["origin_tile_type"] == "pyramid_stairs_inv"
                    assert profile[-1][1] > profile[0][1]
                row.update(initial_forward_command=meta["first_command"][0],
                           initial_yaw_command=meta["first_command"][2],
                           ascent_profile_dz_m=profile[-1][1] - profile[0][1],
                           initial_delayed_reset_axes=int(np.sum(sources[0] == -1)))
            summaries.append(row)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = rows(args.raw)
    with (args.output / "trials.csv").open("w", newline="") as table:
        writer = csv.DictWriter(table, fieldnames=list(dict.fromkeys(k for row in result for k in row)))
        writer.writeheader()
        writer.writerows(result)
    digest_lines = []
    for p in sorted(args.raw.rglob("*")):
        if p.is_file():
            digest_lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(args.raw)}\n")
    (args.output / "sha256.txt").write_text("".join(digest_lines))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
