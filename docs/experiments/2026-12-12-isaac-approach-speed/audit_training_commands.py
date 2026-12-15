# Author: Codex (IIC)
"""Audit recorded command columns for precisely the main rollout consumed by each PPO update."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from simulation.isaaclab.stair_command import FORWARD_INTERVALS, OPERATOR_CLOCK_PROTOCOL


def audit(training, stop):
    events = {}
    for path in (training / "progress.previous.jsonl", training / "progress.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get("event") == "ppo_update" and row["ppo_updates"] <= stop:
                events[row["ppo_updates"]] = row
    root = training / "partial-traces"
    run = training.parent.name
    index = {}
    for line in (root / "all-rollouts/index.jsonl").read_text().splitlines():
        entry = json.loads(line)
        match = re.fullmatch(re.escape(run) + r"/rollout-(\d+)-primary", entry["run_id"])
        if match and int(match[1]) <= stop:
            n = int(match[1])
            if n in index:
                raise ValueError("Duplicate training rollout ID")
            index[n] = entry
    if set(index) != set(range(1, stop + 1)) or set(events) != set(index):
        raise ValueError("Incomplete or mismatched update and primary rollout history")
    histogram = Counter()
    lanes = 0
    per_rollout = sha256()
    for n in sorted(index):
        item, event = index[n], events[n]
        path = root / item["receipt_path"]
        receipt_bytes = path.read_bytes()
        rec = json.loads(receipt_bytes)
        if (sha256(receipt_bytes).hexdigest() != item["receipt_sha256"]
                or item["dataset_sha256"] != rec["dataset"]["sha256"]
                or item["run_id"] != rec["run_id"] or rec["status"] != "recorded"
                or item["policy_mode"] != "ppo_sample" or rec["policy_mode"] != "ppo_sample"
                or event["rollout_retries"] != 0 or event["rollouts_attempted"] != n):
            raise ValueError(f"Unmatched primary training provenance at update {n}")
        if not all(l["course_geometry"]["command_protocol"] == OPERATOR_CLOCK_PROTOCOL for l in rec["lanes"]):
            raise ValueError(f"Unexpected command protocol at update {n}")
        # NumPy reads and verifies the embedded ZIP CRC for these columns. The other streams are not opened.
        with np.load(path.parent / rec["dataset"]["path"], allow_pickle=False) as raw:
            cmd, ticks, slots = raw["action_command"], raw["action_episode_tick"], raw["action_slot"]
        counts = np.bincount(slots, minlength=len(rec["lanes"]))
        if not np.array_equal(counts, [l["policy_steps"] for l in rec["lanes"]]):
            raise ValueError(f"Missing action records in update {n}")
        expected = np.zeros_like(cmd)
        for start, end in FORWARD_INTERVALS:
            expected[(ticks >= start) & (ticks < end), 0] = .5
        if not np.array_equal(cmd, expected):
            raise ValueError(f"Recorded command differs from the operator clock at update {n}")
        values, freq = np.unique(cmd[:, 0], return_counts=True)
        histogram.update(dict(zip(map(float, values), map(int, freq))))
        lanes += len(rec["lanes"])
        per_rollout.update(bytes.fromhex(item["receipt_sha256"]))
        per_rollout.update(sha256(cmd.tobytes()).digest())
        if sum(histogram.values()) != event["transitions"]:
            raise ValueError(f"Transitions and command count differ after update {n}")
    return dict(first_update=1, last_update=stop, updates=len(index), missing_primary_rollouts=0,
                episodes=lanes, policy_mode="ppo_sample", total_applied_action_rows=sum(histogram.values()),
                forward_command_m_s_counts=dict(sorted(histogram.items())), lateral_and_yaw_always_zero=True,
                all_raw_commands_match_operator_clock=True, input_source=str(root / "all-rollouts/index.jsonl"),
                archive_receipt_and_command_digest=per_rollout.hexdigest(),
                coverage="Every primary rollout that produced updates in this range. Repeated fixed-policy evaluations and confirmation runs excluded.",
                verification="Every receipt SHA-256, run ID, policy mode and recorded dataset hash matched the index. "
                             "Action command, tick and slot arrays were read with ZIP CRC verification. "
                             "Per-lane policy steps and cumulative optimizer transition counts matched. "
                             "Other archive columns were not rehashed.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("training", type=Path)
    cli.add_argument("--through", type=int, required=True)
    cli.add_argument("--output", type=Path, required=True)
    a = cli.parse_args()
    a.output.write_text(json.dumps(audit(a.training, a.through), indent=2) + "\n")
