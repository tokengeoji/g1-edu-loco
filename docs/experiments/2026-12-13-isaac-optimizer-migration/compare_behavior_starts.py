"""Check the matched first fresh on-policy batch before either optimizer runs."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(run, update):
    traces = run / "training/partial-traces"
    rows = [json.loads(line) for line in (traces / "all-rollouts/index.jsonl").read_text().splitlines()]
    entries = [row for row in rows if row["run_id"].endswith(f"/rollout-{update:08d}-primary")
               and row["status"] == "recorded" and row["policy_mode"] == "ppo_sample"]
    entry, = entries
    receipt = traces / entry["receipt_path"]
    if sha(receipt) != receipt.parent.name:
        raise ValueError("Unsealed collection receipt")
    report = json.loads(receipt.read_text())
    dataset = receipt.parent / report["dataset"]["path"]
    if sha(dataset) != report["dataset"]["sha256"]:
        raise ValueError("Trajectory checksum differs")
    with np.load(dataset, allow_pickle=False) as data:
        slots = data["action_slot"]
        ticks = data["action_episode_tick"]
        first = [np.flatnonzero(slots == i)[0] for i in range(len(report["lanes"]))]
        names = ("action_body_history", "action_command", "action_requested_command", "action_raw_action",
                 "action_behavior_mean", "action_depth_history_sha256")
        initial = {name: data[name][first] for name in names}
        initial["tick"] = ticks[first]
        actions = data["action_raw_action"]
        trajectory = [actions[slots == i] for i in range(len(first))]
    return report, receipt, initial, trajectory


def compare(arms, update):
    a, b = [read(run, update) for run in arms]
    constant = ("checkpoint_sha256", "behavior_policy_sha256", "behavior_log_std", "gait_rule_id", "seed", "policy_mode")
    if any(a[0][k] != b[0][k] for k in constant):
        raise ValueError("The first collection lacks a common parent policy and seed")
    if len(a[0]["lanes"]) != 75 or len(b[0]["lanes"]) != 75:
        raise ValueError("Both arms must contain all 75 conditions")
    lanes = list(zip(a[0]["lanes"], b[0]["lanes"], strict=True))
    keys = ("slot", "course", "rise_m", "going_m")
    if any(any(l[k] != r[k] for k in keys) for l,r in lanes):
        raise ValueError("The two panels have different conditions or lane order")
    return dict(rollout=update, scope="fresh on-policy samples before the first optimizer step in either arm",
                seed=a[0]["seed"], parent=a[0]["checkpoint_sha256"], raw=[str(v[1]) for v in (a,b)],
                trials=len(lanes), exact_initial_state=sum(l["initial_state"] == r["initial_state"] for l,r in lanes),
                initial_exact={k:sum(np.array_equal(x,y) for x,y in zip(a[2][k],b[2][k],strict=True)) for k in a[2]},
                largest_initial_mean_difference=float(np.abs(a[2]["action_behavior_mean"]-b[2]["action_behavior_mean"]).max()),
                largest_initial_action_difference=float(np.abs(a[2]["action_raw_action"]-b[2]["action_raw_action"]).max()),
                full_action_sequence_identical=sum(np.array_equal(x,y) for x,y in zip(a[3],b[3],strict=True)),
                sampled_outcomes=[dict(Counter(row["outcome"] for row in side[0]["lanes"])) for side in (a,b)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=2)
    parser.add_argument("--update", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.runs, args.update), indent=2))
