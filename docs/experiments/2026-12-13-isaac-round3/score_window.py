"""Summarize a fixed number of accepted physical PPO updates and the strict 75-condition endpoint."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import statistics
import sys

os.environ.update(G1_STAIR_MATERIAL_PHASE="1", G1_STAIR_SLIP_ESTIMATOR="material-displacement-v2")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-12-13-isaac-round1"))
from score_panel import score


def json_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def read_fixed(run, index):
    traces = run / "training" / "partial-traces"
    entries = json_lines(traces / "all-rollouts/index.jsonl")
    panels = {}
    for protocol, prefix, suffix in (("nominal", "update", "-primary"), ("v5", "random-speed-entry-v5", "")):
        start = f"{run.name}/{prefix}-{index:08d}-"
        picks = [x for x in entries if x["status"] == "recorded" and x["policy_mode"] == "student_mean"
                 and x["run_id"].startswith(start) and len(x["run_id"]) == len(start) + 12 + len(suffix)
                 and x["run_id"].endswith(suffix)]
        if len(picks) != 1:
            raise ValueError(f"{run.name} at {index}: expected exactly one {protocol} fixed panel, got {len(picks)}")
        archive = picks[0]
        receipt = traces / archive["receipt_path"]
        meta = json.loads(receipt.read_bytes())
        if any("training_contact_profile" in lane["support"] for lane in meta["lanes"]):
            raise ValueError("Fixed panel recorded training contact grace")
        result = score(receipt)
        assert result["dataset_sha256"] == archive["dataset_sha256"]
        assert result["receipt_sha256"] == archive["receipt_sha256"]
        assert result["checkpoint_sha256"] == archive["checkpoint_sha256"]
        full_course = [lane["course_geometry"] for lane in meta["lanes"]]
        result["geometry_commands_sha256"] = sha256(json.dumps(full_course, sort_keys=True).encode()).hexdigest()
        for lane, cell in zip(meta["lanes"], result["cells"], strict=True):
            sup = lane["support"]
            hit = sup.get("forbidden_contact") or {}
            cell["ascent_first_tread_side_terminal"] = (lane["course"] in {"up","continuous"}
                and lane["outcome"] == "foot_side_collision" and hit.get("surface") == "iic_tread_1")
            cell["four_down"] = int(sup["descent_levels"] == 4)
        result["ascent_first_tread_side_terminal"] = sum(row["ascent_first_tread_side_terminal"] for row in result["cells"])
        panels[protocol] = result
    assert panels["nominal"]["checkpoint_sha256"] == panels["v5"]["checkpoint_sha256"]
    return panels


def collect(run, start, end):
    td = run / "training"
    items = []
    for path in (td / "progress.previous.jsonl", td / "progress.jsonl"):
        if path.exists():
            items.extend(json_lines(path))
    by_index = {}
    for event in items:
        idx = event.get("ppo_updates", -1)
        if event.get("event") == "ppo_update" and start < idx <= end:
            if idx in by_index and by_index[idx] != event:
                raise ValueError(f"Conflicting update at {idx}")
            by_index[idx] = event
    expected = list(range(start + 1, end + 1))
    if sorted(by_index) != expected:
        raise ValueError(f"Update window is incomplete: {sorted(by_index)}")
    steps = []
    for idx in expected:
        event = by_index[idx]
        if event["optimizer_steps_this_update"] < 1 or sum(event["episode_outcomes"].values()) != 75:
            raise ValueError(f"Missing accepted step or native lanes at {idx}")
        archived = event["episode_archive"]
        receipt_bytes = (td / "partial-traces" / archived["receipt_path"]).read_bytes()
        if sha256(receipt_bytes).hexdigest() != archived["receipt_sha256"]:
            raise ValueError(f"Sampled receipt changed at {idx}")
        meta = json.loads(receipt_bytes)
        samples = meta["dataset"]["streams"]["action"]["rows"]
        if (meta["policy_mode"] != "ppo_sample" or len(meta["lanes"]) != 75
                or samples != sum(lane["policy_steps"] for lane in meta["lanes"])):
            raise ValueError(f"Native sampled action count disagrees at {idx}")
        if steps and event["transitions"] - steps[-1]["transitions"] != samples:
            raise ValueError(f"Native transition counter disagrees at {idx}")
        row = {k:event[k] for k in (
            "ppo_updates","transitions","optimizer_steps","optimizer_steps_this_update","episode_outcomes",
            "mean_slot_return","learning_rate","accepted_log_std_lr","mean_action_std","post_update_exact_kl",
            "value_loss","symmetry_evaluated_rows","symmetry_coefficient","collection_wall_s","transitions_per_second")}
        row.update(rollout_samples=samples, rejected_candidates=len(event["rejected_ppo_candidates"]),
                   sampled_receipt_sha256=archived["receipt_sha256"])
        steps.append(row)
    totals = Counter()
    for row in steps:
        totals.update(row["episode_outcomes"])
    return dict(run=run.name, start_update=start, end_update=end, accepted_updates=len(steps),
                optimizer_steps=sum(r["optimizer_steps_this_update"] for r in steps),
                collected_transitions=sum(r["rollout_samples"] for r in steps),
                rejected_ppo_candidates=sum(r["rejected_candidates"] for r in steps),
                sampled_episodes=len(steps)*75, sampled_terminal_reasons=dict(totals),
                collection_wall_s_median=statistics.median(r["collection_wall_s"] for r in steps),
                sampled_mean_return=statistics.mean(r["mean_slot_return"] for r in steps),
                per_update=steps, fixed=read_fixed(run,end))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("start", type=int)
    cli.add_argument("end", type=int)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result = collect(args.run.resolve(), args.start, args.end)
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
