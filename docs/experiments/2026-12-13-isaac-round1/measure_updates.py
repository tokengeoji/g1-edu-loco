"""Report accepted native PPO steps and their sampled 75-lane trajectories from signed archives."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
import math
from pathlib import Path

from simulation.isaaclab.stair_first_contact import analyze


def sha256(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def score_update(training, result):
    archive = result["episode_archive"]
    receipt = training / "partial-traces" / archive["receipt_path"]
    evidence = json.loads(receipt.read_text())
    dataset = receipt.parent / evidence["dataset"]["path"]
    if (sha256(receipt) != archive["receipt_sha256"]
            or evidence["checkpoint_sha256"] != archive["checkpoint_sha256"]
            or evidence["behavior_policy_sha256"] != archive["behavior_policy_sha256"]
            or sha256(dataset) != archive["dataset_sha256"] or evidence["dataset"]["sha256"] != archive["dataset_sha256"]):
        raise ValueError(f"Inconsistent signed rollout {receipt}")
    lanes = evidence["lanes"]
    outcomes = Counter(lane["outcome"] for lane in lanes)
    if (evidence["policy_mode"] != "ppo_sample" or evidence["status"] != "recorded"
            or outcomes != result["episode_outcomes"] or len(lanes) != 75
            or {lane["slot"] for lane in lanes} != set(range(75))
            or len({(lane["course"], lane["going_m"], lane["rise_m"]) for lane in lanes}) != 75):
        raise ValueError("Unmatched rollout population")
    by_course = {}
    first_contacts = analyze(receipt)
    for lane, contact in zip(lanes, first_contacts, strict=True):
        kind = lane["course"]
        geometry = lane["course_geometry"]
        row = by_course.setdefault(kind, dict(attempts=0, reached=0, first_collision=0, safe=0, horizons_s=set()))
        row["attempts"] += 1
        complete = lane["outcome"] == "complete"
        row["safe"] += int(complete)
        row["reached"] += contact["first_stair_contact_observed"]
        row["first_collision"] += contact["collision_on_first_stair_contact"]
        row["horizons_s"].add(geometry["horizon_s"])
        if (geometry["gait_rule_id"] != result["gait_rule_id"] or lane["gait_rule_id"] != result["gait_rule_id"]
                or (complete and (lane["terminal_cause"] != "complete" or lane["batch_cut"]
                                  or lane["support"]["bilateral_stop_contact_s"] < geometry["finish_hold_s"]
                                  or (kind != "down" and lane["support"]["ascent_levels"] != 4)
                                  or (kind != "up" and lane["support"]["descent_levels"] != 4)))):
            raise ValueError("Inconsistent terminal rule")
    for row in by_course.values():
        row["horizons_s"] = sorted(row["horizons_s"])
    metrics = {name:result[name] for name in ("ppo_updates", "optimizer_schedule", "optimizer_steps",
               "optimizer_steps_this_update", "transitions", "critic_only", "learning_rate", "next_learning_rate",
               "accepted_log_std_lr", "next_log_std_lr", "critic_lr", "min_action_std", "mean_action_std",
               "max_action_std", "value_loss", "post_update_exact_kl", "mean_slot_return", "training_contact_profile",
               "reward_profile", "gait_rule_id")}
    shift = {key:result[key] for key in ("mean_shift_kl", "mean_only_kl", "scale_only_kl",
                                         "max_log_std_change", "proposed_log_std_lr") if key in result}
    return dict(**metrics, **shift, training_command=result["command_experiment"]["mode"],
                sampled_outcomes=dict(outcomes), sampled_by_course=by_course,
                rejected_attempts=result["rejected_ppo_candidates"], behavior_checkpoint=archive["checkpoint_sha256"],
                receipt=str(receipt), receipt_sha256=archive["receipt_sha256"],
                data_path=str(dataset), dataset_sha256=archive["dataset_sha256"])


def measure(run, start, stop):
    with (run/"training/progress.jsonl").open() as source:
        rows = [score_update(run/"training", row) for row in map(json.loads, source)
                if row.get("event") == "ppo_update" and start <= row["ppo_updates"] <= stop]
    if [r["ppo_updates"] for r in rows] != list(range(start, stop + 1)):
        raise ValueError("Missing or duplicated update within the requested range")
    return dict(run=str(run), updates=rows, target_kl=.01,
                theoretical_scale_only_kl_by_uniform_delta={
                    str(d):29*(d+.5*math.expm1(-2*d)) for d in (.02, -.02, .006, -.006)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("start", type=int)
    parser.add_argument("stop", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(measure(args.run, args.start, args.stop), indent=2)+"\n")
