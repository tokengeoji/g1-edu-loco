# Author: Codex (IIC)
"""Audit the common PPO start and pair the fixed-child and curriculum-child frozen evaluations."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_entry_evaluation_score import counts, grade
from simulation.isaaclab.stair_episode_archive import file_sha256
from simulation.isaaclab.stair_train import replace_json


def read_primary(training, report, work):
    doc = json.loads(report.read_text())
    spec = doc["command_experiment"]
    expected = dict(mode="random-speed-entry-v1", seed=31001, rollout=0)
    raw = doc["raw"]
    path = training / "partial-traces" / raw["receipt_path"]
    source = json.loads(path.read_text())
    if (spec != expected or doc["trials"] != 75 or source["checkpoint_sha256"] != doc["checkpoint_sha256"]
            or source["policy_mode"] != "student_mean"):
        raise ValueError("Wrong matched evaluation")
    # Primary's evaluation summary stores the sealed receipt, per-lane targets
    # and raw phases. Reconstruct the common scorer's envelope from those records.
    with np.load(path.parent / source["dataset"]["path"]) as data:
        slot = data["action_slot"]
        phase = data["action_entry_phase"]
        phase_counts = [dict(Counter(x.decode() for x in phase[slot == l["slot"]])) for l in source["lanes"]]
    meta = dict(**spec, targets_m_s=[l["course_geometry"]["speed_targets_m_s"] for l in source["lanes"]],
                phase_decisions=phase_counts)
    folder = work / f"matched-primary-{doc['ppo_updates']}"
    folder.mkdir(exist_ok=True)
    replace_json(folder / "verified.json", dict(arm=spec["mode"], rollout=0, update=doc["ppo_updates"], seed=spec["seed"],
                 optimizer_steps=0, checkpoint_sha256=doc["checkpoint_sha256"], actor_sha256=source["behavior_policy_sha256"],
                 receipt=str(path), receipt_sha256=raw["receipt_sha256"], dataset_sha256=raw["dataset_sha256"],
                 command_experiment=meta))
    return grade(folder)


def compare(left, right):
    paired = list(zip(left, right, strict=True))
    if len(paired) != 75 or not all(a["slot"] == b["slot"] for a, b in paired):
        raise ValueError("Unpaired frozen condition slots")
    matches = {field: sum(a[field] == b[field] for a, b in paired) for field in
               ("initial_physics_sha256","initial_body_sha256","initial_depth_sha256","config_sha256")}
    if any(matches[field] != 75 for field in ("initial_physics_sha256","initial_body_sha256","config_sha256")):
        raise ValueError("Initial physical state, observation, or course did not pair")
    both = [(a,b) for a,b in paired if a["first_stair_observed"] and b["first_stair_observed"]]
    return dict(initial_matches=matches, both_reached=len(both),
                first_collision_avoided=sum(a["first_collision"] and not b["first_collision"] for a,b in both),
                first_collision_introduced=sum(not a["first_collision"] and b["first_collision"] for a,b in both),
                first_support_gained=sum(not a["stable_first_support"] and b["stable_first_support"] for a,b in paired),
                first_support_lost=sum(a["stable_first_support"] and not b["stable_first_support"] for a,b in paired))


def training_pair(fixed_control, training, report):
    source = json.loads(fixed_control.read_text())
    paths = [Path(source["receipt"])]
    expected_id = f"/rollout-{source['rollout']:08d}-primary"
    entries = [json.loads(line) for line in (training/"partial-traces/all-rollouts/index.jsonl").read_text().splitlines()]
    primary = [record for record in entries if record["run_id"].endswith(expected_id) and record["status"] == "recorded"
               and record["checkpoint_sha256"] == source["parent_sha256"] and record["policy_mode"] == "ppo_sample"]
    if len(primary) != 1:
        raise ValueError("Expected a single archived stochastic primary sibling")
    paths.append(training/"partial-traces"/primary[0]["receipt_path"])
    features = []
    for path in paths:
        manifest = json.loads(path.read_text())
        raw = path.parent / manifest["dataset"]["path"]
        if (file_sha256(raw) != manifest["dataset"]["sha256"] or file_sha256(path) != path.parent.name
                or manifest["checkpoint_sha256"] != source["parent_sha256"] or manifest["seed"] != source["seed"]
                or manifest["policy_mode"] != "ppo_sample"):
            raise ValueError("PPO behavior archive differed")
        with np.load(raw) as data:
            first = data["action_episode_tick"] == 0
            if not np.array_equal(data["action_slot"][first], np.arange(75)):
                raise ValueError("Missing initial stochastic decisions")
            features.append(dict(start=[l["initial_state"] for l in manifest["lanes"]], command=data["action_command"][first],
                                 body=data["action_body_history"][first], depth=data["action_depth_history_sha256"][first],
                                 raw=data["action_raw_action"][first], mean=data["action_behavior_mean"][first],
                                 rows=len(first), episodes=len(manifest["lanes"])))
    old,new=features
    epsilon_delta = (old["raw"]-old["mean"]) - (new["raw"]-new["mean"])
    exact = lambda x,y: int(np.all((x==y).reshape(75,-1),axis=1).sum())
    item = dict(parent_sha256=source["parent_sha256"], rollout=source["rollout"], seed=source["seed"],
                fixed_rows=old["rows"], curriculum_rows=new["rows"],
                fixed_episodes=old["episodes"],curriculum_episodes=new["episodes"],
                fixed_adam_steps=source["ppo"]["optimizer_steps"], curriculum_adam_steps=report["optimizer_steps"],
                fixed_receipt=str(paths[0]), curriculum_receipt=str(paths[1]), physically_identical_starts=sum(
                    a==b for a,b in zip(old["start"],new["start"],strict=True)), exact_start_body_rows=exact(old["body"],new["body"]),
                exact_start_depth_rows=exact(old["depth"],new["depth"]),exact_start_mean_rows=exact(old["mean"],new["mean"]),
                exact_start_raw_rows=exact(old["raw"],new["raw"]),max_abs_initial_exploration_residual_difference=float(abs(epsilon_delta).max()))
    if item["physically_identical_starts"]!=75 or item["exact_start_body_rows"]!=75 or abs(epsilon_delta).max()>1e-5:
        raise ValueError("PPO siblings did not start with paired pose and exploration")
    return item


def run(args):
    roots = json.loads((args.control/"train-verified.json").read_text())
    proof = json.loads(args.audit.read_text())
    if proof["parent_sha256"] != roots["parent_sha256"] or proof["child_ppo"] != roots["child_progress"]["ppo_updates"]:
        raise ValueError("PPO siblings differ in parent or update count")
    pairs = {}
    panels = {}
    sources = {}
    for name, target in (("parent", proof["parent_ppo"]), ("curriculum", proof["child_ppo"])):
        digest = proof["parent_sha256"] if name == "parent" else proof["child_sha256"]
        report = args.training/"curriculum-evaluations"/f"{target:08d}-{digest}.json"
        panels[name], sources[name] = read_primary(args.training, report, args.control)
    panels["control"],sources["control"] = grade(args.control/"fixed-231-under-entry")
    for left,right in (("parent","control"),("parent","curriculum"),("control","curriculum")):
        pairs[f"{left}_to_{right}"] = compare(panels[left],panels[right])
    summaries = {}
    for name,rows in panels.items():
        summaries[name] = dict(overall=counts(rows),by_course={k:counts([r for r in rows if r["course"]==k])
                                                              for k in ("up", "down", "continuous")})
    replace_json(args.output,dict(training=training_pair(args.control/"train-verified.json",args.training,proof),
                                  matched=pairs,by_model=summaries,sources=sources))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("training","control","audit","output"):
        parser.add_argument(arg,type=Path)
    run(parser.parse_args())
