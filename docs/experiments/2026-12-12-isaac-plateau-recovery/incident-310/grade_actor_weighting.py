# Author: Codex (IIC)
"""Score frozen PPO310 actors using archived gait, contact, schedule and material displacement replay."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import runpy
import sys

import numpy as np

METRICS = ("reached", "first_collision", "stable_first", "legacy_safe", "material_verified_safe",
           "material_violation_on_prefix", "censored_legacy_slip")


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def checked(panel, expected_sha):
    from simulation.isaaclab.stair_entry_evaluation_score import grade
    from simulation.isaaclab.stair_contact_motion import LEGACY, MATERIAL
    cells, source = grade(panel)
    assert source["checkpoint_sha256"] == expected_sha
    assert (source["seed"], source["rollout"], source["update"], source["arm"]) == (31001, 0, 310, "random-speed-entry-v3")
    meta, samples = motion["load_selected"](source, list(range(75)))
    rows = []
    targets = source["command_experiment"]["targets_m_s"]
    for cell, lane in zip(cells, meta["lanes"], strict=True):
        i = cell["slot"]
        assert i == lane["slot"] == len(rows)
        support = lane["support"]
        trajectory = samples[i]
        replay = motion["loaded_witness"](trajectory, meta, lane["accepted_ticks"])
        old, new = [replay[m]["first_violation"] for m in (LEGACY, MATERIAL)]
        success = cell["safe_complete"]
        assert success == lane["success"]
        if success:
            assert all(support[k] is None for k in ("gait_violation","forbidden_contact","slip_violation"))
            assert not support["route_exit_observed"] and support["stopped_s"] >= 1.0
            assert lane["course"] == "down" or support["ascent_levels"] == 4
            assert lane["course"] == "up" or support["descent_levels"] == 4
            assert lane["course"] != "continuous" or support["upper_crossed_s"] is not None
        censored = cell["outcome"] == "loaded_foot_slip" and new is None
        terminal = "censored_at_legacy_slip" if censored else cell["outcome"]
        if new:
            terminal = "material_slip_on_recorded_prefix"
        rows.append(dict(slot=i, course=cell["course"], rise_m=cell["rise_m"], going_m=cell["going_m"],
            reached=cell["first_stair_observed"], first_collision=cell["first_collision"],
            stable_first=cell["stable_first_support"], legacy_safe=success, material_verified_safe=success and new is None,
            material_violation_on_prefix=new is not None, censored_legacy_slip=censored, legacy_terminal=cell["outcome"],
            material_prefix_class=terminal, return_sum=cell["reward"], first_contact_tick=cell["first_contact_tick"],
            first_support_tick=cell["first_support_tick"], ascent=support["ascent_levels"], descent=support["descent_levels"],
            first_legacy_slip_tick=None if old is None else old["accepted_tick"], first_material_slip_tick=None if new is None else new["accepted_tick"],
            first_material_slip_foot=None if new is None else new["foot"], stop_s=support["stopped_s"],
            initial_hashes=dict(physics=cell["initial_physics_sha256"], actor_body=cell["initial_body_sha256"],
                actor_depth=cell["initial_depth_sha256"], course_config=cell["config_sha256"],
                geometry=json_sha(lane["course_geometry"]["geometry"]), operator_targets=json_sha(targets[i]),
                initial_actor_command=json_sha(trajectory["action_command"][0].tolist()))))
    assert len({(r["course"], r["rise_m"], r["going_m"]) for r in rows}) == 75
    assert sum(r["legacy_safe"] for r in rows) >= sum(r["material_verified_safe"] for r in rows)
    proof = {k:source[k] for k in ("receipt", "checkpoint_sha256", "receipt_sha256", "dataset_sha256", "actor_sha256","seed","rollout","update","arm")}
    raw = Path(source["receipt"]).parent / meta["dataset"]["path"]
    proof.update(raw_path=str(raw), raw_bytes=raw.stat().st_size, checkpoint_path=meta["checkpoint_path"])
    return dict(provenance=proof, rows=rows)


def groups(rows):
    from simulation.isaaclab.stair_course import HAZARDS
    scored = {}
    for name in ("all", "up", "down", "continuous"):
        group = [r for r in rows if name in ("all", r["course"])]
        terminals = Counter(r["legacy_terminal"] for r in group)
        scored[name] = dict(attempts=len(group), **{k:sum(r[k] for r in group) for k in METRICS},
            first_collision_per_reached=[sum(r["first_collision"] for r in group), sum(r["reached"] for r in group)],
            mean_original_return=float(np.mean([r["return_sum"] for r in group])) if group else None,
            terminal_counts=dict(terminals), hazard_counts={h:terminals[h] for h in sorted(HAZARDS)},
            material_prefix_classes=dict(Counter(r["material_prefix_class"] for r in group)))
    return scored


def uphill_focus(rows):
    row, = [r for r in rows if (r["course"], r["rise_m"], r["going_m"]) == ("up", .05, .26)]
    return dict(attempts=1, first_stable=int(row["stable_first"]), four_up=int(row["ascent"] == 4),
                legacy_safe=int(row["legacy_safe"]), material_safe=int(row["material_verified_safe"]),
                terminal=row["legacy_terminal"])


def compare(control, weighted):
    pairs = list(zip(control["rows"], weighted["rows"], strict=True))
    assert all(all(a[k] == b[k] for k in ("slot","course","rise_m","going_m")) for a,b in pairs)
    match = lambda a, b: {k:v == b["initial_hashes"][k] for k,v in a["initial_hashes"].items()}
    matched = [match(a,b) for a,b in pairs]
    common = [i for i,m in enumerate(matched) if all(m.values())]
    fields = [k for k in pairs[0][0] if k not in ("initial_hashes","slot","course","rise_m","going_m")]
    return dict(attempts=len(pairs), control=groups(control["rows"]), weighted=groups(weighted["rows"]),
        provenance={"control":control["provenance"], "weighted":weighted["provenance"]},
        initial_exact_match={k:sum(m[k] for m in matched) for k in matched[0]},
        operator_schedule="Verified each recorded requested command against the shared seed and rollout at its decision tick. Gate-modified actor commands after reset may differ.",
        material_scope="Original endpoints from strict legacy termination. Cleared legacy-only slip terminals are censored. Material-safe requires a complete 1 s bilateral stop, all ordered supports, no legacy hazard and no reconstructed material slip.",
        exact_initial_match_subset={arm:groups([pairs[i][idx] for i in common])
                                    for idx,arm in enumerate(("control","weighted"))},
        exact_initial_match_subset_n=len(common),
        uphill_5cm_26cm={"control":uphill_focus(control["rows"]), "weighted":uphill_focus(weighted["rows"])},
        paired={k:{"both":sum(a[k] and b[k] for a,b in pairs), "control_only":sum(a[k] and not b[k] for a,b in pairs),
                   "weighted_only":sum(b[k] and not a[k] for a,b in pairs)} for k in METRICS},
        terminal_switches=dict(Counter(a["legacy_terminal"]+" -> "+b["legacy_terminal"] for a,b in pairs)),
        lanes=[dict(slot=a["slot"],course=a["course"],rise_m=a["rise_m"],going_m=a["going_m"],initial_match=matched[i],
                    control={k:a[k] for k in fields},weighted={k:b[k] for k in fields}) for i,(a,b) in enumerate(pairs)])


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--native-training", type=Path)
    p.add_argument("--arm",choices=["control","weighted"])
    p.add_argument("--compare", action="store_true")
    args=p.parse_args()
    sys.path.insert(0,str(args.source.resolve()))
    from simulation.isaaclab.stair_ppo_recovery_trial import primary_panel
    from simulation.isaaclab.stair_train import replace_json
    motion=runpy.run_path(str(args.source/"docs/experiments/2026-12-12-isaac-plateau-recovery/ppo/paired-downhill.py"))
    folder=args.experiment.resolve()
    if args.native_training:
        arm, _, native = primary_panel(folder, args.native_training, 310, 31001)
        graded=checked(arm, native["checkpoint_sha256"])
        result=groups(graded["rows"])
        assert result["all"]["legacy_safe"]==native["safe_completions"]
        assert result["all"]["first_collision"]==native["first_collisions"]
        replace_json(folder/"native-scorer-check.json", dict(summary=result,provenance=graded["provenance"]))
    elif args.arm:
        fit=json.loads((folder/"actor-weighting-result.json").read_text())["fits"]
        label={"control":"uniform_transition","weighted":"equal_episode_actor"}[args.arm]
        graded=checked(folder/("frozen-"+args.arm),fit[label]["checkpoint"]["sha256"])
        graded["summary"]=groups(graded["rows"])
        replace_json(folder/("scored-"+args.arm+".json"),graded)
    elif args.compare:
        arms=[json.loads((folder/("scored-"+a+".json")).read_text()) for a in ("control","weighted")]
        fit=json.loads((folder/"actor-weighting-result.json").read_text())["fits"]
        for record, name in zip(arms,("uniform_transition","equal_episode_actor"),strict=True):
            assert record["provenance"]["checkpoint_sha256"]==fit[name]["checkpoint"]["sha256"]
        replace_json(folder/"frozen-optimizer-comparison.json",compare(*arms))
    else:
        p.error("Specify --native-training, --arm, or --compare.")
