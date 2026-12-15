# Author: Codex (IIC)
"""Grade saved-state continuations, retaining the historical endpoint and restored trajectory evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path

from simulation.isaaclab.stair_slip_history_inputs import digest
from simulation.isaaclab.stair_train import replace_json


def summarize(study):
    src={r["rollout"]:r for r in json.loads((study/"cases-index.json").read_text())}
    rows=[]
    for path in sorted((study/"restored-endpoint-material-displacement-v2").glob("*.json")):
        r=json.loads(path.read_text())
        source=src[r["rollout"]]
        if (r["checkpoint_sha256"],r["source_dataset_sha256"],r["cutoff_tick"],r["historical_category"]) != (
                source["checkpoint_sha256"],source["dataset_sha256"],source["accepted_ticks"],source["category"]):
            raise ValueError("Restored state and historical source identifiers disagree")
        if r["historical_category"] not in ("neither","post_only") or r["detector"]!="material-displacement-v2":
            raise ValueError("Material detector already rejected the archived prefix")
        if digest(Path(r["raw"]))!=r["raw_sha256"] or not r["reached_old_end"]:
            raise ValueError("Unsealed physical trajectory")
        if r["safe_complete"] != (r["outcome"]=="complete") or r["continued_ticks"]<0:
            raise ValueError("Invalid branch terminal")
        max_velocity_error=max(r["source_state_readback_max_abs"][key] for key in ("foot_vel","torso_vel"))
        coordinates={k:r["source_state_readback_max_abs"][k] for k in ("root","q","dq","torque","torso_pose","foot_pose")}
        witness=r["support"].get("slip_violation")
        rows.append(dict(rollout=r["rollout"],category=r["historical_category"],source_checkpoint_sha256=r["checkpoint_sha256"],
                         original_endpoint_tick=r["cutoff_tick"],branch_terminal_tick=r["end_tick"],outcome=r["outcome"],
                         additional_physical_ticks=r["continued_ticks"],first_stable_support=r["first_stable_support"],
                         all_four_ordered=r["four_ordered"],safe_complete=r["safe_complete"],terminal_slip_witness=witness,
                         pose_q_dq_torque_readback=coordinates,max_derived_velocity_error=max_velocity_error,receipt=str(path),raw_sha256=r["raw_sha256"]))
    stats={}
    for category in ("all","neither","post_only"):
        part=[r for r in rows if category=="all" or r["category"]==category]
        required=33 if category=="all" else (32 if category=="neither" else 1)
        stats[category]=dict(completed=len(part),required=required,
                             first_stable_support=sum(r["first_stable_support"] for r in part),all_four_ordered=sum(r["all_four_ordered"] for r in part),
                             safe_complete=sum(r["safe_complete"] for r in part),outcomes=dict(Counter(r["outcome"] for r in part)))
    result=dict(method="Regraded complete accepted prefix through historical endpoint; physical continuation from exact archived state and original actor, command clocks, histories, verified CUDA exploration. PhysX contact warm-start caches are unavailable.",
                historical_episodes=94,material_rejects_by_historical_endpoint=61,material_admits_at_historical_endpoint=33,
                all_admitted_reruns_complete=len(rows)==33,continued=stats,rows=rows)
    positive_file=study/"material-positive-prefixes"/"audit.json"
    if positive_file.exists():
        positive=json.loads(positive_file.read_text())["proof"]
        forced={p["rollout"] for p in positive}
        admitted={r["rollout"] for r in src.values() if r["category"] in ("neither","post_only")}
        if (len(positive)!=61 or len(forced)!=61 or len(admitted)!=33 or forced & admitted
                or set(src)!=(forced|admitted) or not {r["rollout"] for r in rows}<=admitted):
            raise ValueError("Historical positive and continuation sources must partition all 94 exactly once")
        for witness in positive:
            if digest(Path(witness["path"]))!=witness["sha256"] or witness["outcome"]!="loaded_foot_slip":
                raise ValueError("Unverified positive corrected guard replay")
        obs=positive+rows
        def grade(part):
            return dict(graded=len(part),first_stable_support=sum(x["first_stable_support"] for x in part),
                        ordered_four=sum(x["all_four_ordered"] for x in part),
                        safe_complete=sum(x["safe_complete"] for x in part),outcomes=dict(Counter(x["outcome"] for x in part)))
        result["original_complete_prefixes"]=dict(**grade(positive),proof_sha256=digest(positive_file),proof=str(positive_file))
        result["graded_historical_sources"]=dict(**grade(obs),cohort=94,
                original_cases_awaiting_physical_continuation=len(src)-len(obs),
                interpretation="The first 61 terminate on measured archived contact; the admitted 33 use exact archived accepted endpoint plus a measured, physically simulated continuation with unarchived solver caches.")
    replace_json(study/"restored-endpoint-comparison.json",result)
    if "graded_historical_sources" in result:
        replace_json(study/"source-cohort-comparison.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    args=p.parse_args()
    summarize(args.study)
