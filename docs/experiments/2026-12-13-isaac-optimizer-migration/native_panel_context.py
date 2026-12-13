# Author: Codex (IIC)
"""Identify real on-policy training input receipts and before/after evaluation configuration differences."""
import argparse
import json
from pathlib import Path
import time
from hashlib import file_digest


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def training_inputs(run,a,b):
    out=run/"training";partial=out/"partial-traces"
    updates={v["ppo_updates"]:v for p in out.glob("progress*.jsonl") for v in lines(p) if v.get("event")=="ppo_update" and a<=v["ppo_updates"]<=b}
    log={v["run_id"]:v for v in lines(partial/"all-rollouts/index.jsonl")}
    stages=[]
    for u in range(a+1,b+1):
        row=updates[u]; idx=row["rollouts_attempted"]
        m=log[f"{run.name}/rollout-{idx:08d}-primary"]
        receipt=partial/m["receipt_path"]
        assert sha(receipt)==m["receipt_sha256"]
        meta=read(receipt); dataset=receipt.parent/meta["dataset"]["path"]
        assert meta["policy_mode"]==m["policy_mode"]=="ppo_sample" and meta["status"]=="recorded"
        assert sha(dataset)==meta["dataset"]["sha256"]==m["dataset_sha256"]
        n=sum(l["policy_steps"] for l in meta["lanes"])
        assert n==row["transitions"]-updates[u-1]["transitions"] and len(meta["lanes"])==75
        stages.append(dict(ppo_update=u,rollout=idx,training_decisions=n,
            optimizer=row.get("optimizer_schedule","legacy-single-Adam"),critic_only=row.get("critic_only",False),
            policy_lr=row["learning_rate"],exact_kl=row["post_update_exact_kl"],behavior_checkpoint_sha256=meta["checkpoint_sha256"],
            behavior_policy_sha256=meta["behavior_policy_sha256"],training_receipt=str(receipt),training_receipt_sha256=sha(receipt),
            training_dataset_sha256=m["dataset_sha256"]))
    return stages


def geometry_context(old,new):
    a,b=[read(src["receipt"])["lanes"] for src in (old,new)]
    shifts={}
    defaults=0
    for x,y in zip(a,b,strict=True):
        left=x["course_geometry"];right=y["course_geometry"]
        fields=sorted(k for k in set(left)|set(right) if k not in left or k not in right or left[k]!=right[k])
        label=",".join(fields) or "none"
        shifts[label]=shifts.get(label,0)+1
        if dict({"reward_profile":"legacy"},**left)==dict({"reward_profile":"legacy"},**right):
            defaults+=1
    return dict(changed_top_level_fields_by_lane_count=shifts,
                course_configs_equal_with_missing_reward_profile_interpreted_as_legacy=defaults,attempts=len(a))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("audit",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    src=read(args.audit)
    stages=training_inputs(args.run,src["before"],src["after"])
    out=dict(description="Consecutive independently collected training rollouts; published evaluation seeds are fixed but pre/post optimize on different batches.",
        training_inputs=stages,config_differences={})
    while True:
        src=read(args.audit)
        for mode,phase in src["phases"].items():
            if "after" in phase and mode not in out["config_differences"]:
                out["config_differences"][mode]=geometry_context(phase["before"],phase["after"])
        tmp=args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(out,allow_nan=False,indent=2)+"\n");tmp.replace(args.output)
        if len(out["config_differences"])==2:
            break
        time.sleep(30)
