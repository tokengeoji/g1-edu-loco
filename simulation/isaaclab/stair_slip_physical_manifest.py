# Author: Codex (IIC)
"""Build a SHA-256 index for all physical safety comparisons without transferring large model/trace files."""
import argparse
import json
from pathlib import Path

from simulation.isaaclab.stair_slip_history_inputs import digest
from simulation.isaaclab.stair_train import replace_json


def record(receipt, default):
    r=json.loads(receipt.read_text())
    if "raw" in r:
        raw=Path(r["raw"])
        expected=r["raw_sha256"]
    elif "archive" in r:
        raw=Path(r["archive"])
        expected=r["archive_sha256"]
    else:
        sub=Path(r[default])
        met=json.loads(sub.read_text())
        if digest(sub)!=r["receipt_sha256"]: raise ValueError("Archive receipt digest mismatch")
        raw=sub.parent/met["dataset"]["path"]
        expected=r["dataset_sha256"]
    if digest(raw)!=expected: raise ValueError("Raw trajectory digest mismatch")
    return dict(receipt=str(receipt),receipt_sha256=digest(receipt),raw=str(raw),raw_bytes=raw.stat().st_size,raw_sha256=expected)


def assemble(study):
    names=("prior-twist-v1","material-displacement-v2")
    records={}
    for arm in names:
        path=study/f"historical-{arm}"
        records["from_reset_"+arm]=[record(x,None) for x in sorted(path.glob("*.json"))]
        for label,key,selector in (("frozen_75","receipt",f"frozen-{arm}/verified.json"),
                                   ("native_265","replay_receipt",f"native-265-{arm}/verified.json")):
            records[label+"_"+arm]=[record(x,key) for x in study.glob(selector)]
    for arm,start in ((names[1],"endpoint"),(names[0],"preceding-boundary")):
        records["restored_"+start+"_"+arm]=[record(x,None) for x in sorted((study/f"restored-{start}-{arm}").glob("*.json"))]
    summary={}
    for name in ("historical-comparison.json","source-cohort-comparison.json","frozen-detector-comparison.json",
                 "frozen-trajectory-comparison.json","frozen-finish-point-verification.json","frozen-dual-rule-prefixes.json",
                 "frozen-prior-repeat.json","original-cuda-exploration/summary.json","standard-advance-equivalence.json",
                 "material-positive-prefixes/audit.json","branch-state-reconstruction/audit.json","audit-summary.json"):
        p=study/name
        if p.exists(): summary[name]=dict(file=str(p),sha256=digest(p),bytes=p.stat().st_size)
    replace_json(study/"physical-trace-manifest.json",dict(arms=records,scores=summary))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    assemble(p.parse_args().study)
