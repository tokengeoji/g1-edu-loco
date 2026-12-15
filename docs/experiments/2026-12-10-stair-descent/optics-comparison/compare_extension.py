# Author: Codex (IIC)
"""Score all expanded scalar runs vs the historical optics and vs their scalar nominal controls."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from statistics import median

from compare import EVENTS, HERE, inspect, read, write
from extension import SOURCES


def summary(rows, base):
    groups = defaultdict(list)
    for r in rows:
        if r["cohort"]=="expanded":
            groups[r["height_mm"],r["variant"]].append(r)
    out = []
    for (mm, variant), group in groups.items():
        assert sorted(r["seed"] for r in group)==list(range(1000,1010))
        c = dict(height_mm=mm,variant=variant,n=10)
        for prefix in ("scalar","historical"):
            k = prefix+"_success"
            c[k] = sum(r[k] for r in group)
            deltas, scalar_vs_hist = [], []
            for r in group:
                nominal = int(base[mm,r["seed"]][k])
                r[prefix+"_nominal_success"] = nominal
                delta = r[k]-nominal
                deltas.append(delta)
                r[prefix+"_vs_nominal_delta"] = delta
                scalar_vs_hist.append(r["scalar_success"]-r["historical_success"])
            c[prefix+"_nominal_success"] = sum(r[prefix+"_nominal_success"] for r in group)
            c[prefix+"_gained_vs_nominal"] = deltas.count(1)
            c[prefix+"_lost_vs_nominal"] = deltas.count(-1)
            if prefix=="scalar":
                c["scalar_gained_vs_historical"] = scalar_vs_hist.count(1)
                c["scalar_lost_vs_historical"] = scalar_vs_hist.count(-1)
                leave_one = [(sum(deltas)-x)/9 for x in deltas]
                c["scalar_minus_nominal_leave_one_seed_out_min"] = round(min(leave_one),4)
                c["scalar_minus_nominal_leave_one_seed_out_max"] = round(max(leave_one),4)
            outcomes = Counter(r[prefix+"_outcome"] for r in group)
            for name in ("hardware_limit_exceeded","incomplete_descent","course_exit","time_limit","fall"):
                c[prefix+"_"+name] = outcomes[name]
            for event in EVENTS:
                feet = Counter(r[f"{prefix}_{event}_foot"] for r in group)
                for side in ("left","right","none","tie"):
                    c[f"{prefix}_{event}_{side}"] = feet[side]
        out.append(c)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=8)
    args=p.parse_args()
    scalar=args.runs/"stair-optics-scalar-1210"
    ext=args.runs/"stair-optics-ext-1210"
    plan=read(ext,"extension-plan.json")
    jobs=[]
    for stage in SOURCES:
        new = read(ext/stage,"stage-results.json")["records"]
        assert len(new)==(230 if stage=="expanded" else 6) and all(r["status"]=="VALID" for r in new)
    for item in plan["rows"]:
        trial=item["trial"]
        stage=trial["stage"]
        folder=scalar/item["reuse"] if item["reuse"] else ext/stage/trial["run_id"]
        jobs.append((stage,folder,args.runs/trial["reference"],None))
    with ProcessPoolExecutor(args.workers) as pool:
        rows=list(pool.map(inspect,jobs))
    for r, item in zip(rows,plan["rows"]):
        trial=item["trial"]
        r.update(reference_id=trial["run_id"],reused_corrected_case=item["reuse"],
                 variant=trial["run_id"].split("-")[1] if trial["stage"]=="expanded" else "approach",
                 steps=trial["steps"],going_m=trial["going"],speed_m_s=trial["speed"])
    with (args.output/"pairs.csv").open() as f:
        base={(int(r["height_mm"]),int(r["seed"])):r for r in csv.DictReader(f) if r["cohort"]=="down"}
    result=summary(rows,base)
    assert len(result)==24
    write(args.output/"extension-pairs.csv",rows)
    write(args.output/"extension-conditions.csv",result)


if __name__=="__main__":
    main()
