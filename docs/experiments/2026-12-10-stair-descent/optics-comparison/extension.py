# Author: Codex (IIC)
"""Complete the corrected-camera 240-condition matrix and 14 approach controls without rerunning identical trials."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import shutil
from pathlib import Path

from matrix import HERE, ROOT, SOURCE_BASE, Trial, XML, json, run_stage, sha, write_json

CAMS = "45561a650437ccc6306856ec910702844a939f03adc8e478483fc8bf14fa9c9a"
SOURCES = {"expanded":"stair-descent-expanded-1210/expanded", "phaseup":"first-foot-approach-1210/ascent",
           "phasedown":"first-foot-approach-1210/descent"}


def design(args):
    rows = []
    for stage, src in SOURCES.items():
        p = args.runs / src / "stage-results.json"
        for r in json.loads(p.read_text())["records"]:
            assert r["status"]=="VALID"
            use = None
            if stage=="expanded" and r["run_id"].startswith("exp-approach60-h150-"):
                use = "down60/" + r["run_id"]
            if stage.startswith("phase") and r["approach"]==.85:
                use = "uphold/hold-h050-s1000" if stage=="phaseup" else "down/down-h050-s1000"
            new = Trial(**{**{f:r[f] for f in Trial.__dataclass_fields__}, "stage":stage, "reference":src+"/"+r["run_id"]})
            rows.append(dict(trial=asdict(new),reuse=use))
    assert len(rows)==254 and sum(r["reuse"] is not None for r in rows)==12
    write_json(args.plan, dict(registered_utc=datetime.now(timezone.utc).isoformat(), base=SOURCE_BASE,
              camera_sha256=CAMS, comparison="240 expanded + 14 approach historical cases; 230+12 new corrected, 12 shared controls",
              historical_stages_sha256={k:sha(args.runs / loc / "stage-results.json") for k,loc in SOURCES.items()},
              corrected_base_plan_sha256=sha(args.runs / "stair-optics-scalar-1210/plan.json"),rows=rows))


def run(args):
    plan = json.loads(args.plan.read_text())
    orig = args.runs / "stair-optics-scalar-1210"
    assert sha(orig/"plan.json")==plan["corrected_base_plan_sha256"]
    meta = json.loads((orig/"sources.json").read_text())
    for key, original in meta["original_files"].items():
        assert sha(ROOT/key)==meta["changed_sha256"].get(key,original), key
    assert sha(ROOT/"simulation/policy/stair_depth.py")==CAMS
    args.output.mkdir(parents=True,exist_ok=False)
    for name in ("sources.json","episode_trace.py","stair_depth.py"):
        shutil.copyfile(orig/name,args.output/name)
    shutil.copyfile(args.plan,args.output/"extension-plan.json")
    shutil.copyfile(__file__,args.output/"extension.py")
    args.source_commit = json.loads((orig/"down/stage-results.json").read_text())["source_commit"]
    for stage in SOURCES:
        rows = [Trial(**row["trial"]) for row in plan["rows"] if row["trial"]["stage"]==stage and not row["reuse"]]
        run_stage(rows,args,sha(args.plan),terrain="stairs" if stage=="phaseup" else "stairs_down")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("register","run"))
    p.add_argument("runs",type=Path)
    p.add_argument("--plan",type=Path,default=HERE/"extension-plan.json")
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--xml",type=Path,default=XML)
    p.add_argument("--output",type=Path)
    p.add_argument("--workers",type=int,default=18)
    args=p.parse_args()
    (design if args.action=="register" else run)(args)
