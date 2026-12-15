# Author: Codex (IIC)
"""Independently repeat three corrected optical-model results and compare all trace bytes."""
import argparse
from datetime import datetime, timezone
import shutil
import subprocess
import sys
from pathlib import Path

from matrix import ROOT, json, sha, write_json

CASES = {"stair-optics-ext-1210/expanded/exp-going30-h150-s1000":"landing_stabilized",
         "stair-optics-scalar-1210/down/down-h150-s1000":"hardware_limit_exceeded",
         "stair-optics-ext-1210/expanded/exp-going25-h050-s1003":"course_exit"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/"selection.json",dict(selected_utc=datetime.now(timezone.utc).isoformat(), cases=CASES))
    shutil.copyfile(__file__,args.output/"repeat.py")
    results=[]
    for ref,outcome in CASES.items():
        old=args.runs/ref
        source=json.loads((old/"manifest.json").read_text())
        assert source["outcome"]==outcome and sha(ROOT/"simulation/policy/stair_depth.py")==source["code_sha256"]["stair_depth.py"]
        new=args.output/old.name
        cmd=list(source["argv"])
        cmd[cmd.index("--output")+1]=str(new.resolve())
        with (args.output/(old.name+".log")).open("x") as log:
            subprocess.run([sys.executable,*cmd],stdout=log,stderr=subprocess.STDOUT,check=True)
            subprocess.run([sys.executable,str(ROOT/"simulation/policy/check_episode.py"),str(new)],stdout=log,stderr=subprocess.STDOUT,check=True)
        meta=json.loads((new/"manifest.json").read_text())
        sans_time={k:v for k,v in source.items() if k not in ("argv","opened_utc")}
        assert all(meta[k]==v for k,v in sans_time.items()) and meta["argv"]==cmd
        data={}
        files=["depth_frames.npz","policy_steps.npz","commands.npz","physics_steps.npz","trajectory.csv","contacts.csv"]
        if outcome=="hardware_limit_exceeded":files.append("rejected_step.json")
        for name in files:
            x,y=sha(old/name),sha(new/name)
            assert x==y,(ref,name)
            data[name]=dict(source_sha256=x,repeat_sha256=y)
        a,b=(json.loads((p/"result.json").read_text()) for p in (old,new))
        del a["session_opened_utc"],b["session_opened_utc"]
        assert a==b
        results.append(dict(source=ref,regenerated=new.name,outcome=outcome,frames=meta["frames"],
                            inferences=meta["inferences"],steps=meta["candidate_steps"],paired_files=data))
    write_json(args.output/"checks.json",results)


if __name__=="__main__":
    main()
