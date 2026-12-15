"""Validate the frozen guard intervention, and run the held-out seed only after its preregistered safety screen."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
from simulation.isaaclab.stair_entry_bilateral_guard import MODE
from replay import run
from screen import holdout_decision
from prefix import compare_before

root=Path(__file__).resolve().parent
sys.path.append(str(root.parent))
from audit import load_arm,paired


def audit(seed):
    torch.set_num_threads(1)
    control=Path((root.parent/str(seed)/"parent311/receipt-path.txt").read_text().strip())
    trial=root/{31001:"physical",71173:"physical-replication",805219:"physical-prospective"}[seed]
    attempt=Path((trial/"receipt-path.txt").read_text().strip())
    a=load_arm(control);b=load_arm(attempt,expected_mode=MODE)
    # Record the true mode in both physical archives. Normalize that single opt-in label for the eligibility check.
    for item in b[1]:
        spec=item["geometry_and_speed_plan"]
        assert spec["command_protocol"]==MODE and spec["command_experiment"]["mode"]==MODE
        spec["command_protocol"]="random-speed-entry-v3"
        spec["command_experiment"]["mode"]="random-speed-entry-v3"
    pair=paired({"v3":a,"bilateral":b},"v3","bilateral")
    assert pair["initial_actions_different_lanes"]==0 and a[0]["checkpoint_sha256"]==b[0]["checkpoint_sha256"]
    causal=run(attempt)
    report=dict(control=a[0],ablation=b[0],pair=pair,native_candidate_replay=causal,
                prefix_alignment=compare_before(control,attempt,causal),
                candidate_camera=json.loads((root.parent/str(seed)/"reset/bilateral-toe-owner-reset.json").read_text()))
    dest=root/{31001:"frozen-audit.json",71173:"frozen-audit-replication.json",805219:"frozen-audit-prospective.json"}[seed]
    dest.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report

def wait_slot():
    quiet_since=None
    while quiet_since is None or time.monotonic()-quiet_since<20:
        workers=[]
        for p in Path("/proc").glob("[0-9]*/cmdline"):
            try:argv=p.read_bytes().split(b"\0")
            except (FileNotFoundError,PermissionError,ProcessLookupError):continue
            if b"simulation.isaaclab.stair_width_evaluation" in argv:workers.append(p)
        free=int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip())
        quiet_since=(quiet_since or time.monotonic()) if not workers and free>=12288 else None
        time.sleep(5)

if __name__=="__main__":
    for measured,next_seed in ((31001,71173),(71173,805219)):
        decision=holdout_decision(audit(measured))
        decision.update(measured_seed=measured,conditional_seed=next_seed)
        label="replication" if next_seed==71173 else "prospective"
        (root/(label+"-screen.json")).write_text(json.dumps(decision,indent=2)+"\n")
        if not decision["eligible"]:
            break
        if next_seed==805219:
            # This command seed is untouched until success on both development seeds.
            wait_slot()
            pin=json.loads((root.parent/"pins/parent311.json").read_text())
            env=dict(os.environ)
            env["PYTHONPATH"]=str(root.parent/"source")+os.pathsep+env.get("PYTHONPATH","")
            with (root/"physical-prospective-baseline.log").open("ab") as out:
                subprocess.run([sys.executable,"-u",str(root.parent/"arm.py"),str(root.parent),str(next_seed),
                                "parent311",pin["path"]],cwd=root.parent/"source",env=env,check=True,
                               stdout=out,stderr=subprocess.STDOUT)
        wait_slot()
        with (root/("physical-"+label+".log")).open("ab") as out:
            subprocess.run([sys.executable,"-u",str(root/"arm_guard.py"),str(next_seed)],cwd=root/"source",
                           check=True,stdout=out,stderr=subprocess.STDOUT)
    else:
        audit(805219)
