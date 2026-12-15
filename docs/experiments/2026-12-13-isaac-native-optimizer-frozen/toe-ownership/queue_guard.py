"""Wait for all six optimizer panels and their CPU checks before the single guarded 75-lane trial."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root=Path(__file__).resolve().parent
base=root.parent
lock=(root/".queue.lock").open("a")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
env={k:v for k,v in os.environ.items() if not k.startswith("G1_STAIR_")}
env.update(G1_STAIR_MATERIAL_PHASE="1",G1_STAIR_SAFE_FINISH="1",G1_STAIR_SLIP_ESTIMATOR="material-displacement-v2",
           G1_STAIR_LANE_LAYOUT="legacy",G1_STAIR_COMMAND_PROTOCOL="operator-clock-v1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
env["PYTHONPATH"]=str(root/"source")+os.pathsep+env.get("PYTHONPATH","")
def state(phase,**kw):
    target=root/"queue-state.json";temp=target.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(status=phase,**kw),indent=2)+"\n");temp.replace(target)
def run(name,*args):
    with (root/(name+".log")).open("ab") as out:
        subprocess.run([sys.executable,*args],cwd=root/"source",env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
def ready():
    path=base/"matched-audit.json"
    if not path.exists():return False
    report=json.loads(path.read_text())
    return (report["status"]=="complete" and len(report["panels"])==6 and len(report["paired_preconditions"])==6
            and sum(r["overall"]["trials"] for r in report["panels"])==450)
def capacity():
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:argv=p.read_bytes().split(b"\0")
        except (FileNotFoundError,PermissionError,ProcessLookupError):continue
        if b"simulation.isaaclab.stair_width_evaluation" in argv:return False
    free=int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip())
    return free>=12288
if __name__=="__main__":
    p=root/"prefix-311-31001.json"
    if not p.exists():
        control_path=base/"31001/parent311/receipt-path.txt"
        while not control_path.exists():
            state("waiting_for_first_parent",seed=31001)
            time.sleep(25)
        control=control_path.read_text().strip()
        run("prefix-311-31001",str(root/"replay.py"),control,str(p))
    holdout=root/"prefix-heldout-311-71173.json"
    while not holdout.exists():
        recorded=base/"71173/parent311/receipt-path.txt"
        if recorded.exists():
            run("prefix-heldout",str(root/"replay.py"),recorded.read_text().strip(),str(holdout))
        else:
            state("waiting_for_heldout_parent",seed=71173)
            time.sleep(25)
    for measured in (p,holdout):
        counts=json.loads(measured.read_bytes())["counts"]
        n=counts.get("changed",0)
        if not n or counts["unsafe_witness"] or counts["low_airborne_within_issued_interval"] or counts["new_owner_contact_free"]!=n or counts["prior_owner_loaded"]!=n:
            state("withheld_after_prefix_replay",receipt=str(measured),counts=counts);sys.exit(0)
    changes=json.loads(p.read_text())["counts"];n=changes.get("changed",0)
    state("waiting_for_450_verified_starts",eligible_prefix_decisions=n)
    while not ready():time.sleep(25)
    state("waiting_for_evaluator_capacity")
    quiet=None
    while quiet is None or time.monotonic()-quiet<20:
        quiet=(quiet or time.monotonic()) if capacity() else None
        time.sleep(5)
    try:
        state("running_single_frozen_75")
        run("physical","-u",str(root/"arm_guard.py"))
        state("cpu_replay_and_paired_audit")
        run("audit","-u",str(root/"audit_guard.py"))
        state("complete",report=str(root/"frozen-audit.json"))
    except Exception as err:
        state("failed",error=str(err))
        raise
