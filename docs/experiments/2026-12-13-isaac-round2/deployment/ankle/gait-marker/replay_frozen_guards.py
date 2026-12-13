"""Compare raw 2 ms safety and contact decisions under the two signed reward settings."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from hashlib import file_digest


def sha(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def compare(work, receipt):
    data=json.loads(receipt.read_text())
    result={}
    with tempfile.TemporaryDirectory() as tmp:
        for profile in ("legacy","all-support-ankle-v1"):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES="",G1_STAIR_SAFE_FINISH="1",G1_STAIR_MATERIAL_PHASE="1",
                     G1_STAIR_SLIP_ESTIMATOR="material-displacement-v2",G1_STAIR_REWARD_PROFILE=profile)
            file=Path(tmp)/f"{profile}.json"
            subprocess.run([sys.executable,"-m","simulation.isaaclab.stair_slip_replay",str(receipt),
                            "--output",str(file)],cwd=work,env=env,stdout=subprocess.DEVNULL,check=True)
            replay=json.loads(file.read_text())
            contacts=json.loads(subprocess.check_output([sys.executable,"-m","simulation.isaaclab.stair_first_contact",
                                str(receipt)],cwd=work,env=env,text=True))
            result[profile]=(replay["lanes"],contacts)
    baseline,candidate=result.values()
    if baseline != candidate:
        raise ValueError("Changing the ankle reward altered a frozen safety replay")
    return dict(run_id=data["run_id"],checkpoint_sha256=data["checkpoint_sha256"],raw_receipt=str(receipt),
                receipt_sha256=sha(receipt),dataset_sha256=data["dataset"]["sha256"],lanes=len(baseline[0]),
                safe_slots=[l["slot"] for l in baseline[0] if l["safe_complete"]],
                per_lane_material_slip_and_completion_replay_equal=sum(a==b for a,b in zip(baseline[0],candidate[0])),
                per_lane_raw_first_contact_equal=sum(a==b for a,b in zip(baseline[1],candidate[1])))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("worktree",type=Path);p.add_argument("output",type=Path);p.add_argument("receipt",type=Path,nargs="+")
    a=p.parse_args(); a.output.write_text(json.dumps([compare(a.worktree,r) for r in a.receipt],indent=2)+"\n")
