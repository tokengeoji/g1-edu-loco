# Author: Codex (IIC)
"""Run the same four immutable frozen evaluation blocks for one saved candidate."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess

from simulation.isaaclab.stair_safe_step_scores import compare


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path); p.add_argument("arm", choices=("control","treatment","riser-deficit"))
    args = p.parse_args()
    root = args.run.resolve()
    record=json.loads((root / args.arm / "update.json").read_text())
    checkpoint=Path(record["path"]).resolve()
    with checkpoint.open("rb") as stream:
        if file_digest(stream,"sha256").hexdigest()!=record["sha256"]:
            raise ValueError("Frozen candidate no longer matches its update receipt")
    directory=root / "evaluation" / args.arm
    directory.mkdir(parents=True,exist_ok=True)
    for block in ("nominal0","heldout20","nominal1","heldout10"):
        dest=directory/block
        if not (dest/"manifest.json").is_file():
            with (directory/(block+".log")).open("a") as log:
                subprocess.run(["/isaac-sim/python.sh","-u","-m","simulation.isaaclab.stair_safe_step_eval",
                      "--checkpoint",str(checkpoint),"--sha256",record["sha256"],"--block",block,
                      "--output",str(dest)],stdout=log,stderr=subprocess.STDOUT,check=True,
                      env={**os.environ,"G1_STAIR_SAFE_FINISH":"1","G1_STAIR_LANE_LAYOUT":"legacy"},cwd=Path(__file__).resolve().parents[2])
        m=json.loads((dest/"manifest.json").read_text())
        if m["checkpoint_sha256"]!=record["sha256"] or m["block"]!=block:
            raise ValueError("Wrong trial or checkpoint")
        print("SEALED",args.arm,block,len(m["lanes"]),m["results_sha256"],flush=True)
        compare(root/"evaluation",[args.arm],directory/"scores",False)


if __name__=="__main__":
    main()
