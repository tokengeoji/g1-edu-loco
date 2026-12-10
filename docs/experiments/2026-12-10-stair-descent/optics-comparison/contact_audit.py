# Author: Codex (IIC)
"""Rebuild landing forces, contact velocities and progress from the corrected 330 descent traces."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import importlib.util
import io
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("descent_physics",HERE.parent/"physics/analyze.py")
physics=importlib.util.module_from_spec(spec)
spec.loader.exec_module(physics)
MODEL=json.loads((HERE.parents[1]/"2026-12-09-hiking-reproduction/hardware-model.json").read_text())


def extract(path):
    row, events, _ = physics.examine(path,MODEL)
    return row,events


def save(path,rows):
    text=io.StringIO(newline="")
    out=csv.DictWriter(text,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    with path.open("xb") as f:
        f.write(gzip.compress(text.getvalue().encode(),compresslevel=6,mtime=0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=8)
    args=p.parse_args()
    names = ("stair-optics-scalar-1210/down","stair-optics-scalar-1210/down60","stair-optics-ext-1210/expanded")
    paths=[f.parent for name in names for f in sorted((args.runs/name).glob("*/physics_steps.npz"))]
    assert len(paths)==len({p.name for p in paths})==330
    with ProcessPoolExecutor(args.workers) as pool:
        results=list(pool.map(extract,paths))
    save(args.output/"corrected-contact-trials.csv.gz",[r for r,_ in results])
    save(args.output/"corrected-contact-events.csv.gz",[e for _,events in results for e in events])


if __name__=="__main__":
    main()
