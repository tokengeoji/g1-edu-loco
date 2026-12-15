# Author: Codex (IIC)
"""Register or run new single-factor guarded descents against the published fixed controls."""
import argparse
import csv
from dataclasses import fields, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from simulation.policy.reproduction_matrix import Trial, XML, run_stage, write_json

VARIANTS = {"going25": ("going", .25), "going30": ("going", .30),
            "approach60": ("approach", .60), "approach110": ("approach", 1.10),
            "speed35": ("speed", .35), "speed65": ("speed", .65),
            "steps2": ("steps", 2), "steps6": ("steps", 6)}
HEIGHTS = (.05, .10, .15)
BASE_PLAN = "f21e7f63889981181e79b6dc348f4680ef5b0cb12094567a8b51727d85faab83"
GIT = "d780f750703718fd7f133812bf0cddb47ae23197"


def load_plan(baseline):
    raw = (baseline / "plan.json").read_bytes()
    if sha256(raw).hexdigest() != BASE_PLAN:
        raise ValueError("Control plan hash mismatch")
    ref = {r["run_id"]: Trial(**r) for r in json.loads(raw)["trials"]
           if r["stage"] == "descent" and r["height"] in HEIGHTS}
    if len(ref) != 30:
        raise ValueError("Expected the 30 matching controls")
    return ref


def trials(spec, ref):
    rows = []
    conditions = set()
    for change in spec["cells"]:
        for seed in spec["seed_range_inclusive"]:
            height = change["height_mm"]
            control = f"down-h{height:03d}-s{seed}"
            new = replace(ref[control], stage="expanded", reference=control,
                          run_id=f"exp-{change['variant']}-h{height:03d}-s{seed}",
                          **{change["field"]: change["value"]})
            key = tuple(getattr(new, f.name) for f in fields(Trial)
                        if f.name not in ("stage", "run_id", "reference", "seed"))
            if key in conditions:
                raise ValueError("Duplicate physical initial condition")
            conditions.add(key)
            rows.append(new)
    if len(rows) != 240:
        raise ValueError("Expected 24 cells of ten distinct initial positions")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("register", "run"))
    p.add_argument("baseline", type=Path)
    p.add_argument("--plan", type=Path, default=HERE / "plan.json")
    p.add_argument("--output", type=Path)
    p.add_argument("--xml", type=Path, default=XML)
    p.add_argument("--checkpoint", type=Path, required=False)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    ref = load_plan(args.baseline)
    if args.action == "register":
        spec = dict(registered_utc=datetime.now(timezone.utc).isoformat(), repo_revision=GIT,
                    reference_plan_sha256=BASE_PLAN, seed_range_inclusive=list(range(1000, 1010)),
                    design="one factor at a time vs same height/seed; 12 s fixed budget; first unit of evaluation is a cell of ten lateral initial positions",
                    outcomes="ordered alternating support on all specified steps plus bottom stop, first tread contact and support side, guard and exit",
                    cells=[dict(height_mm=round(height*1000), variant=label, field=field, value=value)
                           for height in HEIGHTS for label, (field, value) in VARIANTS.items()])
        trials(spec, ref)
        write_json(args.plan, spec)
        return
    if not args.output or not args.checkpoint or args.workers < 1:
        p.error("Supply --output, --checkpoint and positive --workers")
    plan = args.plan.read_bytes()
    spec = json.loads(plan)
    if spec["reference_plan_sha256"] != BASE_PLAN or spec["repo_revision"] != GIT:
        raise ValueError("Unexpected design source")
    rows = trials(spec, ref)
    code = json.loads((args.baseline / "code.json").read_text())
    for key, expected in code["files"].items():
        if sha256((ROOT / key).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source differs from baseline: {key}")
    args.output.mkdir(parents=True, exist_ok=False)
    for name in ("code.json", "code.zip"):
        shutil.copyfile(args.baseline / name, args.output / name)
    (args.output / "plan.json").write_bytes(plan)
    shutil.copyfile(__file__, args.output / "matrix.py")
    args.source_commit = GIT
    run_stage(rows, args, sha256(plan).hexdigest(), terrain="stairs_down")


if __name__ == "__main__":
    main()
