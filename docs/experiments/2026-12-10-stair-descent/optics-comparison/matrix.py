# Author: Codex (IIC)
"""Pair historical batched-camera runs to independently started scalar-ray policy runs."""
import argparse
from dataclasses import fields
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from simulation.policy.reproduction_matrix import Trial, XML, run_stage, write_json

COHORTS = dict(down="stair-descent-1210/descent", down60="stair-descent-expanded-1210/expanded",
               up="matrix-1209/M1", uphold="landing-hold-1210/hold")
COUNTS = dict(down=90, down60=10, up=30, uphold=10)
SOURCE_BASE = "d780f750703718fd7f133812bf0cddb47ae23197"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def register(args):
    cohort_rows = {}
    stages = {}
    for key, rel in COHORTS.items():
        path = args.runs / rel / "stage-results.json"
        records = json.loads(path.read_text())["records"]
        selected = []
        for r in records:
            take = (key == "down" or key == "down60" and r["run_id"].startswith("exp-approach60-h150-") or
                    key == "up" and r["height"] in (.05, .10, .15) or key == "uphold" and r["height"] == .05)
            if take:
                assert r["status"] == "VALID", r["run_id"]
                selected.append(r["run_id"])
        assert len(selected) == len(set(selected)) == COUNTS[key]
        cohort_rows[key] = selected
        stages[key] = sha(path)
    write_json(args.plan, dict(registered_utc=datetime.now(timezone.utc).isoformat(), base=SOURCE_BASE,
               historical_stage_hash=stages, historical_paths=COHORTS, reference_ids=cohort_rows,
               design="140 matched fixed starts; change only optical ray query for scalar runs; repeat the 40 older ascent controls with historical camera for numerical bridge; controls excluded from new case denominator",
               compare="initial same-state stereo raw, processed crop, features and actions; subsequent trajectories are closed-loop, compare ordered support, abort, and separately defined arrival/stop"))


def run(args):
    spec = json.loads(args.plan.read_text())
    if not args.checkpoint or not args.output or args.workers < 1:
        raise ValueError("Use --output, --checkpoint and positive --workers")
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.plan, args.output/"plan.json")
    shutil.copyfile(__file__, args.output/"matrix.py")
    camera = ROOT / "simulation/policy/stair_depth.py"
    recorder = ROOT / "simulation/policy/episode_trace.py"
    old = json.loads((args.runs / "stair-descent-1210/code.json").read_text())["files"]
    changed = {key:sha(ROOT/key) for key,h in old.items() if sha(ROOT/key) != h}
    if args.action == "bridge":
        if changed:
            raise ValueError(f"Bridge must use the unmodified archived code. Found {changed}")
    else:
        if set(changed) != {str(camera.relative_to(ROOT)), str(recorder.relative_to(ROOT))}:
            raise ValueError(f"Unexpected modified source files {changed}")
        if sha(camera) != args.expected_camera_sha:
            raise ValueError("The running camera is different from the specified source")
    for source in (camera,recorder):
        shutil.copyfile(source, args.output/source.name)
    write_json(args.output/"sources.json", dict(base=SOURCE_BASE, original_files=old, changed_sha256=changed))
    args.source_commit = SOURCE_BASE + "+camera:" + sha(camera) + "+recorder:" + sha(recorder)
    for key in (("up", "uphold") if args.action=="bridge" else tuple(COHORTS)):
        path = args.runs / COHORTS[key] / "stage-results.json"
        assert sha(path) == spec["historical_stage_hash"][key]
        selected = set(spec["reference_ids"][key])
        records = json.loads(path.read_text())["records"]
        trials = []
        for rec in records:
            name = rec["run_id"]
            if name in selected:
                values = {f.name:rec[f.name] for f in fields(Trial)}
                trials.append(Trial(**dict(values, stage=key, reference=name)))
        assert len(trials) == COUNTS[key]
        run_stage(trials, args, sha(args.plan), terrain="stairs_down" if key.startswith("down") else "stairs")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("register", "bridge", "scalar"))
    p.add_argument("runs", type=Path)
    p.add_argument("--plan", type=Path, default=HERE/"plan.json")
    p.add_argument("--output", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--xml", type=Path, default=XML)
    p.add_argument("--expected-camera-sha")
    args = p.parse_args()
    (register if args.action == "register" else run)(args)


if __name__ == "__main__":
    main()
