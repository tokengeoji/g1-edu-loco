# Author: Codex (IIC)
"""Run the preregistered single-policy course through the normal MuJoCo rollout CLI."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from simulation.policy.reproduction_matrix import Trial, XML, rollout_command, write_json

PLAN_HASH = "6bb16b1abaaac85472b785e4e2930679c0728d3b5f8239f90d6e246a6444d234"
OUTCOMES = {"landing_stabilized", "fall", "hardware_limit_exceeded", "course_exit", "time_limit",
            "incomplete_ascent", "incomplete_upper_crossing", "incomplete_descent"}
ENV = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_one(trial, args, plan):
    folder = args.output / "episodes" / trial["run_id"]
    config = plan["settings"]
    row = Trial("continuous", trial["run_id"], trial["height_m"], config["up_steps"],
                trial["going_m"], config["approach_m"], config["command_forward_m_s"],
                trial["seed"], trial["y_m"], config["knee_offset_rad"],
                config["extra_camera_delay_ticks"], config["lower_landing_stop_s"])
    command = rollout_command(row, folder, args, terrain=plan["terrain"])
    command[command.index("--seconds") + 1] = str(config["horizon_s"])
    validate = [sys.executable, str(ROOT / "simulation/policy/check_episode.py"), str(folder)]
    rec = dict(**trial, command=command, validate=validate, status="INVALID")
    start = time.monotonic()
    log = args.output / "logs" / (folder.name + ".log")
    try:
        with log.open("x") as f:
            subprocess.run(command, env=ENV, stdout=f, stderr=subprocess.STDOUT, check=True)
            subprocess.run(validate, env=ENV, stdout=f, stderr=subprocess.STDOUT, check=True)
        result = json.loads((folder / "result.json").read_text())
        if result["terrain"] != plan["terrain"] or result["outcome"] not in OUTCOMES:
            raise ValueError(result["outcome"])
        rec.update(status="VALID", outcome=result["outcome"])
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as err:
        rec["error"] = str(err)
    rec["wall_seconds"] = round(time.monotonic() - start, 3)
    write_json(log.with_suffix(".json"), rec)
    print(folder.name, rec["status"], rec.get("outcome", rec.get("error")), flush=True)
    return rec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--xml", type=Path, default=XML)
    args = p.parse_args()
    args.output = args.output.resolve()
    spec = HERE / "plan.json"
    if args.workers < 1 or sha(spec) != PLAN_HASH:
        raise ValueError("Invalid worker count or plan checksum")
    plan = json.loads(spec.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    sources = args.output / "source"
    sources.mkdir()
    for path in ("simulation/policy", "simulation/mujoco", "simulation/monitoring", "src/g1stairs/geometry"):
        files = (ROOT/path).rglob("*.py")
        for f in files:
            if "__pycache__" not in f.parts:
                target = sources/f.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, target)
    hashes = {str(f.relative_to(sources)): sha(f) for f in sorted(sources.rglob("*.py"))}
    write_json(args.output/"source-sha256.json", hashes)
    args.source_commit = plan["source_base"] + "+snapshot:" + sha(args.output/"source-sha256.json")
    shutil.copyfile(__file__, args.output/"matrix.py")
    shutil.copyfile(spec, args.output/"plan.json")
    (args.output/"logs").mkdir()
    (args.output/"episodes").mkdir()
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    tic = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        rows = list(workers.map(partial(run_one, args=args, plan=plan), plan["trials"]))
    write_json(args.output/"stage-results.json", dict(source=args.source_commit, plan_sha256=PLAN_HASH,
               started_utc=started, elapsed_wall_seconds=time.monotonic()-tic, workers=args.workers, records=rows))
    if any(r["status"] != "VALID" for r in rows):
        raise SystemExit("Invalid trials retained; see logs")


if __name__ == "__main__":
    main()
