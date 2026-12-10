# Author: Codex (IIC)
"""Preregister or execute the ordered, SIM-only Hiking evaluation matrix."""
import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import random
import re
import subprocess
import sys

POLICY = Path(__file__).resolve().parent
HISTORICAL = POLICY.parents[1] / "docs/experiments/2026-12-07-stair-policy/trials.csv"
HISTORICAL_HASH = "d782a43f956b1d747ca31fe09753916f5bc1ea396cc21eb0fbd6eb5ef737ca39"
STAGES = ("M0", "M1", "M2", "M3", "M4", "M5")
XML = Path("/opt/unitree_mujoco/unitree_robots/g1/g1_29dof.xml")


@dataclass(frozen=True)
class Trial:
    stage: str
    run_id: str
    height: float
    steps: int = 4
    going: float = .35
    approach: float = .85
    speed: float = .50
    seed: int = 0
    y: float = 0.
    knee: float = 0.
    delay: int = 0
    hold: float = 0.
    reference: str = ""


def lateral(seed):
    return random.Random(seed).uniform(-.10, .10)


def build_plan():
    if hashlib.sha256(HISTORICAL.read_bytes()).hexdigest() != HISTORICAL_HASH:
        raise ValueError("Historical matrix checksum mismatch")
    with HISTORICAL.open(newline="") as f:
        original = list(csv.DictReader(f))
    plan = []
    for row in original:
        for rep in range(1, 4):
            name = row["run_id"]
            plan.append(Trial("M0", f"M0-{name}-r{rep}", float(row["rise_m"]), int(row["step_count"]),
                              float(row["going_m"]), float(row["approach_m"]), float(row["command_m_s"]),
                              reference=name))
    for height in (.05, .075, .10, .12, .15):
        for seed in range(1000, 1010):
            plan.append(Trial("M1", f"M1-h{round(height*1000):03d}-s{seed}", height, seed=seed, y=lateral(seed)))
    for height in (.05, .15):
        for steps, going in ((1, .35), (2, .35), (4, .35), (4, .25), (4, .30)):
            for seed in range(1000, 1005):
                name = f"M2-h{round(height*1000):03d}-n{steps}-g{round(going*100)}-s{seed}"
                plan.append(Trial("M2", name, height, steps, going, seed=seed, y=lateral(seed)))
    reused = [row for row in plan if row.stage == "M0" and row.height == .15]
    plan.extend(replace(row, stage="M3", run_id=row.run_id.replace("M0-", "M3-", 1), reference=row.run_id)
                for row in reused)
    for height in (.05, .15):
        for label, knee, delay in (("base", 0., 0), ("knee", .02, 0), ("delay", 0., 1)):
            plan.append(Trial("M4", f"M4-h{round(height*1000):03d}-{label}", height, knee=knee, delay=delay))
    plan.append(Trial("M4", "M4-h050-stop", .05, hold=1.))
    for approach in (.85, 1.05):
        for seed in range(2000, 2003):
            plan.append(Trial("M5", f"M5-h090-a{round(approach*100)}-s{seed}", .09,
                              approach=approach, seed=seed, y=lateral(seed)))
    ids = {row.run_id for row in plan}
    if len(ids) != len(plan) or any(row.reference not in ids for row in plan if row.stage == "M3"):
        raise ValueError("Duplicate run ID or broken M3 reference")
    return plan


def write_json(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def rollout_command(row, folder, args, terrain="stairs"):
    command = [sys.executable, str(POLICY / "rollout.py"), "--terrain", terrain, "--steps", str(row.steps),
            "--step-height", str(row.height), "--step-depth", str(row.going), "--approach-m", str(row.approach),
            "--speed", str(row.speed), "--seconds", "12", "--seed", str(row.seed), "--initial-y-m", str(row.y),
            "--initial-knee-offset-rad", str(row.knee), "--depth-delay-ticks", str(row.delay),
            "--landing-hold-s", str(row.hold), "--full-trace", "--source-commit", args.source_commit,
            "--xml", str(args.xml.resolve()), "--output", str(folder)]
    if args.checkpoint:
        command.extend(("--checkpoint", str(args.checkpoint.resolve())))
    return command


def run_stage(rows, args, plan_id, terrain="stairs"):
    stage = rows[0].stage
    stage_dir = args.output / stage
    stage_dir.mkdir(parents=True, exist_ok=False)
    logs = stage_dir / "_records"
    logs.mkdir()
    prior = {}
    if stage == "M3":
        with (args.output / "M0" / "stage-results.json").open() as f:
            m0 = json.load(f)
        if (m0["plan_id"], m0["source_commit"]) != (plan_id, args.source_commit):
            raise ValueError("M3 requires M0 with identical plan and source commit")
        prior = {r["run_id"]: r for r in m0["records"]}

    def collect(row):
        record = {**asdict(row), "plan_id": plan_id, "source_commit": args.source_commit}
        if stage == "M3":
            used = prior[row.reference]
            record.update(status=used["status"], outcome=used.get("outcome"), path=used["path"],
                          reused_run_id=row.reference)
        else:
            folder = (stage_dir / row.run_id).resolve()
            command = rollout_command(row, folder, args, terrain)
            validate = [sys.executable, str(POLICY / "check_episode.py"), str(folder)]
            record.update(command=command, validation_command=validate, path=str(folder))
            execution = {"OMP_NUM_THREADS":"1", "OPENBLAS_NUM_THREADS":"1", "MKL_NUM_THREADS":"1"}
            try:
                with (logs / (row.run_id + ".log")).open("x") as log:
                    for cmd in (command, validate):
                        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True,
                                       env={**os.environ, **execution})
                data = json.loads((folder / "result.json").read_text())
                outcome = data["outcome"]
                supported = {"fall", "hardware_limit_exceeded", "time_limit", "landing_reached", "landing_stabilized"}
                if terrain == "stairs_down":
                    supported.update({"incomplete_descent", "course_exit"})
                if outcome not in supported:
                    raise ValueError(f"Unexpected rollout outcome {outcome}")
                record.update(status="VALID", outcome=outcome)
            except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
                record.update(status="INVALID", error=str(error))
        write_json(logs / (row.run_id + ".json"), record)
        print(row.run_id, record["status"], record.get("outcome", ""), flush=True)
        return record

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(collect, rows))
    write_json(stage_dir / "stage-results.json",
               dict(stage=stage, plan_id=plan_id, source_commit=args.source_commit, records=records))
    if any(r["status"] != "VALID" for r in records):
        raise SystemExit(f"{stage}: INVALID records preserved in {logs}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="print the immutable design without running MuJoCo")
    parser.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, help="create a new per-stage directory under this root")
    parser.add_argument("--xml", type=Path, default=XML)
    parser.add_argument("--checkpoint", type=Path, help="path to the same SHA-verified stair release")
    parser.add_argument("--source-commit", default=os.environ.get("G1_SOURCE_COMMIT"))
    args = parser.parse_args()
    plan = build_plan()
    design = dict(revision=1, historical_csv_sha256=HISTORICAL_HASH, trials=[asdict(row) for row in plan])
    plan_id = hashlib.sha256(json.dumps(design, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if args.plan:
        print(json.dumps(dict(plan_id=plan_id, **design), indent=2, allow_nan=False))
        return
    if args.workers < 1 or args.output is None or not re.fullmatch(r"[a-f0-9]{40}", args.source_commit or ""):
        parser.error("execution requires --output, a full source commit and at least one worker")
    selected = STAGES if args.stage == "all" else (args.stage,)
    for stage in selected:
        run_stage([row for row in plan if row.stage == stage], args, plan_id)


if __name__ == "__main__":
    main()
