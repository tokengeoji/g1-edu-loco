# Author: Codex (IIC)
"""Run the registered one-seed approach-distance comparison in the SIM container."""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4]))
from simulation.policy.reproduction_matrix import Trial, XML, lateral, run_stage, write_json

SOURCE = "d780f750703718fd7f133812bf0cddb47ae23197"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--xml", type=Path, default=XML)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    plan_path = HERE / "plan.json"
    if args.register:
        write_json(plan_path, dict(registered_utc=datetime.now(timezone.utc).isoformat(),
                   source_commit=SOURCE, factors=["approach_cm"], approach_cm=[55,65,75,85,95,105,115],
                   seed=1000, initial_y_m=lateral(1000), height_m=0.05,
                   steps=4, going_m=0.35, speed_m_s=0.50, landing_hold_s=1, duration_s=12,
                   terrain_by_stage={"ascent":"stairs", "descent":"stairs_down"},
                   endpoints=["first post-command sustained liftoff", "first load on tread 1",
                              "first sustained support on tread 1", "terminal outcome"],
                   nominal_refs=["landing-hold-1210/hold/hold-h050-s1000",
                                 "stair-descent-1210/descent/down-h050-s1000"]))
        return
    if not args.checkpoint or not args.output or args.workers < 1:
        parser.error("supply checkpoint, new output and positive worker count")
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "plan.json").write_bytes(plan_bytes)
    args.source_commit = plan["source_commit"]
    for stage, terrain in plan["terrain_by_stage"].items():
        rows = [Trial(stage, f"{stage}-a{cm:03d}", plan["height_m"], steps=plan["steps"],
                      going=plan["going_m"], approach=cm/100, speed=plan["speed_m_s"],
                      seed=plan["seed"], y=plan["initial_y_m"], hold=plan["landing_hold_s"])
                for cm in plan["approach_cm"]]
        run_stage(rows, args, hashlib.sha256(plan_bytes).hexdigest(), terrain)


if __name__ == "__main__":
    main()
