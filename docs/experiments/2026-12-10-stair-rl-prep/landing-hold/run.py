# Author: Codex (IIC)
"""Repeat three frozen-policy conditions through commanded landing stabilization."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from simulation.policy.reproduction_matrix import Trial, XML, lateral, run_stage, write_json

SOURCE = "fa6ead312385fdff79f52fb56406321aef8ac6f5"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--xml", type=Path, default=XML)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.source_commit = SOURCE
    rows = [Trial("hold", f"hold-h{height_mm:03d}-s{seed}", height_mm / 1000,
                  y=lateral(seed), seed=seed, hold=1.0)
            for height_mm in (50, 55, 60) for seed in range(1000, 1010)]
    args.output.mkdir(parents=True, exist_ok=False)
    plan = args.output / "plan.json"
    write_json(plan, dict(registered_utc=datetime.now(timezone.utc).isoformat(),
                          source_commit=SOURCE, trials=[asdict(row) for row in rows]))
    plan_id = hashlib.sha256(plan.read_bytes()).hexdigest()
    run_stage(rows, args, plan_id)


if __name__ == "__main__":
    main()
