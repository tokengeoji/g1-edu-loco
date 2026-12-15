# Author: Codex (IIC)
"""Register paired heights and run the repository's guarded SIM episode runner."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from simulation.policy.reproduction_matrix import Trial, XML, lateral, run_stage, write_json

SOURCE = "fa6ead312385fdff79f52fb56406321aef8ac6f5"


def make_plan():
    rows = [Trial("bridge", f"bridge-h{mm:03d}-s1000", mm / 1000, seed=1000, y=lateral(1000))
            for mm in (50, 75)]
    rows += [Trial("height", f"height-h{mm:03d}-s{seed}", mm / 1000, seed=seed, y=lateral(seed))
             for mm in (55, 60, 65, 70) for seed in range(1000, 1010)]
    return dict(rollout_commit=SOURCE, preregistered_utc=datetime.now(timezone.utc).isoformat(),
                endpoint_matrix_id="4ed7b0b6ffc87a9dba79c757e7d8b65b95558227e1d6202a58485b7b4dd5bd03",
                comparison="M1-h050 and M1-h075 with same seed and y as the interior heights",
                trials=[asdict(row) for row in rows])


def bridge_check(new, baseline):
    comparisons = []
    for mm in (50, 75):
        prefix = f"h{mm:03d}-s1000"
        old = baseline / f"M1-{prefix}"
        replay = new / f"bridge-{prefix}"
        same_fields = []
        for name in ("depth_frames", "policy_steps", "commands", "physics_steps", "depth_approach", "depth_last8"):
            with np.load(old / (name + ".npz")) as a, np.load(replay / (name + ".npz")) as b:
                assert set(a.files) == set(b.files)
                for field in a.files:
                    if field not in ("run_id", "episode_id"):
                        np.testing.assert_array_equal(a[field], b[field])
                        same_fields.append(f"{name}.{field}")
        assert (old / "trajectory.csv").read_bytes() == (replay / "trajectory.csv").read_bytes()
        with (old / "contacts.csv").open(newline="") as a, (replay / "contacts.csv").open(newline="") as b:
            original, actual = list(csv.DictReader(a)), list(csv.DictReader(b))
        assert len(original) == len(actual)
        for prior, repeat in zip(original, actual):
            assert prior.pop("episode_id") == old.name and repeat.pop("episode_id") == replay.name
            assert prior == repeat
        a, b = (json.loads((p / "result.json").read_text()) for p in (old, replay))
        assert a["outcome"] == b["outcome"] and a["sim_time_s"] == b["sim_time_s"]
        comparisons.append(dict(historical_id=old.name, bridge_id=replay.name, identical_fields=same_fields,
                                identical_csv=["trajectory.csv"], contacts_identical_except_episode_id=True, outcome=b["outcome"], time_s=b["sim_time_s"]))
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--resume-verified-bridge", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--endpoint-m1", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--xml", type=Path, default=XML)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    plan = HERE / "plan.json"
    if args.register:
        write_json(plan, make_plan())
        digest = hashlib.sha256(plan.read_bytes()).hexdigest()
        (HERE / "plan.sha256").open("x").write(digest + "  plan.json\n")
        return
    plan_id = hashlib.sha256(plan.read_bytes()).hexdigest()
    if plan_id != (HERE / "plan.sha256").read_text().split()[0]:
        raise ValueError("Preregistered plan hash mismatch")
    if args.output is None or args.endpoint_m1 is None or args.workers < 1:
        parser.error("supply fresh output and historical M1 directory")
    spec = json.loads(plan.read_text())
    args.source_commit = spec["rollout_commit"]
    rows = [Trial(**r) for r in spec["trials"]]
    if args.resume_verified_bridge:
        registered = json.loads((args.output / "bridge/stage-results.json").read_text())
        assert registered["plan_id"] == plan_id and registered["source_commit"] == args.source_commit
        assert {r["run_id"] for r in registered["records"]} == {r.run_id for r in rows if r.stage == "bridge"}
        assert all(r["status"] == "VALID" for r in registered["records"])
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        run_stage([r for r in rows if r.stage == "bridge"], args, plan_id)
    evidence = bridge_check(args.output / "bridge", args.endpoint_m1)
    write_json(args.output / "bridge-parity.json", evidence)
    run_stage([r for r in rows if r.stage == "height"], args, plan_id)


if __name__ == "__main__":
    main()
