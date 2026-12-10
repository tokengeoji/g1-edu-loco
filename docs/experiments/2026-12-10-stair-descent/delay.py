# Author: Codex (IIC)
"""Run the paired one-policy-tick camera-input age test and compare the untouched controls."""
import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from run import Trial, XML, run_stage, write_json


def run(args):
    stage = json.loads((args.baseline / "descent/stage-results.json").read_text())
    baseline = json.loads((args.baseline / "plan.json").read_text())
    selected = [Trial(**r) for r in baseline["trials"] if r["stage"] == "descent" and r["height"] in (.05, .15)]
    rows = [replace(r, stage="delay", run_id=r.run_id.replace("down-h", "down-delay-h"), delay=1) for r in selected]
    assert len(rows) == 20 and all(r.delay == 0 for r in selected)
    args.output.mkdir(parents=True, exist_ok=False)
    args.source_commit = stage["source_commit"]
    plan = args.output / "plan.json"
    write_json(plan, dict(registered_utc=datetime.now(timezone.utc).isoformat(), control_plan_id=stage["plan_id"],
                          source_revision=args.source_commit, change="depth history selection delayed 1 policy tick",
                          trials=[asdict(row) for row in rows]))
    shutil.copyfile(Path(__file__), args.output / "delay.py")
    code = json.loads((args.baseline / "code.json").read_text())
    from run import ROOT
    for key, expected in code["files"].items():
        assert hashlib.sha256((ROOT / key).read_bytes()).hexdigest() == expected, key
    run_stage(rows, args, hashlib.sha256(plan.read_bytes()).hexdigest(), terrain="stairs_down")


def compare(args):
    records = json.loads((args.delayed / "delay/stage-results.json").read_text())["records"]
    rows = []
    for r in records:
        assert r["status"] == "VALID"
        new = args.delayed / "delay" / r["run_id"]
        old = args.baseline / "descent" / r["run_id"].replace("down-delay-", "down-")
        manifests = [json.loads((p / "manifest.json").read_text()) for p in (old, new)]
        for key in ("seed", "initial_qpos", "initial_qvel", "initial_y_m", "model_sha256", "code_sha256",
                    "xml_sha256", "duration_limit_s", "forward_m_s", "landing_hold_s"):
            assert manifests[0][key] == manifests[1][key], key
        assert [m["depth_delay_ticks"] for m in manifests] == [0, 1]
        out = dict(height_mm=round(r["height"]*1000), seed=r["seed"], control=old.name, delayed=new.name)
        for label, folder in (("control", old), ("delayed", new)):
            result = json.loads((folder / "result.json").read_text())
            limits = result["hardware_limits"]
            out.update({f"{label}_outcome": result["outcome"], f"{label}_ordered_levels": result["descent_ordered_levels"],
                        f"{label}_last_accepted_s": limits["last_accepted_sim_time_s"],
                        f"{label}_violations": " ".join(f"{k}:{limits[k]['joint']}" for k in
                            ("position_rad", "velocity_rad_s", "actuator_torque_nm") if limits[k]["joint"] is not None)})
        with np.load(old / "policy_steps.npz") as a, np.load(new / "policy_steps.npz") as b:
            n = min(len(a["time_s"]), len(b["time_s"]))
            np.testing.assert_array_equal(a["time_s"][:n], b["time_s"][:n])
            for name in ("exposure_s", "action"):
                delta = np.abs(a[name][:n] - b[name][:n]).max(axis=1)
                different = np.flatnonzero(delta)
                i = int(different[0]) if len(different) else None
                out[f"first_{name}_difference_inference_id"] = i
                out[f"first_{name}_difference_time_s"] = None if i is None else a["time_s"][i]
                out[f"first_{name}_max_abs_difference"] = None if i is None else delta[i]
                if name == "exposure_s" and i is not None:
                    out["control_newest_exposure_s"] = a[name][i, -1]
                    out["delayed_newest_exposure_s"] = b[name][i, -1]
        rows.append(out)
    with args.csv.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    test = sub.add_parser("run")
    test.add_argument("baseline", type=Path)
    test.add_argument("output", type=Path)
    test.add_argument("--checkpoint", type=Path, required=True)
    test.add_argument("--xml", type=Path, default=XML)
    test.add_argument("--workers", type=int, default=8)
    check = sub.add_parser("compare")
    check.add_argument("baseline", type=Path)
    check.add_argument("delayed", type=Path)
    check.add_argument("csv", type=Path)
    args = parser.parse_args()
    (run if args.operation == "run" else compare)(args)


if __name__ == "__main__":
    main()
