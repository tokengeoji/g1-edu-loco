# Author: Codex (IIC)
"""Score approach sweeps with the primary lead-foot definitions and verify nominal replay."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from analyze import MODEL_FILE, analyze


def load(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("report", type=Path, help="Existing directory for two new files")
    args = parser.parse_args()
    dataset = args.runs / "first-foot-approach-1210"
    plan_file = HERE / "plan.json"
    assert plan_file.read_bytes() == (dataset / "plan.json").read_bytes()
    plan = load(plan_file)
    digest = hashlib.sha256(plan_file.read_bytes()).hexdigest()
    model = load(MODEL_FILE)
    study = HERE.parents[2] / "2026-12-10-stair-descent"
    spec = importlib.util.spec_from_file_location("descent_runner", study / "run.py")
    descent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(descent)
    rows, controls = [], []
    for (stage, terrain), baseline in zip(plan["terrain_by_stage"].items(), plan["nominal_refs"]):
        stage_path = dataset / stage
        records = load(stage_path / "stage-results.json")["records"]
        assert len(records) == len(plan["approach_cm"])
        for cm, rec in zip(plan["approach_cm"], records):
            folder = stage_path / rec["run_id"]
            assert rec["status"] == "VALID" and rec["plan_id"] == digest
            assert rec["approach"] == cm / 100
            manifest = load(folder / "manifest.json")
            result = load(folder / "result.json")
            course = result["course"]
            assert course["terrain"] == terrain and course["start_x_m"] == cm / 100
            assert abs(course["riser_height_m"]) == plan["height_m"] and course["step_count"] == 4
            assert manifest["seed"] == 1000 and manifest["initial_y_m"] == plan["initial_y_m"]
            assert manifest["source_commit"] == plan["source_commit"]
            row = analyze(folder, stage, model)
            rejection = folder / "rejected_step.json"
            violations = load(rejection)["violations"] if rejection.is_file() else []
            row.update(approach_cm=cm, end_s=round(result["sim_time_s"], 6),
                       first_guard_joints=" ".join(v["joint"] for v in violations))
            rows.append(row)
            if cm == 85:
                controls.append(descent.compare(args.runs / baseline, folder))
    with (args.report / "trials.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (args.report / "nominal-parity.json").open("x") as f:
        json.dump(controls, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
