"""Audit the full native 75-lane reset records and compare realized starts against both previous implementations."""
from collections import Counter
import csv
from hashlib import file_digest
import json
from pathlib import Path
import sys

def sha(path):
    with path.open("rb") as fp:
        return file_digest(fp, "sha256").hexdigest()

def load(root):
    full = root / "summary.json"
    raw = root / "lanes.csv"
    result = json.loads(full.read_text())
    assert result["lanes_csv_sha256"] == sha(raw)
    with raw.open() as fp:
        rows = {(int(r["seed"]), int(r["rollout"]), int(r["lane"])):r for r in csv.DictReader(fp)}
    assert len(rows) == result["draws"]*75
    return result, rows

def record(stage):
    result_root = stage / "reset-sweep-corrected-v2"
    current, rows = load(result_root)
    groups = {}
    for name, draws in (("development",current["draw_detail"][:140]),("prospective", current["draw_detail"][140:])):
        groups[name] = dict(draws=len(draws), passed=sum(p["native_guard_pass"] for p in draws),
            lanes=len(draws)*75, per_seed_draws=dict(Counter(p["seed"] for p in draws)),
            flagged_lanes=sum(len(p["independently_outside_lanes"]) for p in draws),
            corrected_rows=sum(len((p["native_correction"] or {}).get("slots",[])) for p in draws),
            max_abs_x_m_y_m_yaw_rad=[max(p["maximum_abs_errors"][i] for p in draws) for i in range(3)])
    comparison = {}
    for label in ("prior","candidate"):
        ref, rrows = load(stage/("reset-sweep-"+label))
        changed = []
        changed_previously_within = []
        for identity, prior in rrows.items():
            new = rows[identity]
            keys = ("baseline_x","baseline_y","baseline_yaw","requested_dx","requested_dy","requested_dyaw")
            assert all(prior[k] == new[k] for k in keys)
            if any(prior[k] != new[k] for k in ("measured_x","measured_y","measured_yaw")):
                changed.append(identity)
                if all(abs(float(prior[k])) <= 5e-5 for k in ("signed_x_error","signed_y_error","signed_yaw_error")):
                    changed_previously_within.append(identity)
        comparison[label] = dict(rows=len(rrows), baseline_and_requested_match=len(rrows),
            realized_xyz_yaw_match=len(rrows)-len(changed), changed_rows=changed,
            changed_previously_within_tolerance=changed_previously_within,
            prior_raw_sha256=ref["lanes_csv_sha256"])
    return dict(effective_source_sha256=current["effective_source_sha256"], precommit_base=current["source_base_commit"],
        native_cuda=current["native_isaac_cuda"], camera_free=current["native_isolated_camera_free"],
        tolerance_per_axis=current["fixed_tolerance_per_axis"], raw_guard_diagnostics=str(result_root/"summary.json"),
        raw_guard_diagnostics_sha256=sha(result_root/"summary.json"), raw_csv=str(result_root/"lanes.csv"),
        raw_bytes=(result_root/"lanes.csv").stat().st_size, raw_sha256=current["lanes_csv_sha256"], groups=groups,
        comparisons_to_preceding_implementations=comparison)

if __name__ == "__main__":
    print(json.dumps(record(Path(sys.argv[1])), indent=2))
