#!/usr/bin/env python3
"""Join 24 completed Isaac runs to the eight fixed MuJoCo cases using model and episode ID."""
import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
MODELS = ("public_stair", "gpu0_u100", "gpu1_u100")
EPISODES = (
    "A_up_17x33_center", "A_down_17x33_center",
    "B_up_14x30", "B_up_19x29", "B_up_24x28", "B_cont_14x30",
    "C2_down_17x33_low_friction", "C2_up_17x33_depth_delay_1f",
)
CONDITIONS = ("panel", "course", "step_height_cm", "step_depth_cm", "expected_steps",
              "seed", "perturbation", "terrain_friction", "depth_delay_exposures")


def _read_csv(path):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["model"], row["episode_id"]
            if key[0] not in MODELS or key[1] not in EPISODES:
                continue
            if key in rows:
                raise ValueError(f"{path}: duplicate {key}")
            rows[key] = row
    return rows


def _cop(count, supports, rate):
    count, supports = float(count), float(supports)
    if not (count.is_integer() and supports.is_integer() and 0 <= count <= supports):
        raise ValueError("Invalid pressure-center counts")
    if not supports and rate in (None, "", "NA"):
        return "NA"
    if not supports or rate is None or not math.isclose(float(rate), count / supports, abs_tol=5e-7):
        raise ValueError(f"Inconsistent pressure-center rate {rate} for {count}/{supports}")
    return count / supports


def _join(model, spec, isaac, mj, audit):
    out = dict(model=model, episode_id=spec["episode_id"])
    for key, value in out.items():
        if isaac[key] != value:
            raise ValueError(f"Isaac {key} differs from its file path")
    for key in CONDITIONS:
        value = out[key] = spec[key]
        if key != "terrain_friction" and str(value) != mj[key]:
            raise ValueError(f"MuJoCo {key} differs from evaluation matrix")
        required = key in ("seed", "expected_steps", "terrain_friction", "depth_delay_exposures")
        if (required or key in isaac) and isaac.get(key) != value:
            raise ValueError(f"Isaac {key} differs from evaluation matrix")
    total = spec["expected_steps"]
    for prefix, data in (("isaac", isaac), ("mujoco", mj)):
        done, steps = data["completion"], data["passed_steps"]
        reason, seconds = data["termination_reason"], float(data["sim_time_s"])
        ticks = data["strict_hold_ticks"]
        if prefix == "mujoco":
            done, steps = int(done), int(steps)
        if done not in (0, 1) or steps not in range(total + 1) or (done and steps != total):
            raise ValueError(f"Invalid {prefix} completion or step count")
        if not reason or reason == "runtime_error" or not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"Invalid {prefix} outcome or time")
        out[f"{prefix}_completion"] = int(done)
        out[f"{prefix}_termination_reason"] = reason
        out[f"{prefix}_raw_outcome"] = data.get("raw_outcome", reason)
        out[f"{prefix}_passed_steps"] = steps
        out[f"{prefix}_pass_rate"] = steps / total
        out[f"{prefix}_strict_hold_ticks"] = ticks if ticks is not None else "NA"
        out[f"{prefix}_sim_time_s"] = seconds

    # CoP is sampled at 50 Hz. The original 500 Hz MuJoCo metric tests the whole sole.
    for engine, data, keys in (
        ("isaac", isaac, ("edge_count", "support_count", "edge_violation_rate")),
        ("mujoco", audit, ("cop_50hz_count", "cop_50hz_supports", "cop_50hz_rate")),
    ):
        count, supports, rate = (data[k] for k in keys) if data else (None, None, None)
        out[f"{engine}_edge_cop_50hz_rate"] = _cop(count, supports, rate) if data else "NA"
        out[f"{engine}_edge_cop_50hz_count"] = count if data else "NA"
        out[f"{engine}_edge_cop_50hz_supports"] = supports if data else "NA"
    out["mujoco_edge_footprint_500hz_rate"] = mj["edge_violation_rate"]
    out["isaac_commit"] = isaac["commit"]
    out["isaac_engine_profile"] = isaac["engine_profile"]
    return out


def write_comparison(results=HERE / "results", matrix=HERE / "eval_matrix.json", output=None):
    results = Path(results)
    output = Path(output) if output else results / "isaac_vs_mujoco.csv"
    specs = {s["episode_id"]: s for s in json.loads(Path(matrix).read_text())["episodes"]}
    audit_path = results / "sim_to_sim" / "edge_and_limits.csv"
    audit = _read_csv(audit_path) if audit_path.is_file() else {}
    summaries = {m: _read_csv(results / m / "summary.csv") for m in MODELS}
    rows = []
    for eid in EPISODES:
        for model in MODELS:
            key = (model, eid)
            path = results / "isaac" / model / f"{eid}.json"
            try:
                data = json.loads(path.read_text())
                rows.append(_join(model, specs[eid], data, summaries[model][key], audit.get(key)))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{model}/{eid}: {exc}") from exc

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(mode="w", dir=output.parent, encoding="utf-8", newline="", delete=False)
    try:
        with tmp as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        Path(tmp.name).replace(output)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--matrix", type=Path, default=HERE / "eval_matrix.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        print(write_comparison(args.results, args.matrix, args.output))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
