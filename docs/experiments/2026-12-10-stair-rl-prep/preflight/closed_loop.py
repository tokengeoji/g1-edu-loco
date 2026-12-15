# Author: Codex (IIC)
"""Compare the released ONNX and a separately exported frozen mean in the guarded LAB simulation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from simulation.policy import rollout
from simulation.policy.check_episode import validate
from simulation.policy.prepare import FILES, verify

TRAJECTORY = ("sim_time_s", "torso_x_m", "torso_y_m", "torso_z_m", "torso_up_z", "cmd_vx_m_s",
              "depth_norm_min", "depth_norm_max", "left_landing_contact", "right_landing_contact",
              "depth_exposure_s", "depth_age_at_inference_s", "depth_valid_pixels")


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def simulate(run_dir, height, args, derived=None):
    run_dir.mkdir()
    student = rollout.StairPolicy(args.checkpoint)
    hashes = dict(FILES)
    if derived:
        for name, attr in (("actor.onnx", "actor"), ("0-depth_encoder.onnx", "encoder")):
            payload = verify((args.export / name).read_bytes(), derived[name])
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            setattr(student, attr, ort.InferenceSession(payload, options, providers=["CPUExecutionProvider"]))
            hashes[f"exported/{name}"] = derived[name]
    a = argparse.Namespace(xml=args.xml, checkpoint=args.checkpoint, output=run_dir, speed=.5, seconds=12,
                           seed=0, initial_y_m=0., initial_knee_offset_rad=0., depth_delay_ticks=0,
                           landing_hold_s=0., viewer=False, show_depth=False, full_trace=True, source_commit=args.source_commit,
                           terrain="stairs", steps=4, step_height=height, step_depth=.35, approach_m=.85, slope_deg=None)
    a.terrain_settings = rollout.terrain_options(a)
    try:
        with (run_dir / "trajectory.csv").open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(TRAJECTORY)
            result = rollout.run(a, writer, policy=student)
        save(run_dir / "result.json", result)
        manifest = json.loads((run_dir / "manifest.json").read_text())
        manifest["model_sha256"] = hashes
        manifest["parent_release_sha256"] = FILES
        manifest["paired_runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        save(run_dir / "manifest.json", manifest)
        checks = validate(run_dir)
    except Exception as exc:
        save(run_dir / "invalid.json", {"status":"INVALID", "reason":f"{type(exc).__name__}: {exc}",
                                        "actual_model_sha256":hashes})
        raise
    return dict(checks=checks, outcome=result["outcome"], last_accepted_s=result["sim_time_s"],
                first_rejected_candidate_s=result["hardware_limits"]["rejected_substep_time_s"],
                progress_x_m=result["max_progress_x_m"], target_source="derived" if derived else "original")


def compare(reference, trial):
    result = {}
    for file, key, clock in (("policy_steps", "action", "time_s"), ("commands", "applied_target_rad", "time_s"),
                             ("physics_steps", "q_post_rad", "time_post_s")):
        with np.load(reference / (file + ".npz")) as a, np.load(trial / (file + ".npz")) as b:
            x, y = a[key], b[key]
            n = min(len(x), len(y))
            np.testing.assert_array_equal(a[clock][:n], b[clock][:n])
            diff = np.max(np.abs(x[:n] - y[:n]), axis=1)
            ix = np.flatnonzero(diff > 1e-5)
            result[key] = dict(common_rows=n, max_abs_common=float(diff.max()),
                               first_over_1e_5_s=float(a[clock][ix[0]]) if len(ix) else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=rollout.DEFAULT_MODEL)
    parser.add_argument("--xml", type=Path, default=rollout.DEFAULT_XML)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    exports = json.loads((args.export / "export.json").read_text())
    if exports["status"] != "PASS":
        raise ValueError("Derived ONNX export must pass fixed-input checks")
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for label, height in (("05",.05),("15",.15)):
        source = args.matrix / "M0" / f"M0-stairs{label}-v050-r1"
        original = args.output / ("original-" + label)
        derived = args.output / ("derived-" + label)
        a = simulate(original, height, args)
        b = simulate(derived, height, args, exports["split_graph_sha256"])
        prior = compare(source, original)
        result = dict(height_m=height, baseline_reference=source.name, original=a, derived=b,
                      baseline_vs_new_control=prior, original_vs_exported=compare(original, derived))
        results.append(result)
        if any(r["max_abs_common"] != 0 for r in prior.values()) or a["outcome"] != json.loads(
                (source / "result.json").read_text())["outcome"]:
            raise ValueError(f"Fresh {label} control differs from archived trajectory")
    save(args.output / "comparison.json", dict(runs=results, split_graph_sha256=exports["split_graph_sha256"]))


if __name__ == "__main__":
    main()
