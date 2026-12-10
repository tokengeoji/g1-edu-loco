# Author: Codex (IIC)
"""Regenerate three selected physical rollouts in a fresh directory and compare raw outputs."""
import argparse
from dataclasses import fields
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from simulation.policy.reproduction_matrix import Trial, XML, run_stage, write_json

NAMES = ("exp-approach60-h150-s1000", "exp-going25-h100-s1000", "exp-steps6-h050-s1001")
LABELS = ("landing_stabilized", "hardware_limit_exceeded", "course_exit")
NPZS = ("depth_frames", "policy_steps", "commands", "physics_steps")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(source, repeat, checkpoint):
    meta, new = (json.loads((p / "manifest.json").read_text()) for p in (source, repeat))
    settings = ("physics_dt_s", "policy_dt_s", "integrator", "solver", "iterations", "gravity_m_s2",
                "python", "numpy", "onnxruntime", "mujoco", "providers", "xml_sha256", "urdf_sha256",
                "model_sha256", "initial_qpos", "initial_qvel", "frames", "inferences", "candidate_steps",
                "accepted_steps", "result_sim_time_s", "outcome")
    assert all(meta[k] == new[k] for k in settings)
    assert {k:sha(checkpoint/k) for k in new["model_sha256"]} == new["model_sha256"]
    assert sha(Path(new["xml"])) == new["xml_sha256"]
    assert meta["code_sha256"].keys() == new["code_sha256"].keys()
    assert {k for k in meta["code_sha256"] if meta["code_sha256"][k] != new["code_sha256"][k]} == {"episode_trace.py"}
    full = {}
    for stem in NPZS:
        with np.load(source / (stem+".npz")) as src, np.load(repeat / (stem+".npz")) as dst:
            assert set(src.files) == set(dst.files)
            for key in src.files:
                a, b = src[key], dst[key]
                assert a.dtype == b.dtype and a.shape == b.shape, (stem, key)
                np.testing.assert_array_equal(a, b, err_msg=f"{repeat.name}/{stem}/{key}")
        paths = [p / (stem+".npz") for p in (source, repeat)]
        full[stem] = dict(fields=sorted(src.files), source_sha256=sha(paths[0]), repeat_sha256=sha(paths[1]))
    identical = {}
    for key in ("trajectory.csv", "contacts.csv", "rejected_step.json"):
        a, b = (p / key for p in (source, repeat))
        assert a.exists() == b.exists()
        if a.exists():
            assert a.read_bytes() == b.read_bytes()
            identical[key] = sha(a)
    a, b = (json.loads((p / "result.json").read_text()) for p in (source, repeat))
    for result in (a,b):
        del result["session_opened_utc"]
    assert a == b and b["policy_depth_sensor"] == new["camera"]
    assert new["camera"]["frames_captured"] == new["frames"]
    return dict(run=repeat.name, outcome=new["outcome"], source_opened=meta["opened_utc"],
                repeat_opened=new["opened_utc"], original_camera_manifest_frames=meta["camera"]["frames_captured"],
                final_camera_manifest_frames=new["camera"]["frames_captured"],
                verified_settings={k:new[k] for k in settings if not k.startswith("initial_q")},
                recorder_sha256=new["code_sha256"]["episode_trace.py"], compared_npz=full,
                equal_field_count=sum(len(v["fields"]) for v in full.values()),
                identical_artifacts=identical, all_result_fields_except_open_time_identical=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--xml", type=Path, default=XML)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    records = {r["run_id"]:r for r in json.loads((args.original/"expanded/stage-results.json").read_text())["records"]}
    args.workers = 3
    args.source_commit = ("d780f750703718fd7f133812bf0cddb47ae23197+episode_trace_sha256:" +
                          sha(ROOT / "simulation/policy/episode_trace.py"))
    new_rows = []
    for name, outcome in zip(NAMES,LABELS):
        r = records[name]
        assert r["outcome"] == outcome
        new_rows.append(Trial(**{f.name:"regenerated" if f.name=="stage" else r[f.name] for f in fields(Trial)}))
    plan = args.output / "selection.json"
    write_json(plan, dict(selected_utc=datetime.now(timezone.utc).isoformat(), names=NAMES, observed_outcomes=LABELS,
                          selection_method="one known success, one known guard and one known exit, before rerun"))
    shutil.copyfile(__file__, args.output / "regenerate.py")
    shutil.copyfile(ROOT / "simulation/policy/episode_trace.py", args.output / "episode_trace.py")
    run_stage(new_rows, args, sha(plan), terrain="stairs_down")
    checks = [compare(args.original/"expanded"/name, args.output/"regenerated"/name, args.checkpoint) for name in NAMES]
    write_json(args.output/"checks.json", checks)


if __name__ == "__main__":
    main()
