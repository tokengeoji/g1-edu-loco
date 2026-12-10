# Author: Codex (IIC)
"""Check a freshly exported deterministic policy on recorded inputs and package it for SIM."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from simulation.policy.prepare import FILES, verify

AXES = ("joint_names", "signs", "q_default_policy_rad", "action_scale", "kp", "kd",
        "lower_rad", "upper_rad", "max_dq_rad_s", "max_torque_nm")
ATOL = 1e-5


def as_json(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_episode(session, folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["status"] != "COMPLETE" or manifest["model_sha256"] != FILES:
        raise ValueError(f"Unexpected source in {folder}")
    with np.load(folder / "policy_steps.npz") as p, np.load(folder / "commands.npz") as c:
        body, depth, action = p["body_history"], p["encoder_input"], p["action"]
        n = manifest["inferences"]
        if (body.shape, depth.shape, action.shape) != ((n, 768), (n, 8, 18, 32), (n, 29)) or n < 1:
            raise ValueError(f"Unexpected shapes in {folder}")
        prediction = np.concatenate([session.run(["raw_action"], {"body_history": body[i:i+64],
                                     "depth_history": depth[i:i+64]})[0] for i in range(0, n, 64)])
        np.testing.assert_allclose(prediction, action, rtol=0, atol=ATOL)
        mapped = (c["q_default_policy_rad"] + prediction * c["action_scale"]) * c["signs"]
        q_error = np.abs(mapped - c["mapped_target_rad"]).max()
        if q_error > ATOL or not np.isfinite(mapped).all():
            raise ValueError(f"Invalid mapped target in {folder}")
        contract = {k: c[k].tolist() for k in AXES}
    return (folder.name, n, float(np.abs(prediction - action).max()), float(q_error)), contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--cohort", nargs=3, action="append", required=True, metavar=("NAME", "ROOT", "EXPECTED_N"))
    parser.add_argument("--out", required=True, type=Path, help="New evidence and archive directory")
    args = parser.parse_args()
    files = {name: verify((args.model / name).read_bytes(), digest) for name, digest in FILES.items()}
    export = json.loads((args.graphs / "export.json").read_text())
    mean = (args.graphs / "stair_mean.onnx").read_bytes()
    assert export["status"] == "PASS" and export["sha256"] == sha(mean)
    files["stair_mean.onnx"] = mean
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = opts.intra_op_num_threads = 1
    session = ort.InferenceSession(mean, sess_options=opts, providers=["CPUExecutionProvider"])
    rows, cohorts, contract = [], {}, None
    for name, root, expected in args.cohort:
        if name in cohorts:
            raise ValueError(f"Duplicate cohort {name}")
        paths = sorted(p.parent for p in Path(root).rglob("policy_steps.npz"))
        if len(paths) != int(expected) or not paths:
            raise ValueError(f"{root}: expected {expected} episodes, found {len(paths)}")
        group = []
        for folder in paths:
            row, axes = check_episode(session, folder)
            if contract is None:
                contract = axes
            if axes != contract:
                raise ValueError(f"Different joint settings in {folder}")
            group.append(row)
        cohorts[name] = dict(episodes=len(group), inferences=sum(r[1] for r in group),
                             max_abs_action=max(r[2] for r in group), max_abs_target_rad=max(r[3] for r in group))
        rows.extend((name, *r) for r in group)
    ref = Path(args.cohort[0][1])
    manifest = json.loads(next(ref.rglob("policy_steps.npz")).with_name("manifest.json").read_text())
    contract.update(scope="research-lab MuJoCo simulation", action_units="raw dimensionless policy output",
                    output_mapping="q_mapped = signs * (q_default_policy_rad + action_scale * raw_action)",
                    body_history_order="term, oldest to newest, then component",
                    body_terms=["body_ang_vel", "projected_gravity", "velocity_command", "joint_pos_rel",
                                "joint_vel", "last_raw_action"], body_scales=manifest["body_scales"],
                    camera_hz=30, policy_dt_s=manifest["policy_dt_s"], physics_dt_s=manifest["physics_dt_s"],
                    source_xml_sha256=manifest["xml_sha256"], source_urdf_sha256=manifest["urdf_sha256"],
                    camera_ray_query_current="mj_ray",
                    runner_revision_initial_reference=manifest["source_commit"])
    files["sim-control.json"] = as_json(contract)
    files["README.md"] = (Path(__file__).parent / "export-card.md").read_bytes()
    files["sha256.json"] = as_json({k: sha(v) for k, v in files.items()})
    args.out.mkdir(parents=True, exist_ok=False)
    archive = args.out / "g1-stair-mujoco-baseline.zip"
    with ZipFile(archive, "x") as z:
        for name, data in sorted(files.items()):
            z.writestr(ZipInfo(name, (1980, 1, 1, 0, 0, 0)), data, compress_type=ZIP_DEFLATED)
    with ZipFile(archive) as z:
        assert z.testzip() is None
        for k, v in files.items():
            assert z.read(k) == v
    with (args.out / "export-replay.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("cohort", "run_id", "inferences", "max_abs_action", "max_abs_mapped_target_rad"))
        writer.writerows(rows)
    report = dict(status="PASS", optimizer_updates=0, model="public Stair deterministic baseline",
                  export_sha256=sha(mean), package_sha256=sha(archive.read_bytes()), package_bytes=archive.stat().st_size,
                  package_files={k: sha(v) for k, v in files.items()}, ort=ort.__version__,
                  provider=session.get_providers(), abs_tolerance=ATOL, relative_tolerance=0, cohorts=cohorts)
    (args.out / "export-receipt.json").write_bytes(as_json(report))
    print(json.dumps(cohorts))


if __name__ == "__main__":
    main()
