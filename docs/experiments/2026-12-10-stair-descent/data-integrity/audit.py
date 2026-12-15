# Author: Codex (IIC)
"""Verify archived SIM episodes against their calibration, dynamics, contact records and receipts."""
import argparse
import csv
import gzip
import hashlib
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DESCENT = HERE.parent
EXPERIMENTS = DESCENT.parent
PREP = EXPERIMENTS / "2026-12-10-stair-rl-prep"
sys.path.insert(0, str(EXPERIMENTS / "2026-12-09-hiking-data-collection"))
import audit_lab as existing
sys.path.insert(0, str(DESCENT / "vision"))
from analyze import optical_rays

COHORTS = {
    "base": ("stair-descent-1210", "descent", DESCENT, 90),
    "delay": ("stair-descent-delay-1210", "delay", DESCENT / "delay", 20),
    "expanded": ("stair-descent-expanded-1210", "expanded", DESCENT / "expanded", 240),
    "approach-up": ("first-foot-approach-1210", "ascent", PREP / "lead-foot/approach", 7),
    "approach-down": ("first-foot-approach-1210", "descent", PREP / "lead-foot/approach", 7),
}
OPTICS = DESCENT / "optics-comparison"
CORRECTED_SOURCES = {
    "stair_depth.py": "45561a650437ccc6306856ec910702844a939f03adc8e478483fc8bf14fa9c9a",
    "episode_trace.py": "f66927a499a2e0a9a58f311ac799fea677b43b962bd11ac9ba01d3c6d138fe97",
}
for stage, n in (("down",90),("down60",10),("up",30),("uphold",10)):
    COHORTS["scalar-" + stage] = ("stair-optics-scalar-1210", stage, OPTICS / "base-archive", n)
for stage, n in (("up",30),("uphold",10)):
    COHORTS["bridge-" + stage] = ("stair-optics-bridge-1210", stage, OPTICS / "base-archive", n)
for stage, n in (("expanded",230),("phaseup",6),("phasedown",6)):
    COHORTS["scalar-" + stage] = ("stair-optics-ext-1210", stage, OPTICS / "extension-archive", n)
DYNAMIC = ("frames_captured", "inferences_reusing_previous_exposure", "last_consumed_frame_time_s")
read = existing.read
equal = np.testing.assert_array_equal


def verify_geometry(depth, terrain, camera):
    """Reconstruct distance along the optical axis to the stored labelled primitive."""
    rays = optical_rays(camera)
    rays = np.einsum("hwi,fji->fhwj", rays, depth["rotation_to_world"])
    origins = depth["origin_xyz_m"]
    raw = depth["raw_axial_m"]
    labels = depth["visible_geom_id"]
    valid = np.isfinite(raw)
    assert (labels[valid] < len(terrain["geom_names"])).all()
    count, max_mm = 0, 0.
    for geom in terrain["world_geoms"]:
        assert terrain["geom_names"][geom["id"]] == geom["name"]
        frame, row, col = np.nonzero(labels == geom["id"])
        if not len(frame):
            continue
        direction = rays[frame, row, col]
        origin = origins[frame]
        centre, size = np.array(geom["pos"]), np.array(geom["size"])
        if geom["name"] == "iic_floor":
            axial = (centre[2] - origin[:, 2]) / direction[:, 2]
        else:
            lo = (centre - size - origin) / direction
            hi = (centre + size - origin) / direction
            axial = np.minimum(lo, hi).max(axis=1)
            exit_depth = np.maximum(lo, hi).min(axis=1)
            assert np.all(axial <= exit_depth + 1e-9)
        assert np.all(axial > 0.)
        error = np.max(np.abs(raw[frame, row, col] - axial)) * 1000
        assert error < .505, (geom["name"], error)
        count += len(frame)
        max_mm = max(max_mm, float(error))
    return count, max_mm


def verify_state(folder, physics, dt):
    names = list(physics["joint_names"])
    fields = ("q_post_rad", "dq_post_rad_s", "torque_actual_nm")
    state_count = 0
    for sample in map(json.loads, (folder / "state/samples.jsonl").read_text().splitlines()):
        state_count += 1
        assert sample["source"] == "mujoco"
        by_name = {r["name"]: r for r in sample["joints"]}
        equal(set(by_name), set(names))
        step = round(sample["sim_time_s"] / dt) - 1
        if step < 0:
            expected = (physics["q_pre_rad"][0], physics["dq_pre_rad_s"][0], np.zeros(29))
        else:
            assert physics["accepted"][step]
            assert abs(physics["time_post_s"][step] - sample["sim_time_s"]) < 1e-10
            expected = [physics[k][step] for k in fields]
        for key, values in zip(("q_rad", "dq_rad_s", "sim_actuator_torque_nm"), expected):
            equal([by_name[name][key] for name in names], values)
    return state_count


def audit_one(job):
    cohort, folder, rec, files, reference = job
    assert set(files) == {f.relative_to(folder).as_posix() for f in folder.rglob("*") if f.is_file()}
    for key, (size, sha) in files.items():
        path = folder / key
        assert size == path.stat().st_size and existing.digest(path) == sha, path
    trial = dict(**rec, initial_y_m=rec["y"], initial_knee_offset_rad=rec["knee"],
                 depth_delay_ticks=rec["delay"], landing_hold_s=rec["hold"], rise_m=rec["height"],
                 going_m=rec["going"], step_count=rec["steps"], approach_m=rec["approach"],
                 width_m=1.30, raw_path=folder.name)
    hashes = {folder.name + "/" + key: data[1] for key, data in files.items()}
    counts = defaultdict(dict)
    row = existing.audit_episode(folder, trial, hashes, counts)
    assert sum(map(len, counts.values())) == 80
    assert rec["status"] == "VALID"
    meta, result, terrain = [read(folder / name) for name in ("manifest.json", "result.json", "terrain.json")]
    assert meta["model_sha256"] == reference["model_sha256"]
    assert meta["xml_sha256"] == reference["xml_sha256"] and meta["urdf_sha256"] == reference["urdf_sha256"]
    code = dict(reference["code_sha256"])
    if cohort.startswith("scalar-"):
        code.update(CORRECTED_SOURCES)
        assert meta["camera"]["ray_query"] == "mj_ray"
        assert meta["camera"] == result["policy_depth_sensor"]
    assert all(code[k] == v for k, v in meta["code_sha256"].items())
    equal(rec["command"][1:], meta["argv"])
    assert meta["forward_m_s"] == rec["speed"] and meta["duration_limit_s"] == 12.
    assert all(np.isfinite(np.asarray(g["friction"])).all() for g in terrain["world_geoms"])
    assert terrain["measured_material"] is None
    fin = result["policy_depth_sensor"]
    cam = meta["camera"]
    assert all(cam[k] == v for k, v in fin.items() if k not in DYNAMIC)
    with np.load(folder / "depth_frames.npz") as depth:
        n_world, max_error = verify_geometry(depth, terrain, fin)
        exposures = depth["exposure_s"]
    with np.load(folder / "policy_steps.npz") as policy:
        times = policy["time_s"]
        sensor = np.searchsorted(exposures, times, side="right") - 1
        assert sensor.min() >= 0
        equal([fin["frames_captured"], fin["inferences_reusing_previous_exposure"],
               fin["last_consumed_frame_time_s"]],
              [len(exposures), np.count_nonzero(np.diff(sensor) == 0), exposures[sensor[-1]]])
        equal(policy["frame_id"][0], np.zeros(8, dtype=int))
        assert np.all(policy["frame_age_s"] >= 0)
        assert np.allclose(np.linalg.norm(policy["raw_body"][:,3:6], axis=1), 1, rtol=0, atol=1e-10)
    with np.load(folder / "physics_steps.npz") as stream:
        phy = {k: stream[k] for k in ("joint_names","q_pre_rad","dq_pre_rad_s","q_post_rad",
               "dq_post_rad_s","torque_actual_nm","accepted","time_post_s","contact_geom",
               "contact_foot","contact_terrain_geom","contact_frame_world","contact_top","geom_names")}
    state_count = verify_state(folder, phy, meta["physics_dt_s"])
    assert state_count == row["sdk_state_samples"]
    equal(terrain["geom_names"], phy["geom_names"])
    surfaces = phy["contact_terrain_geom"]
    selected = surfaces >= 0
    pair = phy["contact_geom"][selected]
    first_terrain = pair[:,0] == surfaces[selected]
    assert np.all(first_terrain | (pair[:,1] == surfaces[selected]))
    normal_z = phy["contact_frame_world"][selected, 0, 2] * np.where(first_terrain, 1., -1.)
    equal(phy["contact_top"][selected], normal_z >= .95)
    assert all(cam[k] == v for k, v in zip(DYNAMIC, (0, 0, None))) or cam == fin
    row.update(cohort=cohort, npz_fields=80, joint_axes=29, sdk_state_joint_triplets=state_count*29,
               policy_depth_slot_references=8*len(times), actual_raw_pixels=len(exposures)*36*64,
               terrain_hit_depths_checked=n_world, other_valid_pixels=row["raw_valid_pixels"]-n_world,
               max_terrain_ray_error_mm=max_error, final_sensor_frames=fin["frames_captured"],
               reused_latest_camera_exposures=fin["inferences_reusing_previous_exposure"],
               final_exposure_at_last_capture_s=fin["last_consumed_frame_time_s"],
               manifest_frame_count=cam["frames_captured"],
               historical_initial_camera_snapshot=int(cam != fin))
    return row


def jobs_for(runs, cohort):
    dataset, stage, published, expected = COHORTS[cohort]
    root = runs / dataset
    results = read(root / stage / "stage-results.json")
    assert len(results["records"]) == expected
    rec_path = published / "bundle.json"
    receipt = read(rec_path)
    catalog = published / "bundle-files.csv.gz"
    assert existing.digest(catalog) == receipt["catalog_sha256"]
    all_files = defaultdict(dict)
    with gzip.open(catalog, "rt") as f:
        for r in csv.DictReader(f):
            path = Path(r["path"])
            if path.parts[:2] == (dataset, stage) and len(path.parts) >= 4:
                all_files[path.parts[2]][Path(*path.parts[3:]).as_posix()] = (int(r["bytes"]), r["sha256"])
    reference = read(DESCENT / "provenance.json")
    for rec in results["records"]:
        folder = root / stage / rec["run_id"]
        assert rec["plan_id"] == results["plan_id"]
        yield cohort, folder, rec, all_files[folder.name], reference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cohorts", nargs="+", choices=COHORTS, default=list(COHORTS))
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    jobs = [j for c in args.cohorts for j in jobs_for(args.runs, c)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(audit_one, jobs))
    rows.sort(key=lambda row: (row["cohort"], row["episode_id"]))
    with args.output.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
