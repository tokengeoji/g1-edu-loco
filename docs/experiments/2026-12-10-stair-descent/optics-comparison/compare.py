# Author: Codex (IIC)
"""Compare paired optical queries at reset and the resulting independently evolved trajectories."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import median

import numpy as np

from matrix import COHORTS, COUNTS

HERE = Path(__file__).resolve().parent
PREP = HERE.parents[1] / "2026-12-10-stair-rl-prep"
spec = importlib.util.spec_from_file_location("lead", PREP/"lead-foot/analyze.py")
lead = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lead)
MODEL = json.loads(lead.MODEL_FILE.read_text())
NPZ = ("depth_frames", "policy_steps", "commands", "physics_steps")
SETTINGS = ("mujoco", "onnxruntime", "numpy", "providers", "xml_sha256", "urdf_sha256", "model_sha256",
            "initial_qpos", "initial_qvel", "initial_y_m", "initial_knee_offset_rad", "seed",
            "physics_dt_s", "policy_dt_s", "gravity_m_s2", "integrator", "solver", "iterations",
            "body_scales", "command_start_s", "depth_delay_ticks", "landing_hold_s", "forward_m_s", "duration_limit_s")
EVENTS = ("lift_20ms", "forward_50mm", "edge_cross", "tread_touch", "tread_support")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path, filename):
    return json.loads((path / filename).read_text())


def verify_bridge(original, bridge):
    rows = []
    for stem in NPZ:
        with np.load(original/(stem+".npz")) as a, np.load(bridge/(stem+".npz")) as b:
            for k in a.files:
                np.testing.assert_array_equal(a[k], b[k], err_msg=f"legacy rerun {original.name} {stem}.{k}")
            rows.append(len(a.files))
    assert (original/"trajectory.csv").read_bytes() == (bridge/"trajectory.csv").read_bytes()
    a,b = read(original,"result.json"), read(bridge,"result.json")
    for key in ("outcome", "sim_time_s", "hardware_limits", "first_tread_top_contact_s"):
        assert a[key] == b[key]
    return sum(rows)


def first_difference(a, b):
    n = min(len(a), len(b))
    different = np.any(a[:n].reshape(n,-1) != b[:n].reshape(n,-1), axis=1)
    indices = np.flatnonzero(different)
    return int(indices[0]) if len(indices) else None


def inspect(task):
    cohort, folder, archived, bridge = task
    name = folder.name
    old = bridge or archived
    orig, new = (read(path,"manifest.json") for path in (old, folder))
    assert all(orig[k] == new[k] for k in SETTINGS)
    changed = {k for k in orig["code_sha256"] if orig["code_sha256"][k] != new["code_sha256"][k]}
    assert changed == {"stair_depth.py", "episode_trace.py"}, changed
    tests = verify_bridge(archived, bridge) if bridge else None
    first, next_ = (read(path,"result.json") for path in (old,folder))
    assert first["course"] == next_["course"] and first["policy_depth_sensor"]["capture_hz"] == next_["policy_depth_sensor"]["capture_hz"]
    for k in ("mount_parent","nominal_mount_xyz_m","nominal_mount_quat_wxyz","policy_grid_fov_deg",
              "policy_grid_px","physical_working_axial_range_m","depth_unit_m","stereo_baseline_m",
              "encoder_saturation_m"):
        assert first["policy_depth_sensor"][k] == next_["policy_depth_sensor"][k]
    assert new["frames"] == new["camera"]["frames_captured"] == next_["policy_depth_sensor"]["frames_captured"]
    row = dict(cohort=cohort,run_id=name,seed=new["seed"],height_mm=round(1000*next_["course"]["riser_height_m"]),
               approach_m=next_["course"]["start_x_m"],reference=str(archived),verified_bridge_fields=tests)
    for label, path, manifest, result in (("historical",old,orig,first),("scalar",folder,new,next_)):
        side = lead.analyze(path,cohort,MODEL)
        row[label+"_outcome"] = result["outcome"]
        row[label+"_success"] = int(result["outcome"] == ("landing_reached" if cohort=="up" else "landing_stabilized"))
        row[label+"_sim_s"] = result["sim_time_s"]
        row[label+"_ordered_levels"] = result.get("descent_ordered_levels")
        row[label+"_finish_zone_s"] = result.get("landing_first_reached_s")
        row[label+"_off_course_contact_s"] = result.get("descent_floor_contact_pre_s")
        for k in ("frames","inferences","accepted_steps","candidate_steps"):
            row[label+"_"+k] = manifest[k]
        for event in EVENTS:
            for s in ("foot","s"):
                row[f"{label}_{event}_{s}"] = side[event+"_"+s]
        limits = result["hardware_limits"]
        row[label+"_guard_joints"] = " ".join(limits[k]["joint"] for k in ("position_rad","velocity_rad_s","actuator_torque_nm") if limits[k]["joint"])
    with np.load(old/"depth_frames.npz") as a, np.load(folder/"depth_frames.npz") as b:
        for key in ("origin_xyz_m","rotation_to_world","exposure_s"):
            np.testing.assert_array_equal(a[key][0],b[key][0])
        x,y = a["raw_axial_m"][0],b["raw_axial_m"][0]
        shared = np.isfinite(x) & np.isfinite(y)
        bad_mask = np.isfinite(x) != np.isfinite(y)
        changed = bad_mask | (shared & (x != y))
        row.update(reset_raw_valid_mask_diff_px=int(bad_mask.sum()),reset_raw_depth_or_mask_diff_px=int(changed.sum()),
                   reset_crop_depth_or_mask_diff_px=int(changed[18:,16:48].sum()),
                   reset_shared_depth_max_diff_m=float(np.abs(x[shared]-y[shared]).max()),
                   reset_processed_max_diff=float(np.abs(a["processed"][0]-b["processed"][0]).max()))
    with np.load(old/"policy_steps.npz") as a, np.load(folder/"policy_steps.npz") as b:
        np.testing.assert_array_equal(a["body_history"][0],b["body_history"][0])
        np.testing.assert_array_equal(a["frame_id"][0],b["frame_id"][0])
        emb = np.abs(a["embedding"][0]-b["embedding"][0])
        delta = np.abs(a["action"][0]-b["action"][0])
        changed = first_difference(a["action"],b["action"])
        row.update(reset_embedding_max_abs=float(emb.max()),reset_action_max_abs=float(delta.max()),
                   reset_action_mean_abs=float(delta.mean()),reset_action_largest_joint_index=int(delta.argmax()),
                   first_different_action_s=None if changed is None else a["time_s"][changed])
    with np.load(old/"physics_steps.npz") as a, np.load(folder/"physics_steps.npz") as b:
        np.testing.assert_array_equal(a["q_pre_rad"][0],b["q_pre_rad"][0])
        n = min(row["historical_accepted_steps"],row["scalar_accepted_steps"])
        diff = first_difference(a["q_post_rad"][:n],b["q_post_rad"][:n])
        row["first_different_accepted_joint_state_s"] = None if diff is None else a["time_post_s"][diff]
    return row


def write(path,rows):
    with path.open("x",newline="") as out:
        w = csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(rows):
    groups = defaultdict(list)
    for r in rows: groups[r["cohort"],r["height_mm"]].append(r)
    conditions = []
    for (key, height), group in groups.items():
        assert len(group)==10 and len({r["seed"] for r in group})==10
        deltas = [r["scalar_success"]-r["historical_success"] for r in group]
        c = dict(cohort=key,height_mm=height,valid_pairs=len(group),paired_gained=deltas.count(1),
                 paired_lost=deltas.count(-1),paired_unchanged=deltas.count(0))
        for label in ("historical","scalar"):
            c[label+"_success"] = sum(r[label+"_success"] for r in group)
            for reason in ("hardware_limit_exceeded","course_exit","incomplete_descent","fall","time_limit"):
                c[label+"_"+reason] = sum(r[label+"_outcome"]==reason for r in group)
            for event in EVENTS:
                counts = Counter(r[label+"_"+event+"_foot"] for r in group)
                for side in ("left","right","none","tie"):
                    c[f"{label}_{event}_{side}"] = counts[side]
        c["success_rate_delta"] = sum(deltas)/len(deltas)
        for k in ("reset_crop_depth_or_mask_diff_px","reset_processed_max_diff","reset_action_max_abs",
                  "reset_embedding_max_abs","reset_action_mean_abs"):
            c[k+"_median"] = median(r[k] for r in group)
        conditions.append(c)
    return conditions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=6)
    args = p.parse_args()
    scalar, bridge = (args.runs/s for s in ("stair-optics-scalar-1210","stair-optics-bridge-1210"))
    plan = read(scalar,"plan.json")
    jobs = []
    for key, rel in COHORTS.items():
        stage = read(scalar/key,"stage-results.json")
        assert len(stage["records"])==len(set(plan["reference_ids"][key]))==COUNTS[key]
        for r in stage["records"]:
            assert r["status"]=="VALID" and r["run_id"] in plan["reference_ids"][key]
            name = r["run_id"]
            jobs.append((key,scalar/key/name,args.runs/rel/name,bridge/key/name if key.startswith("up") else None))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(inspect,jobs))
    write(args.output/"pairs.csv",rows)
    write(args.output/"conditions.csv",summarize(rows))


if __name__=="__main__":
    main()
