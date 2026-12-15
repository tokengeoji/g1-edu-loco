# Author: Codex (IIC)
"""Audit the historical LAB matrix and six static VGA captures without changing source records."""
import argparse
import csv
import gzip
import hashlib
import json
import sys
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIOR = HERE.parent / "2026-12-09-hiking-reproduction"
sys.path.insert(0, str(ROOT / "simulation/policy"))
from check_episode import validate

equal = np.testing.assert_array_equal


def close(actual, expected, atol=1e-10):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive.items())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def csv_out(path, data):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def rotation(quats):
    w, x, y, z = (quats / np.linalg.norm(quats, axis=-1, keepdims=True)).T
    return np.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                     2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                     2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), axis=-1).reshape(-1, 3, 3)


def audit_depth(d, f, m):
    cam = m["camera"]
    raw = d["raw_axial_m"]
    invalid = d["invalid_mask"]
    equal(raw.shape, (m["frames"], 36, 64))
    equal(invalid, np.isnan(raw))
    equal(invalid, d["visible_geom_id"] == -1)
    values = raw[~invalid].astype(np.float64)
    lo, hi = cam["physical_working_axial_range_m"]
    require(np.all((values >= lo-1e-6) & (values <= hi+1e-6)), "raw depth out of range")
    close(values / cam["depth_unit_m"], np.rint(values / cam["depth_unit_m"]), .0002)
    max_depth = cam["encoder_saturation_m"]
    crop = np.minimum(np.nan_to_num(raw[:, 18:, 16:-16], nan=max_depth), max_depth).astype(float)
    kernel = np.exp(-.5 * np.square([-1., 0., 1.]))
    kernel /= kernel.sum()
    for axis in (1, 2):
        pad = [(0, 0)] * 3
        pad[axis] = (1, 1)
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(crop, pad, mode="reflect"), 3, axis=axis)
        crop = np.sum(windows * kernel, axis=-1)
    close(d["processed"], np.clip(crop / max_depth, 0, 1), 1e-7)
    # Sample on the first accepted 2 ms boundary at or after each nominal exposure.
    ticks = np.ceil(d["frame_id"] / (cam["capture_hz"] * m["physics_dt_s"]) - 1e-10).astype(int)
    close(d["exposure_s"], ticks * m["physics_dt_s"])
    indices = ticks[1:] - 1
    require(np.all(f["accepted"][indices]), "exposure on rejected state")
    close(d["exposure_s"][1:], f["time_post_s"][indices])
    torso_rot = rotation(f["body_quat_wxyz"][indices, 0])
    mount_rot = rotation(np.asarray([cam["nominal_mount_quat_wxyz"]]))[0]
    close(d["rotation_to_world"][1:], torso_rot @ mount_rot)
    close(d["origin_xyz_m"][1:], f["body_xyz_m"][indices, 0] + torso_rot @ cam["nominal_mount_xyz_m"])
    close(np.linalg.det(d["rotation_to_world"]), 1.)
    return dict(raw_valid_pixels=len(values), raw_invalid_pixels=int(invalid.sum()),
                min_valid_m=float(values.min()), max_valid_m=float(values.max()))


def audit_contacts(d, f):
    step, foot, surface = (f[k] for k in ("contact_step", "contact_foot", "contact_terrain_geom"))
    is_surface = (foot >= 0) & (surface >= 0)
    touch = is_surface & (f["contact_dist_m"] <= 0)
    loaded = touch & f["contact_top"] & (f["contact_wrench_local"][:, 0] > 0)
    equal(np.isfinite(f["contact_slip_speed_m_s"]), is_surface)
    require(np.all((step >= 0) & (step < len(f["accepted"]))) and np.all(np.diff(step) >= 0), "contact step")
    starts = np.flatnonzero(np.r_[True, np.diff(step) != 0]) if len(step) else np.array([], dtype=int)
    segment_lengths = np.diff(np.r_[starts, len(step)])
    equal(f["contact_id"], np.arange(len(step)) - np.repeat(starts, segment_lengths))
    for mask, name in ((touch, "foot_contact"), (loaded, "foot_loaded_top")):
        flags = np.zeros((len(f["accepted"]), 2), dtype=bool)
        flags[step[mask], foot[mask]] = True
        equal(flags, f[name])
    intervals = rows(d / "contacts.csv")
    keep = touch & f["accepted"][step]
    sample_keys = np.stack((step[keep], foot[keep], surface[keep], f["contact_top"][keep]), axis=1)
    expected = set(map(tuple, sample_keys.tolist()))
    found = set()
    for r in intervals:
        a, b = int(r["start_step"]), int(r["end_step_inclusive"])
        equal(r["episode_id"], d.name)
        close(float(r["start_sim_s"]), f["time_pre_s"][a])
        close(float(r["end_sim_s_exclusive"]), f["time_post_s"][b])
        close(float(r["duration_s"]), f["time_post_s"][b] - f["time_pre_s"][a])
        require(0 <= float(r["loaded_top_duration_s"]) <= float(r["duration_s"]) + 1e-10, "support duration")
        suffix = (("left","right").index(r["foot"]), list(f["geom_names"]).index(r["terrain_geom"]), r["face"] == "top")
        keys = {(s, *suffix) for s in range(a, b+1)}
        require(found.isdisjoint(keys), "overlapping contact intervals")
        found.update(keys)
    require(found == expected, "contact intervals do not span accepted contact rows")
    return dict(contact_rows=len(step), foot_terrain_contact_points=int(touch.sum()), loaded_top_points=int(loaded.sum()),
                contact_intervals=len(intervals))


def update_field_counts(counts, bundles, m):
    clocks = {"depth_frames": "exposure", "policy_steps": "inference", "commands": "inference", "physics_steps": "physics_candidate"}
    fixed = {"run_id", "episode_id", "joint_names", "body_names", "geom_names", "signs", "q_default_policy_rad",
             "action_scale", "kp", "kd", "lower_rad", "upper_rad", "max_dq_rad_s", "max_torque_nm"}
    for file, bundle in bundles.items():
        previous = counts[file]
        if previous:
            require(set(previous) == set(bundle), f"schema differs for {file}")
        for key, arr in bundle.items():
            clock = "episode" if key in fixed else clocks[file]
            if key.startswith("contact_"):
                clock = "solver_contact"
            if clock == "episode":
                shape, samples = arr.shape, 1
            else:
                shape, samples = arr.shape[1:], arr.shape[0]
                expected = {"exposure": m["frames"], "inference": m["inferences"],
                            "physics_candidate": m["candidate_steps"], "solver_contact": len(bundles["physics_steps"]["contact_step"])}
                equal(samples, expected[clock])
            record = previous.setdefault(key, dict(file=file+".npz", field=key, clock=clock, episodes=0, samples=0,
                                                   shape_per_sample=set(), dtype=set(), values=0, nonfinite_values=0))
            record["shape_per_sample"].add(str(shape))
            record["dtype"].add(str(arr.dtype))
            record["episodes"] += 1
            record["samples"] += samples
            record["values"] += arr.size
            if arr.dtype.kind == "f":
                record["nonfinite_values"] += arr.size - int(np.isfinite(arr).sum())


def audit_episode(d, trial, hashes, counts):
    result = validate(d)
    m, terrain, out = (read(d / name) for name in ("manifest.json", "terrain.json", "result.json"))
    for key in ("run_id", "source_commit", "outcome"):
        equal(m[key], trial[key])
    equal(m["run_id"], d.name)
    equal(terrain["run_id"], d.name)
    require(terrain["design"] == out["course"], "course differs from manifest")
    for geom in terrain["world_geoms"]:
        for key in ("size", "pos", "friction"):
            equal(np.asarray(geom[key]).shape, (3,))
    p, c, f, z = (arrays(d / name) for name in ("policy_steps.npz", "commands.npz", "physics_steps.npz", "depth_frames.npz"))
    update_field_counts(counts, dict(depth_frames=z, policy_steps=p, commands=c, physics_steps=f), m)
    require(set(m["model_sha256"]) == {"exported/actor.onnx", "exported/0-depth_encoder.onnx", "params/env.yaml"}, "model identity")
    require(len(m["initial_qpos"]) == 36 and len(m["initial_qvel"]) == 35 and m["seed"] == int(trial["seed"]), "reset")
    for key in ("code_sha256", "model_sha256"):
        require(m[key] and all(len(s)==64 and int(s,16)>=0 for s in m[key].values()), key)
    equal(m["initial_y_m"], float(trial["initial_y_m"]))
    equal(m["initial_knee_offset_rad"], float(trial["initial_knee_offset_rad"]))
    equal(m["depth_delay_ticks"], int(trial["depth_delay_ticks"]))
    equal(m["landing_hold_s"], float(trial["landing_hold_s"]))
    for field, col in (("riser_height_m","rise_m"), ("going_m","going_m"), ("step_count","step_count"),
                       ("start_x_m","approach_m"), ("width_m","width_m")):
        equal(terrain["design"][field], float(trial[col]))
    for bundle in (p, c, f):
        for name, a in bundle.items():
            if a.dtype.kind == "f" and name != "contact_slip_speed_m_s":
                require(np.isfinite(a).all(), name)
    n, k = m["inferences"], m["candidate_steps"]
    for key, size in (("raw_body",96), ("normalized_body",96), ("body_history",768), ("embedding",128),
                      ("actor_input",896), ("action",29), ("previous_action",29)):
        equal(p[key].shape, (n, size))
    equal(p["encoder_input"].shape, (n,8,18,32))
    close(p["time_s"], np.arange(n) * m["policy_dt_s"])
    equal(f["inference_id"], np.floor_divide(f["physics_step"], round(m["policy_dt_s"] / m["physics_dt_s"])))
    first = np.searchsorted(f["time_pre_s"], p["time_s"])
    equal(p["time_s"], f["time_pre_s"][first])
    equal(p["raw_body"][:,6:9], c["velocity_command"])
    equal(p["raw_body"][:,9:38], f["q_pre_rad"][first] * c["signs"] - c["q_default_policy_rad"])
    equal(p["raw_body"][:,38:67], f["dq_pre_rad_s"][first] * c["signs"])
    equal(p["raw_body"][:,67:], p["previous_action"])
    rot = rotation(f["body_quat_wxyz"][first[1:]-1, 0])
    close(p["raw_body"][1:, :3], (rot.transpose(0,2,1) @ f["body_twist_world"][first[1:]-1,0,:3,None])[:,:,0])
    close(p["raw_body"][1:,3:6], -rot[:,2])
    equal(c["raw_policy_target_rad"], c["q_default_policy_rad"] + c["action_scale"]*p["action"])
    equal(c["previous_target_rad"][1:], c["applied_target_rad"][:-1])
    equal(c["position_clip_mask"], np.abs(c["mapped_target_rad"]-c["position_clipped_rad"]) > 1e-10)
    equal(c["rate_clip_mask"], np.abs(c["position_clipped_rad"]-c["applied_target_rad"]) > 1e-10)
    lower, upper = c["lower_rad"], c["upper_rad"]
    equal(f["position_margin_rad"], np.minimum(f["q_post_rad"]-lower, upper-f["q_post_rad"]))
    equal(f["velocity_margin_rad_s"], c["max_dq_rad_s"]-abs(f["dq_post_rad_s"]))
    equal(f["torque_margin_nm"], c["max_torque_nm"]-abs(f["torque_actual_nm"]))
    for key, shape in (("body_xyz_m",(3,3)), ("body_quat_wxyz",(3,4)), ("body_twist_world",(3,6)), ("foot_clearance_m",(2,))):
        equal(f[key].shape, (k,*shape))
    close(np.linalg.norm(f["body_quat_wxyz"], axis=-1), 1.)
    depth = audit_depth(z, f, m)
    contacts = audit_contacts(d, f)
    mask = f["accepted"]
    last = np.flatnonzero(mask)[-1]
    equal(out["last_torso_xyz_m"], f["body_xyz_m"][last,0])
    equal(out["hardware_limits"]["last_accepted_sim_time_s"], f["time_post_s"][last])
    bad = k - int(mask.sum())
    equal(mask, np.arange(k) <= last)
    equal((d / "rejected_step.json").exists(), bool(bad))
    state = [json.loads(line) for line in (d/"state/samples.jsonl").read_text().splitlines()]
    for s in state:
        equal(len(s["joints"]), 29)
        require(s["motor_bus_voltage_v"] is None and s["bms"] is None and s["imu"]["temperature_c"] is None
                and all(j["temperature_casing_c"] is None and j["temperature_winding_c"] is None for j in s["joints"]), "physical telemetry")
    violations = []
    if bad:
        equal(bad, 1)
        rejected = read(d/"rejected_step.json")
        equal((rejected["episode_id"], rejected["phase"]), (d.name, "state_after_integration"))
        equal(rejected["accepted"], False)
        equal(rejected["candidate_sim_s"], f["time_post_s"][-1])
        equal(rejected["inference_id"], f["inference_id"][-1])
        equal(state[-1]["sim_time_s"], f["time_pre_s"][-1])
        state_by_name = {j["name"]:j for j in state[-1]["joints"]}
        for field, key in (("q_pre_rad","q_rad"), ("dq_pre_rad_s","dq_rad_s")):
            equal([state_by_name[n][key] for n in f["joint_names"]], f[field][-1])
        for field, low, high in (("q_post_rad",lower,upper), ("dq_post_rad_s",-c["max_dq_rad_s"],c["max_dq_rad_s"]),
                                 ("torque_actual_nm",-c["max_torque_nm"],c["max_torque_nm"])):
            values = f[field][-1]
            for j in np.flatnonzero((values<low) | (values>high)):
                violations.append({"field":field, "joint":str(f["joint_names"][j]), "index":int(j), "value":values[j],
                                   "lower":low[j], "upper":high[j], "excess":max(low[j]-values[j],values[j]-high[j])})
        require(violations == rejected["violations"], "candidate values do not explain rejection")
    trajectory = rows(d/"trajectory.csv")
    times = np.array([float(r["sim_time_s"]) for r in trajectory])
    ids = np.rint(times / m["physics_dt_s"]).astype(int)-1
    require(mask[ids].all() and np.all(np.diff(ids) > 0), "trajectory contains invalid time")
    close(times, f["time_post_s"][ids])
    close([[float(r["torso_"+axis+"_m"]) for axis in "xyz"] for r in trajectory], f["body_xyz_m"][ids,0])
    caps = out["hardware_limits"]["command_clips"]
    equal(caps["position_joint_updates"], int(c["position_clip_mask"].sum()))
    equal(caps["target_rate_joint_updates"], int(c["rate_clip_mask"].sum()))
    equal(caps["torque_joint_substeps"], int((np.abs(f["torque_requested_nm"] - f["torque_applied_nm"]) > 1e-10).sum()))
    prefix = trial["raw_path"] + "/"
    members = sorted((path[len(prefix):], sha) for path, sha in hashes.items() if path.startswith(prefix))
    proof = hashlib.sha256("".join(f"{sha}  {path}\n" for path, sha in members).encode()).hexdigest()
    return dict(episode_id=d.name, stage=trial["stage"], raw_path=trial["raw_path"], source_commit=m["source_commit"],
                **result, rejected_candidates=bad, recorded_violations=len(violations),
                position_violations=sum(v["field"]=="q_post_rad" for v in violations),
                velocity_violations=sum(v["field"]=="dq_post_rad_s" for v in violations),
                actual_torque_violations=sum(v["field"]=="torque_actual_nm" for v in violations),
                sensor_reused_inferences=int(np.count_nonzero(np.diff(p["frame_id"][:,-1])==0)),
                **depth, **contacts, trajectory_rows=len(trajectory), sdk_state_samples=len(state),
                position_command_clips=caps["position_joint_updates"], rate_command_clips=caps["target_rate_joint_updates"],
                torque_command_clips=caps["torque_joint_substeps"], verified_files=len(members), inventory_sha256=proof)


def audit_front(front, matrix, trials):
    hashes = {}
    for line in (PRIOR/"front-sha256.txt").read_text().splitlines():
        sha, path = line.split(maxsplit=1)
        equal(digest(front/path), sha)
        hashes[path] = sha
    require(set(hashes) == {str(p.relative_to(front)) for p in front.rglob("*") if p.is_file()}, "unindexed VGA files")
    captures = read(front/"measurements.json")
    records = []
    for cap in captures:
        eid, view = cap["run_id"], cap["view"]
        d = front/eid/view
        frame, surfaces = read(d/"frame.json"), read(d/"surfaces.json")
        cam = frame["camera"]
        depth = np.load(d/"depth_m.npy", allow_pickle=False)
        h = arrays(d/"height_map.npz")
        equal(depth.shape, tuple(cam["size_px"][::-1]))
        matrix_rot = np.array(cam["rotation_to_world"])
        close(matrix_rot.T @ matrix_rot, np.eye(3))
        close(np.linalg.det(matrix_rot), 1.)
        require(np.isfinite(cam["translation_world_m"]).all(), "camera position")
        for name in ("fx_px","fy_px","cx_px","cy_px"):
            require(np.isfinite(cam[name]), f"VGA intrinsics {name}")
        equal(frame["run_id"], eid)
        equal((cap["physics_step"], cap["sim_time_s"]), (frame["physics_step"], frame["sim_time_s"]))
        sim = matrix/trials[eid]["raw_path"]
        require(cap["design"] == read(sim/"terrain.json")["design"], "VGA design does not match simulation")
        step = frame["physics_step"]
        if step is None:
            equal(frame["sim_time_s"], 0.)
        else:
            with np.load(sim/"physics_steps.npz") as f:
                equal(f["accepted"][step], True)
                equal(f["time_post_s"][step], frame["sim_time_s"])
        valid = np.isfinite(depth)
        equal(valid.sum(), cap["valid_pixels"])
        equal(valid.sum(), surfaces["valid_depth_sample_count"])
        equal(cap["depth_sha256"], hashes[f"{eid}/{view}/depth_m.npy"])
        vals = depth[valid].astype(float)
        require(np.all((vals>=cam["range_m"][0]-1e-6)&(vals<=cam["range_m"][1]+1e-6)), "VGA range")
        close(vals/cam["depth_unit_m"], np.rint(vals/cam["depth_unit_m"]), .0002)
        equal(h["observed"], np.isfinite(h["measured_z_m"]))
        equal(h["observed"].sum(), cap["height_map_observed_cells"])
        equal(h["observed"].size, cap["height_map_cells"])
        if h["observed"].any():
            close(np.abs(h["measured_z_m"]-h["eval_truth_z_m"])[h["observed"]].mean(), cap["height_map_observed_mae_m"], 1e-7)
        records.append(dict(episode_id=eid, view=view, accepted_physics_step=step, time_s=cap["sim_time_s"],
                            valid_pixels=cap["valid_pixels"], invalid_pixels=int((~valid).sum()),
                            observed_map_cells=cap["height_map_observed_cells"], total_map_cells=cap["height_map_cells"],
                            observed_surface_count=len(surfaces["treads"]), depth_npy_sha256=cap["depth_sha256"]))
    return records, len(hashes)


def audit_parity(path):
    pairs = []
    for expected in read(PRIOR/"recording-parity.json"):
        tracked = path/Path(expected["full_trace_folder"]).name
        reference = path/Path(expected["reference_folder"]).name
        results = [read(d/"result.json") for d in (tracked, reference)]
        for data in results:
            data.pop("session_opened_utc")
            data.pop("trace_status", None)
        require(results[0] == results[1], f"logging changes result {tracked}")
        for name, h in expected["shared_sha256"].items():
            equal(digest(tracked/name), h)
            equal(digest(reference/name), h)
        require(validate(tracked) == expected["validated"], "parity episode differs")
        pairs.append(dict(on=tracked.name, off=reference.name, outcome=results[0]["outcome"],
                          identical_files=expected["shared_sha256"]))
    return pairs


def source_provenance(meta):
    commit = meta["source_commit"]
    paths = subprocess.check_output(["git", "-C", str(ROOT), "ls-tree", "-r", "--name-only", commit], text=True).splitlines()
    files = {}
    for name, expected in meta["code_sha256"].items():
        match = [p for p in paths if p.endswith("/"+name)]
        require(len(match)==1, f"ambiguous source path for {name}")
        blob = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{commit}:{match[0]}"])
        equal(hashlib.sha256(blob).hexdigest(), expected)
        files[match[0]] = expected
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--front", type=Path, required=True)
    parser.add_argument("--parity", type=Path, help="Optional raw logging-on/off pairs")
    parser.add_argument("--out", type=Path, required=True, help="New directory for audit evidence")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with gzip.open(PRIOR/"raw-files.csv.gz","rt") as stream:
        inventory = list(csv.DictReader(stream))
    hashes = {}
    for row in inventory:
        path = row["path_under_matrix_root"]
        full = args.matrix/path
        require(path not in hashes, "duplicate file")
        equal(full.stat().st_size, int(row["bytes"]))
        equal(digest(full), row["sha256"])
        hashes[path] = row["sha256"]
    require(set(hashes) == {str(p.relative_to(args.matrix)) for p in args.matrix.rglob("*") if p.is_file()}, "unindexed matrix files")
    trials = rows(PRIOR/"trials.csv")
    unique = {r["episode_id"]:r for r in trials if r["reused"] == "False"}
    require(len(unique)==len([r for r in trials if r["reused"]=="False"]), "duplicate episode")
    verified = []
    counts = defaultdict(dict)
    for eid, trial in unique.items():
        try:
            verified.append(audit_episode(args.matrix/trial["raw_path"], trial, hashes, counts))
        except Exception as exc:
            raise ValueError(f"Audit failed for {eid}") from exc
    field_rows = []
    for bundle in counts.values():
        for record in bundle.values():
            record["shape_per_sample"] = " | ".join(sorted(record["shape_per_sample"]))
            record["dtype"] = " | ".join(sorted(record["dtype"]))
            field_rows.append(record)
    csv_out(args.out/"lab-fields.csv", field_rows)
    front, front_files = audit_front(args.front, args.matrix, unique)
    csv_out(args.out/"lab-episodes.csv", verified)
    csv_out(args.out/"lab-original-vga.csv", front)
    counters = {key:sum(r[key] for r in verified) for key in verified[0]
                if isinstance(verified[0][key], int) and not isinstance(verified[0][key], bool)}
    summary = dict(schema="lab-data-audit-v1", unique_episodes=len(verified), referenced_trials=len(trials)-len(unique),
                   npz_fields=len(field_rows), invalid_episodes=sum(r["classification"]=="INVALID" for r in unique.values()),
                   trials_csv_rows=len(trials), outcome_counts=dict(Counter(r["outcome"] for r in verified)),
                   stage_counts=dict(Counter(r["stage"] for r in verified)), totals=counters,
                   original_vga_views=len(front), original_vga_episodes=len({r["episode_id"] for r in front}),
                   vga_files_sha256_checked=front_files, matrix_files_sha256_checked=len(hashes),
                   matrix_bytes_sha256_checked=sum(int(r["bytes"]) for r in inventory),
                   min_valid_depth_m=min(r["min_valid_m"] for r in verified),
                   max_valid_depth_m=max(r["max_valid_m"] for r in verified),
                   inventory_entry_format="SHA256 of sorted relative paths, each SHA256 + two spaces + path + LF",
                   historical_trials_sha256=digest(PRIOR/"trials.csv"),
                   historical_raw_files_gz_sha256=digest(PRIOR/"raw-files.csv.gz"),
                   historical_vga_hashlist_sha256=digest(PRIOR/"front-sha256.txt"))
    meta = read(args.matrix/next(iter(unique.values()))["raw_path"]/"manifest.json")
    summary["recorded_source_commit"] = meta["source_commit"]
    summary["recorded_source_files_sha256_verified"] = source_provenance(meta)
    if args.parity:
        summary["logging_parity"] = audit_parity(args.parity)
    cam = meta["camera"]
    size = np.array(cam["policy_grid_px"])
    focal = size / (2*np.tan(np.radians(cam["policy_grid_fov_deg"]) / 2))
    center = (size - 1)/2
    camera_cfg = {key:cam[key] for key in ("policy_grid_px","policy_grid_fov_deg","nominal_mount_xyz_m","nominal_mount_quat_wxyz",
                                           "physical_working_axial_range_m","depth_unit_m","capture_hz","inference_hz","encoder_saturation_m")}
    for trial in unique.values():
        other = read(args.matrix/trial["raw_path"]/"manifest.json")
        for k in ("source_commit","code_sha256","model_sha256","xml_sha256","urdf_sha256"):
            require(other[k] == meta[k], "heterogeneous inputs: "+k)
        actual = other["camera"]
        require({k:actual[k] for k in camera_cfg} == camera_cfg, "heterogeneous camera config")
    supplemental = dict(applicable_episode_ids="lab-episodes.csv:episode_id", origin="derived from recorded parameters and recorded rollout implementation",
                        projection="pixels indexed from 0 at pixel centres: u=cx-fx*y_left/x_forward, v=cy-fy*z_up/x_forward",
                        camera_manifest_fields=camera_cfg,
                        policy_grid_intrinsics_px=dict(fx=float(focal[0]),fy=float(focal[1]),cx=float(center[0]),cy=float(center[1])),
                        encoder_crop_intrinsics_px=dict(fx=float(focal[0]),fy=float(focal[1]),cx=float(center[0]-16),cy=float(center[1]-18)),
                        threshold_source="simulation/policy/rollout.py; source hashes in each original manifest",
                        evaluator=dict(fall_if_torso_z_below_m=.4,fall_if_torso_up_z_below=.5,fall_if_any_nonfinite_qpos=True,
                                       landing_x_closed_interval=["course.finish_x_m","course.landing_end_x_m"],
                                       landing_abs_y_below="course.width_m/2",landing_torso_up_z_above=.8,
                                       landing_torso_z_above="course.landing_z_m + 0.5 m",
                                       both_feet_most_recent_landing_contact_age_below_s=.5,continuous_on_top_at_least_s=.25,
                                       scoring_tick_s=.02,hold_requires_both_feet_current_landing_contact=True,
                                       hold_world_horizontal_torso_speed_at_most_m_s=.10,
                                       required_hold_s="manifest.landing_hold_s", rollout_limit_s="manifest.duration_limit_s"))
    for name, data in (("lab-audit.json",summary),("lab-derived-config.json",supplemental)):
        with (args.out/name).open("x") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
