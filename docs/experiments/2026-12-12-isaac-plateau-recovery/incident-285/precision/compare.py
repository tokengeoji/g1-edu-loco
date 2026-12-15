"""Compare the two PPO 285 material panels after subtracting each physical lane's Y."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
from simulation.isaaclab.stair_slip_history_inputs import digest


def inputs(path, record):
    dataset = path.parent / record["dataset"]["path"]
    if digest(path) != path.parent.name or digest(dataset) != record["dataset"]["sha256"]:
        raise ValueError("The content-addressed receipt or dataset failed verification")
    with np.load(dataset, allow_pickle=False) as ar:
        out = {}
        for stream, clock, names in [
            ("action", "episode_tick", ("body_history", "behavior_mean", "requested_command", "command")),
            ("depth", "exposure_tick", ("processed", "raw_axial_m", "left_axial_m", "right_axial_m")),
        ]:
            ticks, slots = ar[f"{stream}_{clock}"], ar[f"{stream}_slot"]
            start = ticks == 0
            if not np.array_equal(slots[start], np.arange(75)):
                raise ValueError("Missing initial per-lane action or stereo exposure")
            for name in names:
                out[f"{stream}_{name}"] = ar[f"{stream}_{name}"][start]
            if stream == "action":
                requests = ar["action_requested_command"]
                out["clock_and_request"] = [(ticks[slots == i], requests[slots == i]) for i in range(75)]
    return out


def peak(a, b):
    return float(np.max(abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def compare(before, after):
    before, after = [Path(p) for p in (before, after)]
    records = [json.loads(p.read_bytes()) for p in (before, after)]
    a, b = records
    for key in (
        "seed",
        "physics_dt_s",
        "checkpoint_sha256",
        "behavior_policy_sha256",
        "policy_mode",
        "gait_rule_id",
    ):
        if a[key] != b[key]:
            raise ValueError(f"Mismatched {key}")
    if a["checkpoint_sha256"] != "2bc813365c80c228294d1d16eae10284886c39da77021e4d19f83118fe71f6f8":
        raise ValueError("Unexpected PPO 285 material bootstrap")
    fields = [inputs(p, d) for p, d in zip((before, after), records)]
    rows = []
    for i, (l, r) in enumerate(zip(a["lanes"], b["lanes"], strict=True)):
        for key in ("slot", "course", "rise_m", "going_m"):
            if l[key] != r[key]:
                raise ValueError(f"Unmatched slot {i} {key}")
        if l["course_geometry"]["command_experiment"] != r["course_geometry"]["command_experiment"]:
            raise ValueError("Unmatched operator protocol")
        if l["course_geometry"]["geometry"] != r["course_geometry"]["geometry"]:
            raise ValueError("Local course geometry differs")
        geom = r["course_geometry"]["collider_geometry"]
        if (
            geom["lane_layout"] != "compact-yz-v1"
            or "relative to lane_world_z_m" not in geom["recorded_pose_and_contact_frame"]
        ):
            raise ValueError("Unexpected coordinate frame")
        clocks, requests = zip(*(f["clock_and_request"][i] for f in fields))
        n = min(map(len, clocks))
        if not np.array_equal(clocks[0][:n], clocks[1][:n]) or not np.array_equal(
            requests[0][:n], requests[1][:n]
        ):
            raise ValueError(f"External forward requests diverged on the common prefix of slot {i}")
        initial = {}
        for name in l["initial_state"]:
            states = [np.array(x["initial_state"][name], dtype=float) for x in (l, r)]
            if name in ("root", "foot_pose", "torso_pose"):
                for data, lane in zip(states, (l, r)):
                    data[..., 1] -= lane["lane_world_y_m"]
            initial[name] = peak(*states)
        camera = {}
        for k in ("depth_raw_axial_m", "depth_left_axial_m", "depth_right_axial_m", "depth_processed"):
            m1, m2 = (f[k][i].astype(float) for f in fields)
            valid1, valid2 = np.isfinite(m1), np.isfinite(m2)
            shared = valid1 & valid2
            delta = abs(m1[shared] - m2[shared])
            camera[k] = dict(
                valid_mask_changed=int(np.count_nonzero(valid1 != valid2)),
                shared=int(shared.sum()),
                max=float(delta.max(initial=0)),
                above_1cm=int((delta > 0.01).sum()) if k != "depth_processed" else None,
                above_0p01_normalized=int((delta > 0.01).sum()) if k == "depth_processed" else None,
            )
        rows.append(
            dict(
                slot=i,
                course=l["course"],
                rise_m=l["rise_m"],
                going_m=l["going_m"],
                world_y_before=l["lane_world_y_m"],
                compact_yz=[r["lane_world_y_m"], geom["lane_world_z_m"]],
                outcomes=[l["outcome"], r["outcome"]],
                common_equal_requested_command_rows=n,
                initial_max_abs_error=initial,
                first_frame=camera,
                initial_body_max_abs=peak(*(f["action_body_history"][i] for f in fields)),
                initial_action_max_abs=peak(*(f["action_behavior_mean"][i] for f in fields)),
            )
        )
    summary = {
        k: max(r["initial_max_abs_error"][k] for r in rows) for k in rows[0]["initial_max_abs_error"]
    }
    frame = {}
    for name in rows[0]["first_frame"]:
        v = [r["first_frame"][name] for r in rows]
        frame[name] = dict(
            total_validity_changes=sum(m["valid_mask_changed"] for m in v),
            total_shared=sum(m["shared"] for m in v),
            max_abs=max(m["max"] for m in v),
            changed_lanes=sum(m["max"] > 0 or m["valid_mask_changed"] > 0 for m in v),
            over_1cm=sum(m["above_1cm"] for m in v) if v[0]["above_1cm"] is not None else None,
            over_0p01_normalized=sum(m["above_0p01_normalized"] for m in v)
            if name == "depth_processed"
            else None,
        )
    return dict(
        checkpoint_sha256=a["checkpoint_sha256"],
        actor_sha256=a["behavior_policy_sha256"],
        gait=a["gait_rule_id"],
        seed=a["seed"],
        trials=len(rows),
        receipts=[str(before), str(after)],
        receipt_sha256=[digest(before), digest(after)],
        common_matched_50hz_command_rows=sum(r["common_equal_requested_command_rows"] for r in rows),
        initial_local_state_max_abs=summary,
        first_frame=frame,
        initial_action_max_abs=max(r["initial_action_max_abs"] for r in rows),
        initial_body_max_abs=max(r["initial_body_max_abs"] for r in rows),
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("output_dir", type=Path)
    args = p.parse_args()
    result = compare(args.baseline, args.candidate)
    verifier = runpy.run_path(str(Path(__file__).resolve().parents[1] / "material/online.py"))["verify"]
    verified = verifier(args.candidate)
    evidence = runpy.run_path(str(Path(__file__).with_name("finish.py")))["evidence"]
    verified["independent_finish_local_coordinates"] = evidence(args.candidate)
    for name, doc in [("layout-paired", result), ("compact-material-285", verified)]:
        with (args.output_dir / (name + ".json")).open("x") as f:
            json.dump(doc, f, indent=2, allow_nan=False)
            f.write("\n")
