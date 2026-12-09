# Author: Codex (IIC)
"""Verify native sensor provenance, policy hooks, guarded transitions and compare paired baseline runs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def write_sample(output, path, signals, trace, meta, report, trace_meta):
    # Named stairs has a single policy call, rejected before the first integration.
    assert len(trace["policy_time_s"]) == 1 and len(signals["after_time_s"]) == 0
    used = np.unique(signals["policy_term_capture_ids"][0])
    sample = {
        "episode_id": "native-collection-1210/" + path.name, "policy_time_s": trace["policy_time_s"],
        "actual_capture_ids": used, "capture_time_s": signals["capture_time_s"][used],
        "camera_frame": signals["camera_frame"][used], "ray_distance_m": signals["ray_distance_m"][used],
        "invalid_rays": signals["invalid_rays"][used], "raw_depth_m": signals["raw_depth_m"][used],
        "processed_depth": signals["processed_depth"][used], "policy_observation": trace["policy_observation"],
        "rejection_json": json.dumps(report["rejected"]),
        "action_joint_names": np.asarray(trace_meta["action_target_names"]),
        "command_joint_names": np.asarray(report["joint_names"]),
        "terrain_xyz_m": report["initial_terrain"]["origin_xyz_m"],
        "terrain_profile_dx_z_m": meta["terrain_profile_dx_z_m"],
        "pt_sha256": meta["assets"]["model_57000.pt"],
    }
    for key in ("before_link_xyz_m", "before_link_quat_wxyz", "request_rad", "delayed_rad", "candidate_start_s",
                "pre_q_rad", "pre_dq_rad_s", "delayed_source_physics_step"):
        sample[key] = trace[key]
    for key in ("encoder_input", "actor_input", "actor_output", "depth_embedding", "policy_term_capture_ids",
                "policy_term_selected_slots", "policy_term_time_s", "before_foot_contact", "before_actuator_force_nm",
                "before_contact_geom_ids", "before_contact_wrench_contact_frame", "requested_pd_torque_nm",
                "native_capped_pd_torque_nm", "scaled_target_before_clip_rad", "scaled_target_after_clip_rad",
                "after_time_s", "after_actuator_force_nm"):
        sample[key] = signals[key]
    np.savez_compressed(output, **sample)


def verify(root, baseline, sample_path=None):
    results = []
    for case in ("author", "stairs", "stairs-reset-target"):
        path = root / case
        report = json.loads((path / "joints.json").read_text())
        meta = json.loads((path / "diagnostic.json").read_text())
        with np.load(path / "trace.npz", allow_pickle=False) as old, np.load(path / "native-signals.npz", allow_pickle=False) as s:
            assert case == str(old["episode_id"]) == str(s["episode_id"])
            assert report["result"] == "stopped_at_joint_limit"
            event = report["rejected"]
            n, steps = len(old["policy_time_s"]), report["accepted_physics_steps"]
            q = len(old["candidate_start_s"])
            # These trials terminate before one candidate can be integrated.
            assert event["phase"] == "before_actuation" and steps == q - 1
            for name in ("actor_input", "actor_output", "depth_embedding", "encoder_input"):
                assert s[name].shape == (n, *{"actor_input": (896,), "actor_output": (29,),
                                             "depth_embedding": (128,), "encoder_input": (8, 18, 32)}[name])
                assert np.isfinite(s[name]).all()
            np.testing.assert_array_equal(s["actor_input"][:, -128:], s["depth_embedding"])
            np.testing.assert_array_equal(s["actor_output"], old["raw_action"])
            np.testing.assert_array_equal(old["policy_observation"][:, 768:].reshape(n, 8, 18, 32),
                                          s["policy_term_depth_image"])
            np.testing.assert_array_equal(s["processed_depth"][s["policy_term_capture_ids"]], s["policy_term_depth_image"])
            np.testing.assert_array_equal(s["processed_depth"][s["sensor_history_capture_ids"]], s["sensor_history"])
            assert np.all(s["capture_time_s"][s["policy_term_capture_ids"]] <= old["policy_time_s"][:, None] + 1e-9)
            np.testing.assert_array_equal(s["before_time_s"], old["candidate_start_s"])
            np.testing.assert_array_equal(s["after_time_s"], old["post_time_s"] if steps else [])
            np.testing.assert_array_equal(s["invalid_rays"], s["ray_distance_m"] < 0)
            for phase, num in (("before", q), ("after", steps)):
                assert s[phase + "_foot_contact"].shape == (num, 2)
                assert s[phase + "_actuator_force_nm"].shape == (num, 29)
                assert s[phase + "_world_angular_linear_velocity"].shape == (num, 3, 6)
                idx = s[phase + "_contact_sample"]
                assert np.all((idx >= 0) & (idx < num))
                assert s[phase + "_contact_wrench_contact_frame"].shape == (len(idx), 6)
                assert np.isfinite(s[phase + "_contact_wrench_contact_frame"]).all()
            for name in ("requested_pd_torque_nm", "native_capped_pd_torque_nm", "target_velocity_rad_s", "delayed_velocity_rad_s"):
                assert s[name].shape == (q, 29) and np.isfinite(s[name]).all()
            paired = ""
            if baseline is not None and case != "author":
                with np.load(baseline / case / "trace.npz", allow_pickle=False) as ref:
                    k = set(ref.files) - {"episode_id"}
                    assert all(key in old and old[key].shape == ref[key].shape for key in k)
                    paired = max(float(np.max(np.abs(old[key] - ref[key]))) for key in k)
            trace_meta = json.loads((path / "native-signals.json").read_text())
            action_names = trace_meta["action_target_names"]
            order = [action_names.index(name) for name in report["joint_names"]]
            sign = np.asarray([-1 if name.startswith("waist_") else 1 for name in report["joint_names"]])
            # Reconstruct each physical target directly from the recorded active action term.
            policy_idx = np.searchsorted(old["policy_time_s"], old["candidate_start_s"], side="right") - 1
            robot_target = s["scaled_target_after_clip_rad"] - s["encoder_bias_rad"]
            np.testing.assert_array_equal(robot_target[policy_idx][:, order] * sign, old["request_rad"])
            if trace_meta["action_clip"] is None:
                np.testing.assert_array_equal(s["scaled_target_before_clip_rad"], s["scaled_target_after_clip_rad"])
            if case == "stairs" and sample_path is not None:
                write_sample(sample_path, path, s, old, meta, report, trace_meta)
            j = report["joint_names"].index(event["joint"])
            p = action_names.index(event["joint"])
            joint_action = float(old["raw_action"][-1, p])
            delta_z = (old["after_link_xyz_m"][-1, 1:, 2] - old["before_link_xyz_m"][0, 1:, 2]
                       if steps else np.zeros(2))
            results.append(dict(episode_id=case, case=case, result="FAIL", recorder_error="", tile=report["initial_terrain"]["origin_tile_type"],
                                camera_refreshes=len(s["capture_time_s"]),
                                distinct_captures_used=len(np.unique(s["policy_term_capture_ids"])), policy_calls=n, candidate_states=q,
                                integrated_steps=steps, last_sim_s=event["time_s"], rejected_field=event["field"],
                                rejected_joint=event["joint"], rejected_value=event["value"],
                                lower=event["lower"], upper=event["upper"],
                                before_contacts=len(s["before_contact_sample"]), after_contacts=len(s["after_contact_sample"]),
                                raw_action_at_joint=joint_action, requested_target_rad=old["request_rad"][-1, j],
                                delayed_target_rad=old["delayed_rad"][-1, j], final_q_rad=old["pre_q_rad"][-1, j],
                                final_dq_rad_s=old["pre_dq_rad_s"][-1, j],
                                requested_pd_nm=s["requested_pd_torque_nm"][-1, j],
                                native_capped_pd_nm=s["native_capped_pd_torque_nm"][-1, j],
                                before_state_qfrc_nm=s["before_actuator_force_nm"][-1, j],
                                left_foot_delta_z_m=delta_z[0], right_foot_delta_z_m=delta_z[1],
                                max_abs_all_paired_trace_fields=paired))
    for path in sorted(root.glob("invalid-camera-*")):
        report = json.loads((path / "joints.json").read_text())
        meta = json.loads((path / "diagnostic.json").read_text())
        assert report["result"] == "play_interrupted" and report["accepted_physics_steps"] == 0
        assert "cuda:0" in report["error"]
        with np.load(path / "trace.npz", allow_pickle=False) as trace:
            assert "raw_action" not in trace and str(trace["episode_id"]) == meta["case"]
        results.append(dict(episode_id=path.name, case=meta["case"], result="INVALID",
                            recorder_error=report["error"], policy_calls=0, candidate_states=0,
                            integrated_steps=0))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--sample", type=Path)
    a = p.parse_args()
    rows = verify(a.root, a.baseline, a.sample)
    with a.csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
