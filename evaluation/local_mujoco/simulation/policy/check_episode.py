# Author: Codex (IIC)
"""Check timestamps, model inputs, controller outputs and rollback in one recorded rollout."""
import argparse
import json
from pathlib import Path

import numpy as np


def validate(folder):
    meta = json.loads((folder / "manifest.json").read_text())
    result = json.loads((folder / "result.json").read_text())
    if meta["status"] != "COMPLETE" or result["trace_status"] != "COMPLETE":
        raise ValueError(f"Incomplete episode {folder}")
    equal = np.testing.assert_array_equal
    close = np.testing.assert_allclose
    with np.load(folder / "policy_steps.npz") as p, np.load(folder / "depth_frames.npz") as d, \
            np.load(folder / "commands.npz") as c, np.load(folder / "physics_steps.npz") as f:
        for data in (p, d, c):
            equal(data["run_id"], meta["run_id"])
        equal(f["episode_id"], meta["run_id"])
        equal(f["joint_names"], c["joint_names"])
        equal(p["inference_id"], np.arange(meta["inferences"]))
        equal(c["inference_id"], p["inference_id"])
        equal(c["time_s"], p["time_s"])
        equal(f["physics_step"], np.arange(meta["candidate_steps"]))
        equal(d["frame_id"], np.arange(meta["frames"]))
        equal(d["invalid_mask"], ~np.isfinite(d["raw_axial_m"]))
        ids = p["frame_id"]
        equal(d["exposure_s"][ids], p["exposure_s"])
        equal(d["processed"][ids], p["encoder_input"])
        equal(p["time_s"][:, None] - p["exposure_s"], p["frame_age_s"])
        if np.any(p["frame_age_s"] < 0):
            raise ValueError("Future exposure")
        equal(p["actor_input"], np.concatenate((p["body_history"], p["embedding"]), axis=1))
        if meta["inferences"]:
            equal(p["previous_action"][0], np.zeros(29))
            equal(p["previous_action"][1:], p["action"][:-1])
            ix = np.arange(meta["inferences"])[:, None]
            indices = np.maximum(0, ix - np.arange(7, -1, -1))
            terms = np.split(p["normalized_body"], [3, 6, 9, 38, 67], axis=1)
            equal(p["body_history"], np.concatenate([t[indices].reshape(len(t), -1) for t in terms], axis=1))
            measured = np.split(p["raw_body"].astype(np.float32), [3, 6, 9, 38, 67], axis=1)
            equal(p["normalized_body"], np.concatenate([t*s for t,s in zip(measured, meta["body_scales"])], axis=1))
            # Each negative history index refers to a policy tick. Select the last actual exposure by time,
            # shifted by any configured 30 Hz camera exposure delay (clamped at exposure 0).
            selected = np.maximum(0, ix - 5*np.arange(7,-1,-1) - meta["depth_delay_ticks"])
            delay_exposures = int(meta.get("depth_delay_exposures", 0))
            expected = np.maximum(0, np.searchsorted(d["exposure_s"], p["time_s"][selected], side="right") - 1 - delay_exposures)
            equal(ids, expected)
        target = (c["q_default_policy_rad"] + c["action_scale"]*p["action"])*c["signs"]
        equal(c["mapped_target_rad"], target)
        equal(c["position_clipped_rad"], np.clip(target,c["lower_rad"],c["upper_rad"]))
        delta = .02*c["max_dq_rad_s"]
        prev = c["previous_target_rad"]
        applied = np.clip(np.clip(target, prev-delta, prev+delta), c["lower_rad"], c["upper_rad"])
        equal(c["applied_target_rad"], applied)
        ids = f["inference_id"]
        equal(f["torque_requested_nm"], c["kp"]*(applied[ids]-f["q_pre_rad"])-c["kd"]*f["dq_pre_rad_s"])
        v, tau = f["dq_pre_rad_s"], f["torque_requested_nm"]
        bounded = np.clip(tau, -c["max_torque_nm"], c["max_torque_nm"])
        driving = ((v >= c["max_dq_rad_s"]) & (bounded > 0)) | ((v <= -c["max_dq_rad_s"]) & (bounded < 0))
        equal(f["torque_applied_nm"], np.where(driving, 0., bounded))
        equal(f["torque_actual_nm"], f["torque_applied_nm"])
        ok = f["accepted"]
        equal(np.count_nonzero(ok), meta["accepted_steps"])
        equal(f["q_pre_rad"][1:], f["q_post_rad"][:-1])
        equal(f["dq_pre_rad_s"][1:], f["dq_post_rad_s"][:-1])
        close(f["time_post_s"] - f["time_pre_s"], meta["physics_dt_s"], atol=1e-12, rtol=0)
        margins = [f[name] for name in ("position_margin_rad", "velocity_margin_rad_s", "torque_margin_nm")]
        equal(ok, np.logical_and.reduce([(np.isfinite(m) & (m>=0)).all(axis=1) for m in margins]))
        if len(ok) and not ok[-1]:
            rejected = json.loads((folder / "rejected_step.json").read_text())
            equal(rejected["physics_step"], len(ok)-1)
            close(result["sim_time_s"], rejected["last_accepted_sim_s"], atol=1e-9)
        if result["terrain"] == "stairs_up_down":
            if __package__:
                from .check_continuous import check_continuous
            else:
                from check_continuous import check_continuous
            check_continuous(result, f, c)
        return dict(frames=meta["frames"], inferences=meta["inferences"], candidate_steps=len(ok),
                    accepted_steps=int(ok.sum()), outcome=result["outcome"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.episodes:
        print(path.name, json.dumps(validate(path), sort_keys=True))
