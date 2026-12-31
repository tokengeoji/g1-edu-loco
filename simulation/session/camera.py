# Author: Codex (IIC)
"""Export a head-camera measurement and the last policy observation from the live world."""

import numpy as np

from g1_recording.session import create_part, run_path, write_json
from simulation.mujoco.terrain_depth import CAMERA, SCALE_M, capture, head_manifest, write_head_frame


def save_policy_camera(out, world):
    if world.policy is None:
        return {"status": "unused_by_controller"}
    policy = world.policy
    if policy.last_encoder_input is None:
        return {"status": "awaiting_first_inference"}

    # These arrays came from the last call to observe(), immediately before its
    # physics step. Re-rendering at the current pose would give a later sample.
    camera = world.robot.camera
    raw = camera.last_axial_m
    batch = policy.last_encoder_input
    times = np.asarray(policy.last_frame_times_s).tolist()
    np.save(out / "policy_depth_m.npy", raw, allow_pickle=False)
    np.save(out / "policy_input.npy", batch, allow_pickle=False)
    return {
        "status": "sampled", "source": "torso_mounted_policy_rays",
        "sample_sim_time_s": times[-1], "frame_sim_times_s": times,
        "raw_axial_m": {"file": "policy_depth_m.npy", "shape": list(raw.shape), "dtype": str(raw.dtype),
                        "invalid": "NaN", "valid_pixels": int(np.isfinite(raw).sum())},
        "encoder_input": {"file": "policy_input.npy", "shape": list(batch.shape), "dtype": str(batch.dtype),
                          "axes": ["batch", "time_oldest_first", "row", "column"],
                          "normalized_range": [0., 1.], "normalization_max_m": float(camera.depth_range[1]),
                          "min": float(batch.min()), "max": float(batch.max())},
    }


def capture_camera(world, runs_dir, name):
    """Save one synchronized RGB–depth pair and calibrated pose on the world-owner thread."""
    run = run_path(runs_dir, name)
    status = world.status()
    sim_time_s = status["sim_time_s"]
    rgb, z16, intrinsics, calibration = capture(world.model, world.data, pose="live_simulation")
    valid = z16[z16 != 0]
    info = {
        "directory": str(run / "depth"), "sim_time_s": sim_time_s, "pose_epoch": world.pose_epoch,
        "mode": world.mode, "terrain": world.truth["terrain"], "fsm_id": world.fsm_id,
        "controller_backend": status["controller_backend"], "paused": world.paused,
        "inspection_camera": {
            "name": CAMERA, "rgb_file": "rgb.png", "raw_depth_file": "frames/000000.npy",
            "depth_shape": list(z16.shape), "depth_scale_m": SCALE_M, "valid_pixels": int(valid.size),
            "valid_fraction": valid.size / z16.size,
            "min_axial_m": int(valid.min()) * SCALE_M if valid.size else None,
            "max_axial_m": int(valid.max()) * SCALE_M if valid.size else None,
        },
    }
    model_name = f"ideal_pinhole_on_g1_{len(world.joints)}dof"
    manifest = head_manifest(world.truth["terrain"], model_name, intrinsics)
    with create_part(runs_dir, name, "depth", manifest) as out:
        write_head_frame(out, rgb, z16, calibration, world.truth, sim_time_s)
        info["policy_camera"] = save_policy_camera(out, world)
        write_json(out / "capture.json", info)
    return info
