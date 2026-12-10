# Author: Codex (IIC)
"""Reconstruct selected stereo frames with individual MuJoCo rays from saved joint/torso poses."""
import argparse
import json
import hashlib
import importlib.util
from time import perf_counter
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from simulation.policy.rollout import StairPolicy, VirtualG1


def rotation(quat):
    mat = np.empty(9)
    mujoco.mju_quat2Mat(mat, quat / np.linalg.norm(quat))
    return mat.reshape(3,3)


def raw_image(robot, camera):
    width, height = camera["policy_grid_px"]
    hf, vf = np.tan(np.deg2rad(camera["policy_grid_fov_deg"]) / 2)
    eye_fov = np.tan(np.deg2rad(camera["nominal_vga_eye_fov_deg"]) / 2)
    baseline = camera["stereo_baseline_m"]
    lo, hi = camera["physical_working_axial_range_m"]
    model, data = robot.model, robot.data
    body_rotation = data.xmat[robot.torso].reshape(3, 3)
    origin = data.xpos[robot.torso] + body_rotation @ camera["nominal_mount_xyz_m"]
    axes = body_rotation @ rotation(np.asarray(camera["nominal_mount_quat_wxyz"]))
    right_origin = origin - axes[:, 1] * baseline
    raw = np.full((height, width), np.nan, dtype=np.float32)
    labels = np.full((height, width), -1, dtype=np.int32)
    gid = np.empty((1,), dtype=np.int32)
    for row in range(height):
        for col in range(width):
            view = np.array([1., (1-2*(col+.5)/width)*hf, (1-2*(row+.5)/height)*vf])
            if np.any(np.abs(view[1:]) > eye_fov):
                continue
            along = view / np.linalg.norm(view)
            dist = mujoco.mj_ray(model, data, origin, axes @ along, None, True, robot.torso, gid)
            first_id = int(gid[0])
            axial = along[0] * dist
            if first_id < 0 or dist < robot.camera.min_ray_distance or not lo <= axial <= hi:
                continue
            right = dist * along + [0, baseline, 0]
            length = np.linalg.norm(right)
            if np.any(np.abs(right[1:]) > eye_fov * right[0]):
                continue
            second = mujoco.mj_ray(model, data, right_origin, axes @ (right / length), None, True, robot.torso, gid)
            if gid[0] < 0 or abs(second - length) > 1e-5:
                continue
            unit = camera["depth_unit_m"]
            raw[row,col] = np.rint(axial / unit) * unit
            labels[row,col] = first_id
    return raw, labels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--legacy-camera", type=Path, required=True)
    p.add_argument("--frames", type=int, nargs="+", required=True)
    args = p.parse_args()
    fld = args.folder
    meta = json.loads((fld / "manifest.json").read_text())
    geom = json.loads((fld / "terrain.json").read_text())["design"]
    policy = StairPolicy(args.checkpoint)
    settings = dict(steps=geom["step_count"], step_depth=geom["going_m"],
                    step_height=geom["riser_height_m"], approach_m=geom["start_x_m"])
    robot = VirtualG1(meta["xml"], geom["terrain"], policy.cfg, settings,
                      initial_y_m=meta["initial_y_m"], initial_knee_offset_rad=meta["initial_knee_offset_rad"])
    historical_hash = hashlib.sha256(args.legacy_camera.read_bytes()).hexdigest()
    assert historical_hash == meta["code_sha256"]["stair_depth.py"]
    legacy_spec = importlib.util.spec_from_file_location("historical_camera", args.legacy_camera)
    legacy_module = importlib.util.module_from_spec(legacy_spec)
    legacy_spec.loader.exec_module(legacy_module)
    legacy = legacy_module.HeadDepth(policy.cfg["scene"]["camera"])
    assert robot.camera.report()["ray_query"] == "mj_ray"
    checks, actions, processed = [], [], {}
    with np.load(fld / "policy_steps.npz") as inputs:
        ids_by_tick = inputs["frame_id"]
        ticks = [int(np.flatnonzero(ids_by_tick[:,-1] == i)[0]) for i in args.frames]
        required = np.unique(ids_by_tick[ticks])
    with np.load(fld / "depth_frames.npz") as depth, np.load(fld / "physics_steps.npz") as phy:
        times = depth["exposure_s"]
        for i in required.tolist():
            robot.data.qpos[:] = meta["initial_qpos"]
            if i:
                step = round(times[i]/meta["physics_dt_s"])-1
                assert phy["accepted"][step]
                target = phy["body_xyz_m"][step,0]
                quat = phy["body_quat_wxyz"][step,0]
                robot.data.qpos[robot.qidx] = phy["q_post_rad"][step]
                robot.data.qpos[:7] = [0,0,0,1,0,0,0]
                mujoco.mj_forward(robot.model, robot.data)
                base_rot = rotation(quat) @ robot.data.xmat[robot.torso].reshape(3,3).T
                base_pos = target - base_rot @ robot.data.xpos[robot.torso]
                robot.data.qpos[:3] = base_pos
                mujoco.mju_mat2Quat(robot.data.qpos[3:7], base_rot.ravel())
            mujoco.mj_forward(robot.model, robot.data)
            if i:
                np.testing.assert_allclose(robot.data.xpos[robot.torso], target, atol=1e-11, rtol=0)
            raw, ids = raw_image(robot, meta["camera"])
            robot.camera.frames_captured = 0
            qpos, qvel, ctrl = [v.copy() for v in (robot.data.qpos, robot.data.qvel, robot.data.ctrl)]
            old_time = robot.data.time
            start = perf_counter()
            robot.camera.update(robot.model,robot.data,robot.torso)
            elapsed = perf_counter()-start
            np.testing.assert_array_equal(robot.camera.latest_raw, raw)
            np.testing.assert_array_equal(np.where(np.isfinite(raw),robot.camera.geomids.reshape(raw.shape),-1), ids)
            for current, before in ((robot.data.qpos,qpos),(robot.data.qvel,qvel),(robot.data.ctrl,ctrl),(robot.data.time,old_time)):
                np.testing.assert_array_equal(current, before)
            processed[i] = robot.camera.latest_input.copy()
            if i not in args.frames:
                continue
            reference, labels = depth["raw_axial_m"][i], depth["visible_geom_id"][i]
            def compare(actual, actual_ids, other, other_ids):
                valid = np.isfinite(actual)
                joint = valid & np.isfinite(other)
                different = (actual_ids != other_ids) | (joint & (actual != other))
                crop = (slice(18,None),slice(16,48))
                return dict(shared_valid=int(joint.sum()), mask_disagreements=int((valid != np.isfinite(other)).sum()),
                            geom_disagreements=int((actual_ids != other_ids).sum()),
                            shared_depth_disagreements=int((actual[joint] != other[joint]).sum()),
                            max_shared_depth_diff_m=float(np.abs(actual[joint]-other[joint]).max()),
                            different_crop_pixels=int(different[crop].sum()),
                            stored_first_tread_pixels_disputed=int(((other_ids == robot.model.geom("iic_tread_1").id) & different)[crop].sum()))
            def capture(cutoff):
                legacy.frames_captured = 0
                legacy.ray_cutoff = cutoff
                legacy.update(robot.model, robot.data, robot.torso)
                return legacy.latest_raw.copy(), np.where(np.isfinite(legacy.latest_raw),
                         legacy.geomids.reshape(legacy.latest_raw.shape), -1)
            original = legacy.ray_cutoff
            start = perf_counter()
            prod, pids = capture(original)
            old_elapsed = perf_counter()-start
            equal = np.testing.assert_array_equal
            equal(prod, reference)
            equal(pids, labels)
            wide, wids = capture(1.e6)
            bvh = robot.model.body_bvhadr.copy()
            try:
                # Query only: skip the additional batch broad phase on a private model at rest.
                robot.model.body_bvhadr[:] = -1
                bypass, bids = capture(original)
            finally:
                robot.model.body_bvhadr[:] = bvh
                legacy.ray_cutoff = original
            checks.append(dict(frame=i, exposure_s=times[i], stored_valid=int(np.isfinite(reference).sum()),
                         stored_invalid=int(np.isnan(reference).sum()), compiled_batch_matches_archive=True,
                         corrected_scalar_matches_independent=True, state_unchanged_by_corrected_capture=True,
                         corrected_capture_wall_ms=1000*elapsed, historical_capture_wall_ms=1000*old_elapsed,
                         max_preprocessed_diff=float(np.max(np.abs(processed[i]-depth["processed"][i]))),
                         mean_abs_preprocessed_diff=float(np.mean(np.abs(processed[i]-depth["processed"][i]))),
                         cutoff_m=original, scalar_vs_stored=compare(raw,ids,reference,labels),
                         wide_batch_vs_stored=compare(wide,wids,reference,labels),
                         scalar_vs_wide=compare(raw,ids,wide,wids),
                         scalar_vs_bounds_bypassed=compare(raw,ids,bypass,bids)))
    with np.load(fld / "policy_steps.npz") as inputs:
        for tick in ticks:
            images = np.stack([processed[int(i)] for i in ids_by_tick[tick]])[None]
            code = policy.encoder.run(None, {policy.encoder.get_inputs()[0].name: images})[0]
            actor_input = np.concatenate((inputs["body_history"][tick:tick+1], code), axis=1)
            action = policy.actor.run(None, {policy.actor.get_inputs()[0].name: actor_input})[0][0]
            delta = action - inputs["action"][tick]
            actions.append(dict(inference=tick, time_s=inputs["time_s"][tick],
                 frame_ids=list(map(int,ids_by_tick[tick])), maximum_abs_action_diff=float(np.max(np.abs(delta))),
                 mean_abs_action_diff=float(np.mean(np.abs(delta))), max_delta_axis=int(np.argmax(np.abs(delta))),
                 maximum_abs_embedding_diff=float(np.max(np.abs(code - inputs["embedding"][tick])))))

    with args.output.open("x") as f:
        json.dump(dict(run_id=fld.name, mujoco=mujoco.__version__, legacy_source_sha256=historical_hash,
                       distinct_scalar_frames_verified=len(required), checks=checks, fixed_body_offline=actions), f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
