"""Small camera-free PhysX replay of the actual issued PPO 285 slot-64 targets through 0.34 s."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import traceback


def sha(p):
    with p.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def run(receipt_path, out, device):
    import numpy as np
    import torch
    from simulation.isaaclab.stair_course import Course
    from simulation.isaaclab.stair_contact_motion import ContactMotion, LEGACY, MATERIAL, POST
    from simulation.isaaclab.stair_contacts import MIN_TOP_NORMAL_Z
    from simulation.isaaclab.stair_policy import load_config
    from simulation.isaaclab.stair_smoke import USD
    from simulation.isaaclab.stair_slip import DT, LoadedFootSlip
    from simulation.isaaclab import stair_env
    from simulation.isaaclab.stair_vector_env import StairVectorEnv

    origins = [0.0, -256.0, 256.0, 512.0]
    count = len(origins)
    stop = 170
    slot = 64
    receipt = json.loads(receipt_path.read_bytes())
    npz = receipt_path.parent / receipt["dataset"]["path"]
    lane = receipt["lanes"][slot]
    assert sha(receipt_path) == receipt_path.parent.name and sha(npz) == receipt["dataset"]["sha256"]
    assert (lane["course"], lane["rise_m"], lane["going_m"]) == ("down", 0.065, 0.3)
    initial = lane["initial_state"]
    g = lane["lane_world_y_m"]
    assert g == 512
    with np.load(npz, allow_pickle=False) as z:
        p = z["physics_slot"] == slot
        a = z["action_slot"] == slot
        ticks = z["physics_accepted_tick"][p][:stop]
        np.testing.assert_array_equal(ticks, np.arange(1, stop + 1))
        at = z["action_episode_tick"][a]
        target = z["action_applied_target"][a]
        original_q = z["physics_q"][p][:stop]
        original_p = z["physics_foot_pose"][p][:stop].astype(float)
        original_p[:, :, 1] -= g
        native_force = z["physics_foot_surface_load"][p][:stop, :, :, 1].sum(axis=2)
    # Only the four verified Xform Y translations differ between the replay lanes.
    stair_env.lane_center_y = lambda index, layout: origins[index]
    courses = [Course("down", 0.065, going_m=0.30) for y in origins]
    env = StairVectorEnv(courses, load_config(Path("/workspace/stair-model")), USD, device)
    assert (
        tuple(env.lanes) == tuple(origins) and list(env.robot.joint_names) == receipt["physics_joint_order"]
    )
    env.reset(reset_profile="release")
    state = {k: torch.tensor([v] * count, dtype=torch.float32, device=device) for k, v in initial.items()}
    state["root"][:, 1] += torch.tensor(origins, device=device) - g
    env._write_state(state["root"], state["q"], state["dq"], state["torque"])
    before = env._read_state()
    init_errors = {k: float((state[k] - before[k]).abs().max()) for k in ("q", "dq", "root", "torque")}
    foot0 = np.array(initial["foot_pose"])
    foot0[:, 1] -= g
    foot = before["foot_pose"].detach().cpu().numpy().copy().astype(float)
    foot[:, :, 1] -= np.asarray(origins)[:, None]
    init_errors["foot_pose_max_abs"] = float(np.max(abs(foot - foot0)))
    raw_counts = dict(reported=0, positive=0, negative_normal=0, positive_normal=0)
    arr_q = []
    arr_pose = []
    arr_tau = []
    arr_force = []
    arr_speed = []
    track = {name: [LoadedFootSlip(name) for y in origins] for name in (LEGACY, POST, MATERIAL)}
    for t in range(1, stop + 1):
        j = np.searchsorted(at, t - 1, side="right") - 1
        assert j >= 0 and 0 <= t - 1 - at[j] < 10
        desired = torch.tensor(target[j], device=device)
        joint = env.joints
        act = (joint.kp * (desired - before["q"]) - joint.kd * before["dq"]).clamp(
            -joint.torque, joint.torque
        )
        driven = ((before["dq"] >= joint.speed) & (act > 0)) | ((before["dq"] <= -joint.speed) & (act < 0))
        tor = torch.where(driven, 0.0, act)
        env.view.set_dof_actuation_forces(tor.contiguous(), env.indices)
        env.sim.step(render=False)
        env.robot.update(DT)
        curr = env._read_state()
        env.tick += 1
        _, groups = env._substep_data(before, curr)
        current = curr["foot_pose"].detach().cpu().numpy()
        load = np.zeros((count, 2))
        weighted = np.zeros((count, 2, 3))
        methods = [
            ContactMotion(
                name,
                before["foot_pose"].detach().cpu().numpy(),
                current,
                before["foot_vel"].detach().cpu().numpy(),
                curr["foot_vel"].detach().cpu().numpy(),
                DT,
            )
            for name in track
        ]
        for names, ids, points, counts, starts in groups:
            for sensor, surface in zip(*np.nonzero(counts)):
                idx, b = divmod(sensor, len(env.terrain_sensor_links))
                i = ids[idx]
                if b > 1:
                    continue
                start = starts[sensor, surface]
                rows = points[start : start + counts[sensor, surface]]
                raw_counts["reported"] += len(rows)
                raw_counts["positive"] += int((rows[:, 0] > 0).sum())
                raw_counts["negative_normal"] += int((rows[:, 6] < -0.95).sum())
                raw_counts["positive_normal"] += int((rows[:, 6] > 0.95).sum())
                top = rows[(rows[:, 0] > 0) & (rows[:, 6] >= MIN_TOP_NORMAL_Z)]
                if not len(top):
                    continue
                force = top[:, 0]
                load[i, b] += float(force.sum())
                for k, method in enumerate(methods):
                    weighted[i, b, k] += (
                        force * method.tangent_speeds((i, b), top[:, 1:4], top[:, 4:7])
                    ).sum()
        for k, name in enumerate(track):
            for i, det in enumerate(track[name]):
                det.observe(t, load[i], weighted[i, :, k], lane["support"]["support_threshold_n"])
        arr_q.append(curr["q"].detach().cpu().numpy().copy())
        arr_tau.append(tor.detach().cpu().numpy().copy())
        arr_pose.append(current.copy())
        arr_force.append(load)
        arr_speed.append(
            np.divide(weighted, load[:, :, None], out=np.zeros_like(weighted), where=load[:, :, None] > 0)
        )
        before = curr
    raw = out / "g1-state-control.npz"
    with raw.open("xb") as f:
        np.savez_compressed(
            f,
            q=arr_q,
            pose=arr_pose,
            forces=arr_force,
            torque=arr_tau,
            speed=arr_speed,
            origins=origins,
            methods=list(track),
            original_q=original_q,
            original_feet_local=original_p,
            original_load_n=native_force,
            initial_errors=json.dumps(init_errors),
        )
    reports = []
    pose = np.array(arr_pose).astype(float)
    pose[:, :, :, 1] -= np.asarray(origins)[None, :, None]
    for i, y in enumerate(origins):
        position_error = np.max(np.linalg.norm(pose[:, i, :, :3] - original_p[:, :, :3], axis=2), axis=1)
        joint_error = np.max(abs(np.array(arr_q)[:, i] - original_q), axis=1)
        error_index = np.flatnonzero((position_error > 1e-4) | (joint_error > 1e-4))
        loaded = np.flatnonzero(
            (np.array(arr_force)[:, i] >= lane["support"]["support_threshold_n"]).any(axis=1)
        )
        reports.append(
            dict(
                y=y,
                material_witness=track[MATERIAL][i].witness,
                legacy_witness=track[LEGACY][i].witness,
                post_witness=track[POST][i].witness,
                first_ge_10pctBW_tick=int(loaded[0]) + 1 if len(loaded) else None,
                first_q_or_foot_diverged_above_0p0001=int(error_index[0] + 1) if len(error_index) else None,
                max_joint_error_rad=float(joint_error.max()),
                max_foot_center_error_m=float(position_error.max()),
                left_speed_material_ticks_151_161=np.array(arr_speed)[150:161, i, 0, 2].tolist(),
                left_load_n_ticks_151_161=np.array(arr_force)[150:161, i, 0].tolist(),
                max_contiguous_material_ms=[x * 2 for x in track[MATERIAL][i].max_burst_ticks],
                max_contiguous_material_mm=[x * 1000 for x in track[MATERIAL][i].max_burst_m],
            )
        )
    result = dict(
        engine="Camera-free 4-lane Isaac Lab PhysX, same supplied local root, q, dq, torques and 29 installed targets, closed-loop PD recomputed at 500 Hz.",
        device=str(env.view.get_dof_positions().device),
        raw_counts=raw_counts,
        stop_s=stop * DT,
        slot=slot,
        source_receipt=str(receipt_path),
        receipt_sha256=sha(receipt_path),
        dataset_sha256=sha(npz),
        initial_errors=init_errors,
        raw=str(raw),
        raw_sha256=sha(raw),
        rows=reports,
    )
    (out / "g1-raw-control.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("COMPLETED", init_errors, reports, flush=True)


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    args = cli.parse_args()
    app = AppLauncher(headless=True, enable_cameras=False, device=args.device).app
    try:
        run(args.receipt, args.out, args.device)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)
