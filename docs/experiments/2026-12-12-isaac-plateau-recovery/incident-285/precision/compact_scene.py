"""Check the Y/Z grid with sparse GPU G1 slots, RTX rays, and raw load readback."""

import argparse
import json
from pathlib import Path
import traceback
from unittest.mock import patch

import numpy as np


def check(out):
    import torch
    from isaaclab.utils.math import quat_apply
    from pxr import UsdGeom
    from simulation.isaaclab import stair_env
    from simulation.isaaclab.stair_course import Course
    from simulation.isaaclab.stair_lane_layout import lane_center_y, lane_elevation
    from simulation.isaaclab.stair_policy import load_config
    from simulation.isaaclab.stair_safe_step_archive import rotate
    from simulation.isaaclab.stair_safe_step_camera import intersect
    from simulation.isaaclab.stair_smoke import USD
    from simulation.isaaclab.stair_vector_depth import VectorStairDepth
    from simulation.isaaclab.stair_vector_env import StairVectorEnv

    cfg = load_config(Path("/workspace/stair-model"))
    mode = "compact-yz-v1"
    # Try the nominal slot and the two furthest physical Y/Z corners. The
    # second and third views are at a new elevation with a matching Y.
    slots = [0, 58, 74, 15, 28, 44, 30, 13, 14]
    cameras, render_ids = [], []
    kinds = ["up", "continuous", "down"]
    course_sets = [
        [Course(k, 0.1, going_m=0.26, approach_m=edge) for k in kinds] for edge in (0.85, 0.85, 1.10)
    ]
    with (
        patch.object(stair_env, "lane_center_y", side_effect=lambda i, m: lane_center_y(slots[i], m)),
        patch.object(stair_env, "lane_elevation", side_effect=lambda i, m: lane_elevation(slots[i], m)),
    ):
        env = StairVectorEnv(
            course_sets[0],
            cfg,
            USD,
            "cuda:0",
            camera_factory=lambda cfg, n, dev: VectorStairDepth(n, cfg, dev),
        )
        for j, courses in enumerate(course_sets[1:], 1):
            for i, course in enumerate(courses):
                stair_env.spawn_course(3 * j + i, course)
    assert env.view.get_dof_positions().is_cuda and env.sim.get_physics_context().is_gpu_dynamics_enabled()
    assert not [p.GetPath().pathString for p in env.stage.Traverse() if p.GetTypeName() == "Plane"]
    env.reset(reset_deltas=[dict(x_m=-0.08, y_m=0.01, yaw_rad=0.008)] * 3)
    local = env.state["torso_pose"].clone()
    stage = env.robot.data.body_link_pose_w[:, env.torso].clone()
    np.testing.assert_allclose((stage[:, 2] - local[:, 2]).cpu(), env.lane_z, atol=2e-6, rtol=0)
    before = [
        state.clone() for state in (env.state["root"], env.state["q"], env.state["dq"], env.state["torque"])
    ]
    env._write_state(*before)
    np.testing.assert_allclose(env._read_state()["root"].cpu(), before[0].cpu(), atol=2e-6, rtol=0)
    exposures = []
    for j, courses in enumerate(course_sets):
        sample_slots = slots[3 * j : 3 * j + 3]
        ys = [lane_center_y(i, mode) for i in sample_slots]
        zs = [lane_elevation(i, mode) for i in sample_slots]
        pose = local.clone()
        pose[:, 1] += env.lanes_t.new_tensor(ys) - env.lanes_t
        pose[:, 2] += env.lane_z_t.new_tensor(zs) - env.lane_z_t
        raw, meta = env.camera.read(env.sim, pose)
        z = raw.cpu().numpy()
        eye = meta["scene_pose_readback_w"][:, 0].cpu().numpy()
        expected_eye_z = (
            local[:, 2]
            + env.lane_z_t.new_tensor(zs)
            + quat_apply(local[:, 3:], env.camera.offsets[0].expand(3, -1))[:, 2]
        )
        np.testing.assert_allclose(eye[:, 2], expected_eye_z.cpu(), atol=1e-5, rtol=0)
        k = meta["dense_intrinsics"].cpu().numpy()
        row, col = env.camera.row.cpu().numpy(), env.camera.col.cpu().numpy()
        exposures.append(z.copy())
        for i, c in enumerate(courses):
            u = (col + 0.5 - k[i, 0, 2]) / k[i, 0, 0]
            v = (row + 0.5 - k[i, 1, 2]) / k[i, 1, 1]
            rays = rotate(eye[i, 3:], np.stack((np.ones_like(u), -u, -v), axis=-1))
            ranges = []
            for box in c.boxes:
                center = np.array(box["pos"]) + [0, ys[i], zs[i]]
                half = np.array(box["size"])
                ranges.append(intersect(eye[i, :3], rays, center - half, center + half))
            geometric = np.min(ranges, axis=0)
            flight = [b for b, box in enumerate(c.boxes) if box["name"] in (*c.up_treads, *c.down_treads)]
            valid = np.isfinite(z[i]) & np.isfinite(geometric) & np.isin(np.argmin(ranges, axis=0), flight)
            err = np.abs(z[i][valid] - geometric[valid])
            assert len(err) > 0 and np.mean(err < 0.01) >= 0.95
            cameras.append(
                dict(
                    view=j,
                    slot=sample_slots[i],
                    y=ys[i],
                    z=zs[i],
                    expected_pixels=len(err),
                    within_1cm=int(np.count_nonzero(err < 0.01)),
                    physical_eye_z_m=float(eye[i, 2]),
                )
            )
    a, b, c = exposures
    swapped = []
    for i in range(3):
        shared = np.isfinite(b[i]) & np.isfinite(c[i])
        changed = int((np.abs(b[i, shared] - c[i, shared]) > 0.01).sum())
        assert changed > 0
        swapped.append(changed)
    # Free-fall onto each lane's own approach; no world ground, cameras or
    # commands can advance this clock. Feed the original standing joint targets.
    first = [None] * 3
    max_load = np.zeros(3)
    max_err = 0.0
    z0 = env.state["foot_pose"][:, :, 2].min(dim=1).values.cpu().numpy()
    lowest = z0.copy()
    for t in range(1, 131):
        prior = env.state
        tor = (env.joints.kp * (env.joints.q_default - prior["q"]) - env.joints.kd * prior["dq"]).clamp(
            -env.joints.torque, env.joints.torque
        )
        env.view.set_dof_actuation_forces(tor.contiguous(), env.indices)
        env.sim.step(render=False)
        env.robot.update(0.002)
        env.state = env._read_state()
        _, groups = env._substep_data(prior, env.state)
        lowest = np.minimum(lowest, env.state["foot_pose"][:, :, 2].min(dim=1).values.cpu().numpy())
        for names, indices, points, counts, starts in groups:
            for sensor, surface in zip(*np.nonzero(counts)):
                lane_idx, body = divmod(sensor, len(env.terrain_sensor_links))
                lane = indices[lane_idx]
                if body > 1 or names[surface] != course_sets[0][lane].approach_name:
                    continue
                start = starts[sensor, surface]
                rows = points[start : start + counts[sensor, surface]]
                top = rows[(rows[:, 0] > 0) & (rows[:, 6] >= 0.95)]
                if not len(top):
                    continue
                force = float(top[:, 0].sum())
                max_load[lane] = max(force, max_load[lane])
                max_err = max(max_err, float(np.max(abs(top[:, 3] - course_sets[0][lane].spawn_floor_z))))
                if force > 35 and first[lane] is None:
                    first[lane] = t
    assert all(x is not None for x in first) and np.all(z0 - lowest > 0.05) and max_err < 0.004
    result = dict(
        mode=mode,
        cuda_dynamics=True,
        global_plane_prims=0,
        gravity_z=env.sim.cfg.gravity[2],
        robot_slots=slots[:3],
        physical_start_yz=list(zip(env.lanes.tolist(), env.lane_z.tolist())),
        first_filtered_loaded_tick=first,
        max_single_foot_normal_n=max_load.tolist(),
        max_approach_top_z_delta_m=max_err,
        foot_fall_before_settling_m=(z0 - lowest).tolist(),
        cameras=cameras,
        displacement_effect_pixels=swapped,
    )
    out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS compact GPU/RTX integration", flush=True)


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    app = AppLauncher(headless=True, enable_cameras=True, device="cuda:0").app
    try:
        check(args.output)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)
