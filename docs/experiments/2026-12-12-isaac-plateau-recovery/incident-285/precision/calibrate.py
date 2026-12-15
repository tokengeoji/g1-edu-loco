"""500 Hz PhysX loaded lateral translation references at different world coordinates."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from simulation.isaaclab.stair_contact_motion import MATERIAL
from simulation.isaaclab.stair_slip import DT, LoadedFootSlip

ORIGINS = (0.0, -256.0, 256.0, 512.0)
PROGRAMS = (
    ("rest", 0.0),
    ("drop_settle", 0.0),
    ("slide_45", 0.045),
    ("slide_55", 0.055),
    ("slide_65", 0.065),
    ("slide_90", 0.09),
    ("alternating_55", 0.055),
    ("alternating_65", 0.065),
)
FIRST = 151
LAST = 166


def capture(out, device, compact):
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
    from isaacsim.core.api.materials import PhysicsMaterial
    from isaacsim.core.prims import RigidPrim
    from pxr import PhysxSchema
    from isaacsim.core.simulation_manager import SimulationManager

    use_cuda = device.startswith("cuda")
    origins = (0.0, -64.0, 64.0, -256.0, 256.0, 512.0) if use_cuda else ORIGINS
    placements = [(y, 0.0) for y in origins]
    if compact:
        placements = [(0.0, 0.0), (-56.0, -16.0), (56.0, -16.0), (-56.0, 16.0), (56.0, 16.0)]

    def array(x):
        return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)

    world = World(
        stage_units_in_meters=1.0,
        physics_dt=DT,
        rendering_dt=0.02,
        backend="torch" if use_cuda else "numpy",
        device=device,
    )
    mat = PhysicsMaterial("/World/FlatMaterial", static_friction=0.0, dynamic_friction=0.0, restitution=0.0)
    paths = []
    cfg = []
    for name, speed in PROGRAMS:
        for y, z in placements:
            i = len(paths)
            x = 2.0 * (i // len(placements))
            body = f"/World/Body_{i:02d}"
            pad = f"/World/Pad_{i:02d}"
            FixedCuboid(
                pad,
                name=pad.split("/")[-1],
                size=1.0,
                scale=np.array([0.6, 0.6, 0.12]),
                position=np.array([x, y, z - 0.06]),
                physics_material=mat,
            )
            DynamicCuboid(
                body,
                name=body.split("/")[-1],
                size=1.0,
                scale=np.array([0.176, 0.09, 0.03]),
                mass=20.0,
                position=np.array(
                    [x, y + 0.07434, z + 0.015 + (0.098 if name == "drop_settle" else 0.0002)]
                ),
                physics_material=mat,
            )
            rb = PhysxSchema.PhysxRigidBodyAPI.Apply(world.stage.GetPrimAtPath(body))
            rb.CreateLockedRotAxisAttr(7)
            rb.CreateLinearDampingAttr(0.0)
            rb.CreateAngularDampingAttr(0.0)
            rb.CreateSleepThresholdAttr(0.0)
            paths.append(body)
            cfg.append((name, speed, y))
    bodies = RigidPrim(
        "/World/Body_.*",
        name="weighed_specimens",
        track_contact_forces=True,
        contact_filter_prim_paths_expr=["/World/Pad_.*"],
        max_contact_count=4096,
    )
    world.scene.add(bodies)
    world.reset()
    assert bodies.prim_paths == paths

    def pose():
        p, q = bodies.get_world_poses()
        return np.c_[array(p), array(q)].copy()

    poses = [pose()]
    twists = []
    force = []
    commands = []
    horiz = []
    for t in range(1, 211):
        v = bodies.get_velocities()
        v[:, 1] = 0.0
        for i, (name, speed, y) in enumerate(cfg):
            if FIRST <= t <= LAST:
                v[i, 1] = speed * ((-1) ** (t - FIRST) if name.startswith("alternating") else 1)
        commands.append(array(v[:, 1]).copy())
        bodies.set_velocities(v)
        world.step(render=False)
        poses.append(pose())
        twists.append(array(bodies.get_velocities()).copy())
        f, c, n, _, count, offset = bodies.get_contact_force_data(dt=DT)
        f, n, count, offset = map(array, (f, n, count, offset))
        f = f.reshape(-1)
        fz = []
        fh = []
        for i in range(len(cfg)):
            j = int(offset[i, 0])
            end = j + int(count[i, 0])
            nr = n[j:end]
            fn = f[j:end]
            top = (nr[:, 2] >= 0.95) & (fn > 0)
            fz.append(float(fn[top].sum()))
            fh.append(float((np.linalg.norm(nr[top, :2], axis=1) * fn[top]).sum()))
        force.append(fz)
        horiz.append(fh)
    context = world.get_physics_context()
    engine = dict(
        device=str(SimulationManager.get_physics_sim_device()),
        dynamics_gpu=bool(context.is_gpu_dynamics_enabled()),
        solver=context.get_solver_type(),
        broadphase=context.get_broadphase_type(),
        tensor_device=str(bodies.get_velocities().device) if use_cuda else "numpy",
    )
    assert engine["dynamics_gpu"] == use_cuda and engine["device"].startswith("cuda" if use_cuda else "cpu")
    path = out / "lateral-raw.npz"
    with path.open("xb") as stream:
        np.savez_compressed(
            stream,
            poses=poses,
            twists=twists,
            forces=force,
            horizontal_normal_n=horiz,
            command=commands,
            engine=json.dumps(engine),
            programs=np.array([n for n, s, y in cfg]),
            origins=[y for n, s, y in cfg],
            elevations=[z for name, speed in PROGRAMS for y, z in placements],
        )
    return path


def score(path):
    with np.load(path, allow_pickle=False) as z:
        engine = (
            json.loads(str(z["engine"]))
            if "engine" in z
            else dict(device="cpu", backend="numpy", note="device requested by first CPU launcher")
        )
        poses = z["poses"]
        vel = z["twists"]
        forces = z["forces"]
        cmds = z["command"].astype(float)
        origins = z["origins"]
        names = z["programs"]
        hor = z["horizontal_normal_n"]
    with np.load(path, allow_pickle=False) as z:
        heights = z["elevations"] if "elevations" in z else np.zeros_like(origins)
    records = []
    for i, (name, y) in enumerate(zip(names, origins)):
        p = poses[:, i, :3].astype(float)
        delta = np.diff(p, axis=0)
        v = np.linalg.norm(delta[:, :2] / DT, axis=1)
        # Rotation is disabled; the center and any permanent bottom point have identical lateral motion.
        assert np.array_equal(poses[:, i, 3:], np.broadcast_to(poses[0, i, 3:], poses[:, i, 3:].shape))
        measured_v = np.linalg.norm(vel[:, i, :2], axis=1)
        take = slice(FIRST - 1, LAST)
        track = {}
        for label, speed in [
            ("known_frictionless_command", abs(cmds[:, i])),
            ("pose_displacement", v),
            ("post_twist", measured_v),
        ]:
            tr = LoadedFootSlip(MATERIAL)
            for j, (s, f) in enumerate(zip(speed, forces[:, i]), 1):
                tr.observe(j, (f, 0), (f * float(s), 0), 35.0)
            track[label] = {
                "violated": tr.witness is not None,
                "witness": tr.witness,
                "max_burst_ms": tr.max_burst_ticks[0] * 2,
                "max_burst_mm": tr.max_burst_m[0] * 1000,
            }
        pose_local = p[:, 1] - p[0, 1]
        # A single far-world pose subtraction cannot reconstruct the sub-ULP data lost at storage.
        ideal = np.r_[0.0, np.cumsum(cmds[:, i] * DT)]
        archived_local_diff = np.diff(pose_local)
        quantized_ideal = np.diff((p[0, 1] + ideal).astype("f4").astype(float)) / DT
        records.append(
            dict(
                program=str(name),
                y=float(y),
                z=float(heights[i]),
                ulp_y_mm=float(np.spacing(abs(poses[0, i, 1])) * 1000),
                full_min_load_in_window_n=float(forces[take, i].min()),
                max_horizontal_normal_n=float(hor[:, i].max()),
                post_twist_max_mismatch_m_s=float(np.max(abs(vel[:, i, 1] - cmds[:, i]))),
                dy_mm_in_window=(1000 * delta[take, 1]).tolist(),
                known_pulse_signed_mm=float(1000 * ideal[LAST]),
                known_pulse_path_mm=float(np.sum(abs(cmds[take, i])) * DT * 1000),
                readback_pulse_path_mm=float(np.sum(abs(delta[take, 1])) * 1000),
                ideal_late_quantization_speed_range_m_s=[
                    float(np.min(abs(quantized_ideal[take]))),
                    float(np.max(abs(quantized_ideal[take]))),
                ],
                total_loaded_ticks=int((forces[:, i] >= 35).sum()),
                first_loaded_tick=int(np.flatnonzero(forces[:, i] >= 35)[0]) + 1,
                max_diff_subtract_origin_after_read_m=float(abs(archived_local_diff - delta[:, 1]).max()),
                rules=track,
            )
        )
    with path.open("rb") as fp:
        sha = file_digest(fp, "sha256").hexdigest()
    return dict(
        engine=engine,
        setup="Isaac Sim / camera-free PhysX, gravity, flat frictionless tread and 20kg foot, rotation locked, zero damping",
        pulse_ticks=[FIRST, LAST],
        dt_s=DT,
        threshold_n=35.0,
        raw=str(path),
        raw_sha256=sha,
        rows=records,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    cli.add_argument("--compact-grid", action="store_true")
    args = cli.parse_args()
    from isaacsim import SimulationApp

    app = SimulationApp(
        {"headless": True, "disable_viewport_updates": True, "max_gpu_count": 1, "multi_gpu": False}
    )
    try:
        result = score(capture(args.out, args.device, args.compact_grid))
        (args.out / "lateral.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("SCORED", len(result["rows"]), flush=True)
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)
