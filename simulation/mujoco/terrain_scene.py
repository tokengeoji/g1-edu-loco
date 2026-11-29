# Author: Codex (IIC)
"""Metric MuJoCo terrain shared by the camera bench and policy rollout."""

import math

import mujoco


def add_terrain_arguments(parser):
    group = parser.add_argument_group("course geometry (scene inputs)")
    group.add_argument("--step-height", type=float, help="rise of each stair in metres (default 0.15)")
    group.add_argument("--step-depth", type=float, help="horizontal run of each stair in metres (default 0.35)")
    group.add_argument("--steps", type=int, help="number of steps (default 4)")
    group.add_argument("--slope-deg", type=float, help="ascending ramp angle in degrees (default 12)")


def terrain_options(args):
    stair_keys = ("step_height", "step_depth", "steps")
    options = {key: getattr(args, key) for key in (*stair_keys, "slope_deg") if getattr(args, key) is not None}
    for key, value in options.items():
        needed = "stairs" if key in stair_keys else "ramp"
        if args.terrain != needed:
            raise ValueError(f"--{key.replace('_', '-')} requires --terrain {needed}")
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"--{key.replace('_', '-')} must be finite and positive")
    if options.get("slope_deg", 0) >= 90:
        raise ValueError("--slope-deg must be less than 90")
    return options


def add_terrain(spec, terrain, *, step_height=0.15, step_depth=0.35, steps=4, slope_deg=12.0):
    """Add a floor and one course along world +X. The incoming spec has no floor."""
    if terrain not in ("stairs", "ramp", "flat"):
        raise ValueError(f"Unknown terrain: {terrain}")
    world = spec.worldbody
    world.add_geom(name="iic_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                   size=[0, 0, 0.05], rgba=[0.36, 0.39, 0.42, 1])
    if terrain == "flat":
        return {"terrain": terrain, "ground_z_m": 0.0}

    start = 0.85
    width = 1.30
    length = steps * step_depth if terrain == "stairs" else 1.40
    end = start + length
    truth = {"terrain": terrain, "ground_z_m": 0.0, "start_x_m": start, "end_x_m": end,
             "width_m": width, "finish_x_m": end + 0.10, "landing_end_x_m": end + 1.0}
    if terrain == "stairs":
        for i in range(steps):
            height = (i + 1) * step_height
            color = [0.56 + 0.05 * (i % 2), 0.53, 0.40, 1]
            world.add_geom(name=f"iic_tread_{i + 1}", type=mujoco.mjtGeom.mjGEOM_BOX,
                           pos=[start + (i + 0.5) * step_depth, 0, height / 2],
                           size=[step_depth / 2, width / 2, height / 2], rgba=color)
        landing_z = steps * step_height
        truth.update(step_count=steps, riser_height_m=step_height, going_m=step_depth)
    else:
        angle = math.radians(slope_deg)
        half_thickness = 0.04
        landing_z = length * math.tan(angle)
        # The center of the top face is (start + length/2, 0, landing_z/2).
        pos = [start + length / 2 + half_thickness * math.sin(angle),
               0, landing_z / 2 - half_thickness * math.cos(angle)]
        world.add_geom(name="iic_ramp", type=mujoco.mjtGeom.mjGEOM_BOX,
                       pos=pos, quat=[math.cos(angle / 2), 0, -math.sin(angle / 2), 0],
                       size=[length / (2 * math.cos(angle)), width / 2, half_thickness],
                       rgba=[0.54, 0.61, 0.46, 1])
        truth.update(angle_deg=slope_deg)
    world.add_geom(name="iic_landing", type=mujoco.mjtGeom.mjGEOM_BOX,
                   pos=[end + 0.5, 0, landing_z / 2], size=[0.50, width / 2, landing_z / 2],
                   rgba=[0.57, 0.56, 0.46, 1])
    truth.update(landing_z_m=landing_z)
    return truth
