# Author: Codex (IIC)
"""Metric MuJoCo terrain shared by the camera bench and policy rollout."""

import math

import mujoco


def add_terrain(spec, terrain):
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
    length = 1.40
    end = start + length
    truth = {"terrain": terrain, "ground_z_m": 0.0, "start_x_m": start, "end_x_m": end,
             "width_m": width, "finish_x_m": end + 0.10, "landing_end_x_m": end + 1.0}
    if terrain == "stairs":
        steps, rise = 4, 0.15
        going = length / steps
        for i in range(steps):
            height = (i + 1) * rise
            color = [0.56 + 0.05 * (i % 2), 0.53, 0.40, 1]
            world.add_geom(name=f"iic_tread_{i + 1}", type=mujoco.mjtGeom.mjGEOM_BOX,
                           pos=[start + (i + 0.5) * going, 0, height / 2],
                           size=[going / 2, width / 2, height / 2], rgba=color)
        landing_z = steps * rise
        truth.update(step_count=steps, riser_height_m=rise, going_m=going)
    else:
        angle_deg = 12.0
        angle = math.radians(angle_deg)
        half_thickness = 0.04
        landing_z = length * math.tan(angle)
        # The center of the top face is (start + length/2, 0, landing_z/2).
        pos = [start + length / 2 + half_thickness * math.sin(angle),
               0, landing_z / 2 - half_thickness * math.cos(angle)]
        world.add_geom(name="iic_ramp", type=mujoco.mjtGeom.mjGEOM_BOX,
                       pos=pos, quat=[math.cos(angle / 2), 0, -math.sin(angle / 2), 0],
                       size=[length / (2 * math.cos(angle)), width / 2, half_thickness],
                       rgba=[0.54, 0.61, 0.46, 1])
        truth.update(angle_deg=angle_deg)
    world.add_geom(name="iic_landing", type=mujoco.mjtGeom.mjGEOM_BOX,
                   pos=[end + 0.5, 0, landing_z / 2], size=[0.50, width / 2, landing_z / 2],
                   rgba=[0.57, 0.56, 0.46, 1])
    truth.update(landing_z_m=landing_z)
    return truth
