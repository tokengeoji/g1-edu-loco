# Author: Codex (IIC)
"""Metric MuJoCo terrain shared by the camera bench and policy rollout."""

import math

TERRAINS = ("flat", "stairs", "ramp")
POLICY_TERRAINS = (*TERRAINS, "stairs_down", "stairs_up_down")


def add_terrain_arguments(parser):
    group = parser.add_argument_group("course geometry (scene inputs)")
    group.add_argument("--step-height", type=float, help="rise of each stair in metres (default 0.15)")
    group.add_argument("--step-depth", type=float, help="horizontal run of each stair in metres (default 0.35)")
    group.add_argument("--steps", type=int, help="number of steps (default 4)")
    group.add_argument("--slope-deg", type=float, help="ascending ramp angle in degrees (default 12)")
    group.add_argument("--approach-m", type=float, help="level approach from world x=0 to the stairs or ramp (default 0.85 m)")


def approach_distance(terrain, approach_m):
    if approach_m is None:
        return 0.85
    if terrain not in ("stairs", "stairs_down", "stairs_up_down", "ramp"):
        raise ValueError("--approach-m requires a stair or ramp course")
    if not math.isfinite(approach_m) or approach_m <= 0:
        raise ValueError("--approach-m must be finite and positive")
    return approach_m


def terrain_options(args):
    stair_keys = ("step_height", "step_depth", "steps")
    options = {key: getattr(args, key) for key in (*stair_keys, "slope_deg") if getattr(args, key) is not None}
    for key, value in options.items():
        needed = "stairs" if key in stair_keys else "ramp"
        if args.terrain != needed and not (args.terrain in ("stairs_down", "stairs_up_down") and key in stair_keys):
            raise ValueError(f"--{key.replace('_', '-')} requires --terrain {needed}")
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"--{key.replace('_', '-')} must be finite and positive")
    if options.get("slope_deg", 0) >= 90:
        raise ValueError("--slope-deg must be less than 90")
    if getattr(args, "approach_m", None) is not None:
        options["approach_m"] = approach_distance(args.terrain, args.approach_m)
    return options


def course_boxes(terrain, *, step_height=0.15, step_depth=0.35, steps=4, slope_deg=12.0, approach_m=None):
    """Return named box attributes and metric ground truth for a course along world +X."""
    if terrain == "stairs_up_down":
        return continuous_boxes(step_height, step_depth, steps, approach_distance(terrain, approach_m))
    if terrain == "stairs_down":
        return descent_boxes(step_height, step_depth, steps, approach_distance(terrain, approach_m))
    if terrain not in TERRAINS:
        raise ValueError(f"Unknown terrain: {terrain}")
    start = approach_distance(terrain, approach_m)
    boxes = []
    if terrain == "flat":
        return boxes, {"terrain": terrain, "ground_z_m": 0.0}

    width = 1.30
    length = steps * step_depth if terrain == "stairs" else 1.40
    end = start + length
    truth = {"terrain": terrain, "ground_z_m": 0.0, "start_x_m": start, "end_x_m": end,
             "width_m": width, "finish_x_m": end + 0.10, "landing_end_x_m": end + 1.0}
    if terrain == "stairs":
        for i in range(steps):
            height = (i + 1) * step_height
            color = [0.56 + 0.05 * (i % 2), 0.53, 0.40, 1]
            boxes.append(dict(name=f"iic_tread_{i + 1}", pos=[start + (i + 0.5) * step_depth, 0, height / 2],
                              size=[step_depth / 2, width / 2, height / 2], rgba=color))
        landing_z = steps * step_height
        truth.update(step_count=steps, riser_height_m=step_height, going_m=step_depth)
    else:
        angle = math.radians(slope_deg)
        half_thickness = 0.04
        landing_z = length * math.tan(angle)
        # The center of the top face is (start + length/2, 0, landing_z/2).
        pos = [start + length / 2 + half_thickness * math.sin(angle),
               0, landing_z / 2 - half_thickness * math.cos(angle)]
        boxes.append(dict(name="iic_ramp", pos=pos, quat=[math.cos(angle / 2), 0, -math.sin(angle / 2), 0],
                          size=[length / (2 * math.cos(angle)), width / 2, half_thickness],
                          rgba=[0.54, 0.61, 0.46, 1]))
        truth.update(angle_deg=slope_deg)
    boxes.append(dict(name="iic_landing", pos=[end + 0.5, 0, landing_z / 2],
                      size=[0.50, width / 2, landing_z / 2], rgba=[0.57, 0.56, 0.46, 1]))
    truth.update(landing_z_m=landing_z)
    return boxes, truth


def route_surface(name, lo, hi, z, floor_z, width, tread=None):
    color = [.57, .56, .46, 1] if tread is None else [.56 + .05 * (tread % 2), .53, .40, 1]
    return dict(name=name, pos=[(lo + hi) / 2, 0, (z + floor_z) / 2],
                size=[(hi - lo) / 2, width / 2, (z - floor_z) / 2], rgba=color)


def continuous_boxes(rise, going, steps, start):
    """Level approach, paired flights, one metre of upper platform and bounded lower destination."""
    width, floor_z = 1.30, -.02
    platform_start = start + steps * going
    down_start = platform_start + 1.
    end = down_start + steps * going
    boxes = [route_surface("iic_approach", -1., start, 0., floor_z, width)]
    for k in range(steps):
        boxes.append(route_surface(f"iic_tread_{k + 1}", start + k * going, start + (k + 1) * going,
                                   (k + 1) * rise, floor_z, width, k))
    boxes.append(route_surface("iic_upper_platform", platform_start, down_start, steps * rise, floor_z, width))
    for k in range(steps):
        boxes.append(route_surface(f"iic_down_tread_{k + 1}", down_start + k * going, down_start + (k + 1) * going,
                                   (steps - k - 1) * rise, floor_z, width, k))
    boxes.append(route_surface("iic_landing", end, end + 1., 0., floor_z, width))
    truth = dict(terrain="stairs_up_down", ground_z_m=floor_z, approach_start_x_m=-1., start_x_m=start,
                 upper_start_x_m=platform_start, upper_z_m=steps * rise, upper_platform_m=1.,
                 descent_start_x_m=down_start, end_x_m=end, finish_x_m=end + .10,
                 landing_end_x_m=end + 1., landing_z_m=0., width_m=width, step_count=steps,
                 riser_height_m=rise, going_m=going)
    return boxes, truth


def continuous_height_at(course, x, y):
    import numpy as np

    edges = np.arange(course["step_count"]) * course["going_m"]
    up = np.searchsorted(course["start_x_m"] + edges, x, side="right")
    down = np.searchsorted(course["descent_start_x_m"] + edges, x, side="right")
    inside = ((np.abs(y) <= course["width_m"] / 2) & (x >= course["approach_start_x_m"])
              & (x <= course["landing_end_x_m"]))
    return np.where(inside, (up - down) * course["riser_height_m"], course["ground_z_m"])


def descent_boxes(rise, going, steps, start):
    """The last lower tread and bounded landing are flush. The surrounding floor is separate."""
    floor_z, upper_start, width = -.02, -1., 1.30
    end = start + steps * going
    upper_z = steps * rise
    boxes = [route_surface("iic_upper_approach", upper_start, start, upper_z, floor_z, width)]
    for k in range(steps):
        boxes.append(route_surface(f"iic_tread_{k + 1}", start + k * going, start + (k + 1) * going,
                                   (steps - k - 1) * rise, floor_z, width, k))
    boxes.append(route_surface("iic_landing", end, end + 1., 0., floor_z, width))
    truth = dict(terrain="stairs_down", ground_z_m=floor_z, upper_start_x_m=upper_start,
                 upper_z_m=upper_z, start_x_m=start, end_x_m=end, width_m=width,
                 finish_x_m=end + .10, landing_end_x_m=end + 1., landing_z_m=0.,
                 step_count=steps, riser_height_m=rise, going_m=going)
    return boxes, truth


def descent_height_at(course, x, y):
    """Surface under a point in the descent scene, for torso and sole diagnostics."""
    import numpy as np

    start, n = course["start_x_m"], course["step_count"]
    route = ((np.abs(y) <= course["width_m"] / 2) &
             (x >= course["upper_start_x_m"]) & (x <= course["landing_end_x_m"]))
    # searchsorted matches the actual box edges even when going is not exactly representable.
    edges = start + np.arange(n) * course["going_m"]
    level = np.searchsorted(edges, x, side="right")
    return np.where(route, (n - level) * course["riser_height_m"], course["ground_z_m"])


def add_terrain(spec, terrain, **options):
    """Add a floor and course to a camera bench or policy model that has no floor."""
    import mujoco

    boxes, truth = course_boxes(terrain, **options)
    world = spec.worldbody
    world.add_geom(name="iic_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                   pos=[0, 0, truth["ground_z_m"]], size=[0, 0, 0.05], rgba=[0.36, 0.39, 0.42, 1])
    for box in boxes:
        world.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, **box)
    return truth
