# Author: Codex (IIC)
"""Reconstruct course milestones independently from the archived pre-step contact forces."""
import numpy as np


def first_streak(mask, count):
    if len(mask) < count:
        return None
    ends = np.flatnonzero(np.convolve(mask, np.ones(count, dtype=int), mode="valid") == count)
    return None if not len(ends) else int(ends[0]) + count - 1


def level_times(loads, eligible, duration, threshold, times):
    # The earliest completed support of the opposite foot admits the next level.
    previous = [-1, -1]
    rows = []
    for level in loads:
        ends = []
        for side in range(2):
            predecessor = previous[1 - side]
            mask = (level[:, side] >= threshold) & eligible
            if predecessor is not None:
                mask[:predecessor + 1] = False
                ends.append(first_streak(mask, duration))
            else:
                ends.append(None)
        rows.append([None if end is None else float(times[end]) for end in ends])
        previous = ends
    return rows


def check_continuous(result, physics, command):
    course, report = result["course"], result["continuous_course"]
    accepted = physics["accepted"]
    steps = int(accepted.sum())
    n = course["step_count"]
    names = physics["geom_names"].tolist()
    contacted = physics["contact_terrain_geom"]
    contact_step = physics["contact_step"]
    force = physics["contact_wrench_local"][:, 0]
    foot = physics["contact_foot"]
    valid = ((contact_step < steps) & (contacted >= 0) & (foot >= 0) & physics["contact_top"]
             & (physics["contact_dist_m"] <= 0.) & (force > 0.))
    def forces(name):
        loads = np.zeros((steps, 2))
        use = valid & (contacted == names.index(name))
        np.add.at(loads, (contact_step[use], foot[use]), force[use])
        return loads

    # Live monitors emit qualification at interval end, and floor/crossing at interval start.
    t0 = physics["time_pre_s"][:steps]
    t1 = physics["time_post_s"][:steps]
    threshold, count = report["support_threshold_n"], report["support_min_steps"]
    floor = np.flatnonzero(forces("iic_floor").any(axis=1))
    eligible = np.ones(steps, dtype=bool)
    if len(floor):
        assert floor[0] == steps - 1
        eligible[floor[0]:] = False
    def match_time(value, expected):
        if expected is None:
            assert value is None, (value, expected)
        else:
            np.testing.assert_allclose(value, expected, rtol=0., atol=1e-9)

    match_time(report["floor_contact_pre_s"], t0[floor[0]] if len(floor) else None)
    upper = forces("iic_upper_platform")
    lower = forces("iic_landing")
    ends = [first_streak((side >= threshold) & eligible, count) for side in upper.T]
    upper_completed = min((i for i in ends if i is not None), default=None)
    match_time(report["upper_support_s"], t1[upper_completed] if upper_completed is not None else None)
    descending = eligible & (np.arange(steps) > (steps if upper_completed is None else upper_completed))

    # Post-integration kinematics in row i-1 are the pre-state of row i.
    xyz = np.roll(physics["body_xyz_m"][:steps, 0], 1, axis=0)
    within_width = np.abs(xyz[:, 1]) <= course["width_m"] / 2
    crossed = np.flatnonzero(descending & within_width & (xyz[:, 0] >= course["descent_start_x_m"]))
    match_time(report["upper_crossed_s"], t0[crossed[0]] if len(crossed) else None)
    ascending = eligible.copy()
    if len(crossed):
        ascending[crossed[0] + 1:] = False
    for prefix, name, flat, allowed in (("ascent", "iic_tread_", upper, ascending),
                                        ("descent", "iic_down_tread_", lower, descending)):
        levels = [forces(f"{name}{k+1}") for k in range(n)]
        levels[-1] += flat
        estimates = level_times(levels, allowed, count, threshold, t1)
        actual = report[prefix + "_support_s_by_level_side"]
        np.testing.assert_allclose(np.asarray(actual, float), np.asarray(estimates, float),
                                   rtol=0., atol=1e-9, equal_nan=True)
        assert report[prefix + "_ordered_levels"] == sum(any(t is not None for t in row) for row in estimates)

    ids = physics["inference_id"][:steps]
    cmd = command["velocity_command"][:, 0]
    moving = np.flatnonzero(cmd > 0.)
    stop_command = (cmd[ids] == 0.) & (ids > (moving[-1] if len(moving) else len(cmd)))
    if len(moving):
        np.testing.assert_array_equal(cmd[moving[0]:moving[-1] + 1], result["speed_m_s"])
    reached = result["landing_first_reached_s"]
    if reached is not None:
        # No intermediate command switch, including while traversing the upper platform.
        np.testing.assert_array_equal(cmd[command["time_s"] >= reached], 0.)
    twist = np.roll(physics["body_twist_world"][:steps, 0], 1, axis=0)
    quat = np.roll(physics["body_quat_wxyz"][:steps, 0], 1, axis=0)
    upright = 1. - 2. * (quat[:, 1]**2 + quat[:, 2]**2)
    stopped = (eligible & stop_command & (lower > 0.).all(axis=1) & (np.linalg.norm(twist[:, 3:5], axis=1) <= .10)
               & (xyz[:, 0] >= course["finish_x_m"]) & (xyz[:, 0] <= course["landing_end_x_m"])
               & (np.abs(xyz[:, 1]) < course["width_m"] / 2) & (xyz[:, 2] > course["landing_z_m"] + .5)
               & (upright > .8))
    starts = np.flatnonzero(stopped & ~np.r_[False, stopped][:-1])
    match_time(report["lower_hold_started_s"], t0[starts[-1]] if len(starts) else None)
    # An outside-floor terminal interval receives no stationarity credit.
    last = steps - int(bool(len(floor)))
    held = float(t1[last - 1] - t0[starts[-1]]) if last and stopped[last - 1] else 0.
    match_time(result["continuous_stopped_s"], held)
    if result["outcome"] == "landing_stabilized":
        assert held + 1e-9 >= result["landing_hold_required_s"] >= 1.
        assert len(crossed) and report["ascent_ordered_levels"] == report["descent_ordered_levels"] == n
