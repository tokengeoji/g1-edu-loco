# Author: Codex (IIC)
"""One bounded training reward for clearing the first edge and loading the correct first tread."""
import numpy as np

from simulation.isaaclab.stair_course import MAX_SUPPORT_SLIP, SUPPORT_STEPS

CLEARANCE_SATURATION_M = .030


def toe_positions(foot_pose, toe_local_m):
    """Transform measured sole landmarks by the accepted PhysX foot poses (w,x,y,z)."""
    q = foot_pose[..., 3:]
    local = np.broadcast_to(toe_local_m, foot_pose[..., :3].shape)
    v = 2 * np.cross(q[..., 1:], local)
    return foot_pose[..., :3] + local + q[..., :1] * v + np.cross(q[..., 1:], v)


def first_step_credit(course, ticks, foot_pose, loads, surfaces, threshold_n, toe_local_m, *, forbidden=None):
    """Calculate a single earned event from physical ticks; also accepts archived course metadata."""
    cfg = course.metadata() if hasattr(course, "metadata") else course
    geometry = cfg["geometry"]
    descending = cfg["kind"] == "down"
    edge = geometry["start_x_m"]
    top = cfg["spawn_floor_z_m"] if descending else geometry["riser_height_m"]
    ticks, foot_pose, loads = map(np.asarray, (ticks, foot_pose, loads))
    n = len(ticks)
    zero = dict(bonus=0., credit_tick=None, foot=None, crossing_tick=None, clearance_m=None)
    if (foot_pose.shape != (n,2,7) or loads.shape != (n,2,len(surfaces),3)
            or np.asarray(toe_local_m).shape != (2,3) or threshold_n <= 0
            or (n and (ticks[0] != 1 or np.any(np.diff(ticks) != 1)))):
        raise ValueError("First-step reward requires continuous accepted physical ticks and two calibrated soles")
    if not (np.isfinite(foot_pose).all() and np.isfinite(loads).all()):
        raise ValueError("Nonfinite accepted first-step trace")
    if not n:
        return dict(**zero, reason="no_accepted_physics")
    first = surfaces.index("iic_tread_1")
    flight = [i for i,name in enumerate(surfaces) if "tread_" in name]
    others = [i for i in flight if i != first]
    contact = loads[:,:,first,0] > 0
    touches = np.flatnonzero(contact.any(axis=1))
    if not len(touches):
        return dict(**zero, reason="no_first_tread_contact")
    first_contact = int(touches[0])
    candidates = np.flatnonzero(contact[first_contact])
    forbids = np.zeros(n, dtype=bool) if forbidden is None else np.asarray(forbidden,dtype=bool).copy()
    if forbids.shape != (n,):
        raise ValueError("Expected one contact/terminal guard flag per accepted physical tick")
    # Block skipping the first upper/lower tread and side-loading any flight surface.
    forbids |= (loads[:,:,others,0] > 0.).any(axis=(1,2))
    forbids |= (loads[:,:,flight,0] - loads[:,:,flight,1] > 1e-6).any(axis=(1,2))
    if descending and "iic_upper_approach" in surfaces:
        platform = loads[:,:,surfaces.index("iic_upper_approach")]
        forbids |= (platform[:,:,0] - platform[:,:,1] > 1e-6).any(axis=1)
    guard = np.flatnonzero(forbids)
    end = int(guard[0]) if len(guard) else n
    toes = toe_positions(foot_pose, toe_local_m)
    outcomes = []
    for foot in candidates:
        # Both samples bracketing the edge must precede the first stair contact.
        x = toes[:first_contact,foot,0]
        crossing = np.flatnonzero((x[:-1] < edge) & (x[1:] >= edge))
        if not len(crossing):
            continue
        i = int(crossing[0])
        alpha = (edge - x[i]) / (x[i+1] - x[i])
        z = toes[i,foot,2] + alpha * (toes[i+1,foot,2] - toes[i,foot,2])
        clearance = float(z - top)
        if clearance <= 0:
            continue
        support = loads[:end,foot,first,1]
        speed_force = loads[:end,foot,first,2]
        good = (support >= threshold_n) & (speed_force <= MAX_SUPPORT_SLIP * support)
        if len(good) < SUPPORT_STEPS:
            continue
        starts = np.flatnonzero(np.convolve(good.astype(int), np.ones(SUPPORT_STEPS,int), mode="valid") == SUPPORT_STEPS)
        if len(starts):
            tick = int(ticks[starts[0] + SUPPORT_STEPS - 1])
            outcomes.append(dict(bonus=min(1.,clearance/CLEARANCE_SATURATION_M), credit_tick=tick, foot=int(foot),
                                 crossing_tick=int(ticks[i+1]), clearance_m=clearance, reason="ordered_stable_first_tread"))
    return min(outcomes,key=lambda e:(e["credit_tick"],e["foot"])) if outcomes else dict(**zero,reason="no_clean_crossing_and_stable_landing")


def first_riser_deficit(course, ticks, foot_pose, toe_local_m, surfaces, contact_ticks, sensor_ids,
                        surface_ids, points, *, forbidden=None):
    """One nonpositive correction for an actual first upward riser strike with measured toe shortfall."""
    cfg = course.metadata() if hasattr(course, "metadata") else course
    zero = dict(reward_delta=0.,penalty_magnitude=0.,credit_tick=None,foot=None,precontact_tick=None,clearance_m=None)
    if cfg["kind"] == "down":
        return dict(**zero,reason="no_upward_first_edge")
    edge = cfg["geometry"]["start_x_m"]
    rise = cfg["geometry"]["riser_height_m"]
    height = cfg["spawn_floor_z_m"] + rise
    treads = [i for i,name in enumerate(surfaces) if "tread_" in name]
    terrain = np.isin(surface_ids,treads) & (points[:,0] > 0)
    if not terrain.any():
        return dict(**zero,reason="no_stair_contact")
    tick = int(contact_ticks[terrain].min())
    i = int(np.searchsorted(ticks,tick))
    if i < 2 or i >= len(ticks) or ticks[i] != tick:
        return dict(**zero,reason="insufficient_precontact_ticks")
    if forbidden is not None and np.any(forbidden[:i]):
        return dict(**zero,reason="earlier_guard")
    # Use the first physical stair contact, a front-facing normal, and the measured contact
    # point at the correct first face; top, lateral, nonfoot and later contacts are excluded.
    face = (terrain & (contact_ticks==tick) & (sensor_ids<2) & (surface_ids==surfaces.index("iic_tread_1"))
            & (points[:,4]<=-.90) & (np.abs(points[:,5])<=.20) & (np.abs(points[:,1]-edge)<=.01))
    if not face.any():
        return dict(**zero,reason="first_contact_not_first_front_face")
    toe = toe_positions(foot_pose[i-2:i],toe_local_m)
    for row in sorted(np.flatnonzero(face),key=lambda k:-points[k,0]):
        foot = int(sensor_ids[row])
        x,z = toe[-1,foot,[0,2]]
        clearance = float(z-height)
        if edge-.05 <= x <= edge and toe[-2,foot,0] < x and clearance < 0:
            magnitude = min(1.,-clearance/rise)
            return dict(reward_delta=-magnitude,penalty_magnitude=magnitude,credit_tick=tick,foot=foot,precontact_tick=int(ticks[i-1]),
                        x_minus_edge_m=float(x-edge),clearance_m=clearance,contact_point_m=points[row,1:4].tolist(),
                        contact_normal=points[row,4:7].tolist(),reason="first_upward_face_toe_deficit")
    return dict(**zero,reason="no_forward_toe_deficit_in_last_5cm")
