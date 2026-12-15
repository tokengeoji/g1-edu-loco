"""Resolve ascending first-tread terminal contacts on fixed native Isaac trajectories."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from simulation.isaaclab.stair_contact_curriculum import FirstAscentLipResponse
from simulation.isaaclab.stair_contact_motion import rotation_wxyz
from simulation.isaaclab.stair_entry_swing_foot import _POINTS, _RADIUS
from simulation.isaaclab.stair_first_contact import classify_first_contact, terminal_contact_witness


def digest(path):
    with path.open("rb") as reader:
        return file_digest(reader, "sha256").hexdigest()


def trace_data(path, receipt):
    with np.load(path, allow_pickle=False) as z:
        fields = """physics_slot physics_accepted_tick physics_foot_pose physics_foot_vel physics_foot_surface_load physics_ascent_levels
        contact_slot contact_accepted_tick contact_points contact_sensor_id contact_surface_id
        action_slot action_episode_tick action_command action_position_target action_applied_target""".split()
        data = {k: z[k] for k in fields}
        for k in ("action_entry_reason", "action_entry_swing_foot", "action_requested_command"):
            if k in z.files:
                data[k] = z[k]
    if receipt["physics_dt_s"] != .002 or len(receipt["lanes"]) != 75 or receipt["policy_mode"] != "student_mean":
        raise ValueError("Expected a fixed 75-lane mean-policy evaluation at 500 Hz")
    return data


def action_window(d, t):
    mask = (d["action_episode_tick"] < t) & (d["action_episode_tick"] >= t - 200)
    if not mask.any():
        raise ValueError("No pre-impact policy command")
    return mask


def score_lane(lane, meta, d):
    names, links = meta["surface_names"], meta["terrain_sensor_links"]
    ticks, sensors, surfaces, points = [d[k] for k in ("contact_accepted_tick", "contact_sensor_id",
                                                       "contact_surface_id", "contact_points")]
    first = classify_first_contact(lane, names, links, ticks, sensors, surfaces, points, policy_mode=meta["policy_mode"])
    action_ticks = d["action_episode_tick"]
    requested = d.get("action_requested_command", d["action_command"])[:, 0]
    issued = d["action_command"][:, 0]
    reasons = np.char.decode(d.get("action_entry_reason", np.full(len(issued), b"operator")), "utf-8")
    first_tick = first["first_stair_contact_tick"]
    end = first_tick or lane["accepted_ticks"]
    early = action_ticks < end
    base = dict(slot=lane["slot"], course=lane["course"], rise_m=lane["rise_m"], going_m=lane["going_m"],
                outcome=lane["outcome"], first_stair_contact_tick=first_tick,
                any_first_stair_collision=first["collision_on_first_stair_contact"],
                stable_first_ascent=int(lane["support"]["ascent_levels"] >= 1),
                prior_first_low_toe_stop=bool(np.any(early & (issued == 0) & (requested > 0) & (reasons == "low_toe_at_lip"))))
    guard = lane["support"].get("forbidden_contact") or {}
    if (lane["course"] == "down" or lane["outcome"] != "foot_side_collision" or guard["surface"] != "iic_tread_1"):
        return base, None
    hit = np.flatnonzero(terminal_contact_witness(guard, names, links, ticks, sensors, surfaces, points))[0]
    t, foot = int(ticks[hit]), int(sensors[hit])
    physical = d["physics_accepted_tick"]
    np.testing.assert_array_equal(physical, np.arange(1, t+1))
    tick = t-1  # Array position of post-solver impact frame.
    geo = lane["course_geometry"]["geometry"]
    lip = geo["start_x_m"]
    rise = lane["rise_m"]
    at_front = (abs(points[hit,1]-lip)<=.025 and
                abs(points[hit,2]-lane["lane_world_y_m"]) < geo["width_m"]/2-.015)
    loads = d["physics_foot_surface_load"][:,foot,:,1].sum(axis=1)
    poses = d["physics_foot_pose"][:,foot].astype(np.float64)
    rotations = rotation_wxyz(poses[:,3:])
    force, p, n = float(points[hit,0]), points[hit,1:4].astype(np.float64), points[hit,4:7].astype(np.float64)
    body_local = rotations[-1].T @ (p - poses[-1,:3])
    # Track this actual contacting material point in world coordinates, including pitch/roll, before collision.
    material = poses[:,:3] + rotations @ body_local
    sole = poses[:,None,:3] + np.einsum("tij,pj->tpi", rotations, _POINTS)
    toe_z = np.min(sole[:,2:5,2] - _RADIUS[2:5],axis=1)
    front_x = np.max(sole[:,2:5,0] + _RADIUS[2:5],axis=1)
    heel_x = np.min(sole[:,:2,0] - _RADIUS[:2],axis=1)
    load_min = lane["support"]["support_threshold_n"]
    loaded = np.flatnonzero(loads[:-1] >= load_min)
    swing_start = int(loaded[-1]+1) if len(loaded) else 0
    apex = swing_start + int(np.argmax(toe_z[swing_start:]))
    at = d["physics_foot_vel"][:,foot,2].astype(np.float64)
    delta = np.diff(material, axis=0)/.002
    mask = action_window(d, t)
    actual_zeros = (issued == 0) & (requested > 0)
    low = actual_zeros & (reasons == "low_toe_at_lip")
    starts = np.flatnonzero(mask & low & ~np.r_[False, low[:-1]])
    window = []
    for j in starts:
        clock = int(action_ticks[j])
        if clock < 2:
            continue
        state = clock-1  # command tick is the preceding accepted physics state.
        window.append(dict(tick=clock, lead_time_ms=2*(t-clock), prior_vx=float(issued[j-1]),
                           commanded_vx=float(issued[j]), requested_vx=float(requested[j]),
                           flagged_foot=int(d["action_entry_swing_foot"][j]),
                           actual_toe_clearance_m=float(toe_z[state]-rise),
                           actual_toe_dx_from_lip_m=float(front_x[state]-lip),
                           struck_material_vz_at_command_m_s=float(delta[state-1,2]),
                           swing_toe_apex_tick=apex+1))
    on_hit = (ticks == t) & (points[:,0] > 0)
    side = on_hit & ((sensors>=2)|(points[:,6]<.95))
    same_surface = surfaces == names.index("iic_tread_1")
    previous_positive = (ticks < t) & same_surface & (points[:,0] > 0)
    earlier_own = previous_positive & (sensors==foot)
    lateral = points[side,0] * np.linalg.norm(points[side,4:6],axis=1)
    course = SimpleNamespace(up_treads=["iic_tread_1"], truth=geo, rise_m=rise,
                             spawn_floor_z=lane["course_geometry"]["spawn_floor_z_m"])
    tracker = SimpleNamespace(up=SimpleNamespace(levels=int(d["physics_ascent_levels"][tick-1])), course=course)
    response = FirstAscentLipResponse(round(lane["course_geometry"]["horizon_s"]/.002),tracker)
    contacts = [SimpleNamespace(is_top=points[k,6]>=.95, normal_w=points[k,4:7].tolist(),
                                point_w=points[k,1:4].tolist(), surface=names[surfaces[k]], normal_n=float(points[k,0]))
                for k in np.flatnonzero(on_hit & (sensors<2))]
    deferred, cause = response.observe_tick(t, contacts, bool((on_hit & (sensors>=2)).any()),
                                            lane["support"].get("slip_violation"), None)
    at_top = abs(p[2] - rise) <= .001
    vertical = abs(n[2]) <= 1e-5
    if not at_front:
        category = "other_first_tread_face"
    elif at_top and n[2] > 1e-5:
        category = "upper_edge"
    elif vertical:
        category = "vertical_preimpact_falling" if delta[-2,2] < 0 else "vertical_preimpact_rising"
    else:
        category = "other"
    slew = np.max(abs(d["action_applied_target"][mask]-d["action_position_target"][mask]))
    return base, dict(**base, type=category, tick=t, first_encounter=first_tick==t,
                      first_prior_tread_top_tick=int(ticks[previous_positive].min()) if previous_positive.any() else None,
                      prior_own_first_tread_contact_ticks=int(np.unique(ticks[earlier_own]).size),
                      prior_own_first_tread_max_top_load_n=float(d["physics_foot_surface_load"][:-1,foot,names.index("iic_tread_1"),1].max()),
                      foot=links[foot], contact_point_w_m=p.tolist(), contact_local_m=body_local.tolist(),
                      contact_dx_from_ankle_m=float(p[0]-poses[-1,0]), lowest_heel_dx_from_lip_m=float(heel_x[-1]-lip),
                      normal=n.tolist(), normal_force_n=force, lateral_n=float(force*np.linalg.norm(n[:2])),
                      all_forbidden_in_mild_window=bool(np.all((sensors[side]<2)&same_surface[side]&(points[side,6]>=.80)&(points[side,6]<.95))),
                      all_forbidden_summed_lateral_n=float(lateral.sum()),
                      summed_lateral_impulse_ns=float(lateral.sum()*.002),
                      native_first_tick_deferred=bool(deferred), native_first_tick_reason=cause,
                      native_first_tick_impulse_ns=response.side_impulse_ns,
                      mild_under_040_ns=bool(np.all((sensors[side]<2)&same_surface[side]&(points[side,6]>=.80)&(points[side,6]<.95))
                                              and lateral.sum()*.002 <= .40 and at_front),
                      positive_contacts_at_hit=[dict(link=links[sensors[k]], surface=names[surfaces[k]],
                                                     normal_n=float(points[k,0]), point_w_m=points[k,1:4].tolist(),
                                                     normal_w=points[k,4:7].tolist()) for k in np.flatnonzero(on_hit)],
                      forbidden_points_at_hit=int(np.count_nonzero(side)),
                      top_skin_error_m=float(p[2]-rise), loaded_threshold_n=float(load_min),
                      ankle_vz_pre_post_m_s=at[-2:].tolist(), material_vz_pre_through_impact_m_s=delta[-2:,2].tolist(),
                      material_vz_pre_10ms_m_s=float((material[-2,2]-material[-7,2])/.010),
                      last_loaded_tick=int(loaded[-1]+1) if len(loaded) else None,
                      swing_window_before_contact_ms=2*(t-swing_start-1), swing_peak_ankle_z_m=float(poses[swing_start:,2].max()),
                      swing_peak_front_sphere_bottom_z_m=float(toe_z[apex]),
                      swing_toe_apex_tick=apex+1, front_dx_from_lip_at_apex_m=float(front_x[apex]-lip),
                      swing_peak_hit_material_z_m=float(material[swing_start:,2].max()),
                      gate_timing=window, low_toe_stop_any_prior_400ms=bool(np.any(mask&low)),
                      low_toe_stop_at_hit=bool(low[-1]), issued_requested_vx_at_hit_m_s=[float(issued[-1]),float(requested[-1])],
                      reason_at_hit=str(reasons[-1]), maximum_slew_clip_last_400ms_rad=float(slew),
                      slew_clip_at_hit_rad=float(abs(d["action_applied_target"][-1]-d["action_position_target"][-1]).max()))


def score(receipt):
    meta = json.loads(receipt.read_bytes())
    raw = receipt.parent / meta["dataset"]["path"]
    if digest(receipt) != receipt.parent.name or digest(raw) != meta["dataset"]["sha256"]:
        raise ValueError("Archive checksum mismatch")
    data = trace_data(raw, meta)
    selected, all_rows = [], []
    for lane in meta["lanes"]:
        slot = lane["slot"]
        masks = {kind: data[kind+"_slot"]==slot for kind in ("physics","action","contact")}
        subset = {k:v[masks[k.split("_",1)[0]]] for k,v in data.items()}
        base, row = score_lane(lane, meta, subset)
        all_rows.append(base)
        if row:
            selected.append(row)
    first = [r for r in all_rows if r['course']!='down']
    return dict(receipt=str(receipt),receipt_sha256=receipt.parent.name,raw=str(raw),raw_sha256=meta["dataset"]["sha256"],
                run=meta["run_id"],checkpoint_sha256=meta["checkpoint_sha256"],seed=meta["seed"],
                trials=len(all_rows),ascent_approach_trials=len(first),safe75=sum(r["outcome"]=="complete" for r in all_rows),
                first_contact_collisions_75=sum(r["any_first_stair_collision"] for r in all_rows),
                first_tread_side_terminations=len(selected),type_counts=dict(Counter(r["type"] for r in selected)),
                terminate_on_first_contact=sum(r["first_encounter"] for r in selected),records=selected,
                controls=first)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(score(args.receipt),indent=2,allow_nan=False)+"\n")
