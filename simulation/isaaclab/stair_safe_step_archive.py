# Author: Codex (IIC)
"""Reconstruct the contacting foot, terrain, and measured pre-contact toe motion."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_contacts import FOOT_NAMES, MIN_TOP_NORMAL_Z
from simulation.isaaclab.stair_course import Course, HAZARDS, MAX_SUPPORT_SLIP, SUPPORT_STEPS
from simulation.isaaclab.stair_episode_archive import file_sha256
from simulation.isaaclab.stair_lane_layout import recorded_lane_y
from simulation.isaaclab.stair_vision_metrics import contact_order, foot_metrics


def rotate(q,v):
    u = q[...,1:]
    t = 2 * np.cross(u, v)
    return v + q[...,:1]*t + np.cross(u,t)


def recorded_course(lane):
    """Reconstruct the assigned collider boxes from the archived scene."""
    geometry = lane["course_geometry"]["geometry"]
    going = geometry["going_m"]
    if lane.get("going_m", going) != going or lane["rise_m"] != geometry["riser_height_m"]:
        raise ValueError("Lane dimensions disagree with its recorded course")
    course = Course(lane["course"], lane["rise_m"], steps=geometry["step_count"],
                    going_m=going, approach_m=geometry["start_x_m"])
    if any(geometry[key] != value for key, value in course.truth.items() if key in geometry):
        raise ValueError("Reconstructed course disagrees with its archived geometry")
    return course


def recorded_episode(receipt):
    manifest = json.loads(receipt.read_text())
    dataset = receipt.parent / manifest["dataset"]["path"]
    if file_sha256(dataset) != manifest["dataset"]["sha256"]:
        raise ValueError("Raw episode hash mismatch")
    return manifest, dataset, file_sha256(receipt)


def point_record(m, ids, arrays, index):
    slots,ticks,bodies,surfaces,points=arrays
    pt=points[index]
    return dict(tick=int(ticks[index]), link=m["terrain_sensor_links"][bodies[index]],
                surface=m["surface_names"][surfaces[index]],point_w=pt[1:4].tolist(),
                normal_w=pt[4:7].tolist(),normal_n=float(pt[0]),
                kind=("nonfoot" if bodies[index]>=len(FOOT_NAMES) else "top" if pt[6]>=MIN_TOP_NORMAL_Z else "side"))


def command_window(action_ticks, command, ticks, stop):
    """Select only actual forward-command motion and its preceding 100 ms baseline."""
    forward = action_ticks[command[:, 0] > 0]
    if not len(forward):
        empty = np.zeros(ticks.shape, dtype=bool)
        return None, empty, empty
    start = int(forward[0])
    return start, (ticks >= start) & (ticks < stop), (ticks >= start - 50) & (ticks < start)


def support_collision_order(support_tick, collision_tick):
    if support_tick is None:
        return "no_support"
    if collision_tick is None:
        return "no_terminal_collision"
    if support_tick == collision_tick:
        return "same_tick"
    return "before" if support_tick < collision_tick else "after"


def first_support_timing(lane, ticks, tread_loads, dt):
    """Replay the first ordered tread only, including candidate windows ending on a failed tick."""
    if not np.array_equal(ticks, np.arange(1, lane["accepted_ticks"]+1)) or tread_loads.shape != (len(ticks), 2, 3):
        raise ValueError("First support requires both feet's loads on each accepted physics tick")
    support = lane["support"]
    guard = support.get("forbidden_contact")
    collision_tick = guard["accepted_tick"] if guard else None
    if collision_tick is not None and collision_tick != lane["accepted_ticks"]:
        raise ValueError("Terminal collision and accepted physics clock disagree")
    force = tread_loads[:, :, 1]
    speed_force = tread_loads[:, :, 2]
    eligible = (force >= support["support_threshold_n"]) & (speed_force <= MAX_SUPPORT_SLIP*force)
    rejected_terminal = lane["outcome"] in HAZARDS and lane.get("rejected_candidate") is None
    recorded_key = "descent_support_times_s" if lane["course"] == "down" else "ascent_support_times_s"
    recorded = support.get(recorded_key)
    by_foot = []
    candidates = []
    for foot in range(2):
        tick = None
        if len(ticks) >= SUPPORT_STEPS:
            window = np.convolve(eligible[:,foot].astype(int), np.ones(SUPPORT_STEPS,int), mode="valid")
            starts = np.flatnonzero(window == SUPPORT_STEPS)
            if starts.size:
                tick = int(ticks[starts[0] + SUPPORT_STEPS - 1])
        candidates.append(tick)
        if rejected_terminal and tick == lane["accepted_ticks"]:
            tick = None
        if recorded is not None:
            seconds = recorded[0][foot]
            if (seconds is None) != (tick is None) or (tick is not None and not np.isclose(seconds, tick*dt, atol=1e-9, rtol=0)):
                raise ValueError("Recorded first support disagrees with the archived tread load window")
        by_foot.append(tick)
    first = min((t for t in by_foot if t is not None), default=None)
    candidate = min((t for t in candidates if t is not None), default=None)
    return dict(tick=first, feet=[side for side,t in zip(("left","right"),by_foot) if first is not None and t == first],
                terminal_collision_tick=collision_tick, relative_to_terminal_collision=support_collision_order(first, collision_tick),
                first_load_window_tick=candidate, load_window_relative_to_terminal_collision=support_collision_order(candidate, collision_tick))


def analyze(receipt, toe_manifest):
    m,path,receipt_sha=recorded_episode(receipt)
    landmark=np.array(json.loads(toe_manifest.read_text())["toe_landmarks_foot_local_m"])
    n=np.load(path)
    views={key:n[key] for key in ("physics_slot","physics_accepted_tick","physics_foot_pose",
           "physics_torso_pose","physics_foot_surface_load","action_slot","action_episode_tick","action_command")}
    pts=tuple(n[k] for k in ("contact_slot","contact_accepted_tick","contact_sensor_id","contact_surface_id","contact_points"))
    slots,ct,link,surf,point=pts
    loaded=point[:,0]>0
    centers = np.asarray([recorded_lane_y(lane) for lane in m["lanes"]])
    contact_displacement=abs(point[loaded,2] - centers[slots[loaded]])
    out=[]
    for lane in m["lanes"]:
        i=lane["slot"]; sup=lane["support"]; cfg=lane["course_geometry"]
        c=recorded_course(lane)
        boxes={b["name"]:b for b in c.boxes}
        flight=c.up_treads + c.down_treads
        edge=cfg["geometry"]["start_x_m"]
        targets=np.array([m["surface_names"].index(s) for s in flight])
        approach = ((surf == m["surface_names"].index(c.approach_name)) & (abs(point[:,1]-edge) <= .02)
                    & ((point[:,6] < MIN_TOP_NORMAL_Z) | (link >= len(FOOT_NAMES))))
        obs=np.flatnonzero(loaded & (slots==i) & (np.isin(surf,targets) | (approach if c.kind=="down" else False)))
        first_contacts = [] if not len(obs) else [
            point_record(m, i, pts, int(index)) for index in obs[ct[obs] == ct[obs].min()]
        ]
        first = min(first_contacts, key=contact_order, default=None)
        guard=sup.get("forbidden_contact")
        final_surface=guard["surface"] if guard else None
        final_box=boxes.get(final_surface)
        bounds=None
        if final_box:
            center,half=np.array(final_box["pos"]),np.array(final_box["size"])
            x0,x1=center[0]-half[0],center[0]+half[0]; top=center[2]+half[2]
            g=guard["point_w"]
            bounds=dict(leading_x_m=x0,trailing_x_m=x1,top_z_m=top,contact_z_minus_top_m=g[2]-top,
                        min_abs_contact_x_to_edge_m=min(abs(g[0]-x0),abs(g[0]-x1)))
        ids=np.flatnonzero(views["physics_slot"]==i)
        ticks=views["physics_accepted_tick"][ids]
        first_loads=views["physics_foot_surface_load"][ids,:,m["surface_names"].index(flight[0]),:]
        support_timing=first_support_timing(lane,ticks,first_loads,m["physics_dt_s"])
        f=views["physics_foot_pose"][ids]
        toe=f[...,:3]+rotate(f[...,3:],landmark)
        a=np.flatnonzero(views["action_slot"]==i)
        cmd=views["action_command"][a]; at=views["action_episode_tick"][a]
        stop=first["tick"] if first else lane["accepted_ticks"]+1
        start,before,settled=command_window(at,cmd,ticks,stop)
        foot_out={}
        for side,label in enumerate(("left","right")):
            initial=np.array(lane["initial_state"]["foot_pose"][side])
            z0=(initial[:3]+rotate(initial[3:],landmark[side]))[2]
            b=boxes[flight[0]]
            foot_out[label]=foot_metrics(ticks[before],toe[before,side,0],toe[before,side,2],
                z0,float(np.median(toe[settled,side,2])) if settled.any() else None,start,
                edge,b["pos"][2]+b["size"][2],c.spawn_floor_z,m["physics_dt_s"],
                views["physics_foot_surface_load"][ids][before,side,:,1].sum(axis=1)>1)
        rejected=lane["rejected_candidate"]
        out.append(dict(slot=i,course=c.kind,rise_m=c.rise_m,going_m=c.going_m,outcome=lane["outcome"],
            failed_contact=guard,failed_surface_geometry=bounds,
            joint_limit_violations=(rejected or {}).get("violations"),first_stair_contact=first,
            first_stair_contacts=first_contacts,
            initial_torso_to_first_edge_m=edge-lane["initial_state"]["torso_pose"][0],
            first_contact_observation_stop_tick=stop,command_start_tick=start,
            precontact_ticks_after_forward_command=int(before.sum()),strict_precontact_feet=foot_out,
            first_ordered_support=support_timing,
            accepted_ticks=lane["accepted_ticks"],first_stair_edge_x_m=edge,
            ascent_levels=sup["ascent_levels"],descent_levels=sup["descent_levels"],
            accepted_post_first_contact_ticks=0 if not first else lane["accepted_ticks"]-first["tick"],
            collider_geometry=cfg["collider_geometry"]))
    return dict(run_id=m["run_id"],checkpoint_sha256=m["checkpoint_sha256"],policy_mode=m["policy_mode"],
        receipt_sha256=receipt_sha, dataset_sha256=m["dataset"]["sha256"],toe_source=str(toe_manifest),
        native_sole_landmarks_foot_link_m=landmark.tolist(),gait_rule_id=m["gait_rule_id"],
        positive_contact_points=int(loaded.sum()),max_abs_contact_y_from_own_lane_m=float(contact_displacement.max()),
        lane_center_spacing_m=8.,outcome_counts=dict(Counter(l["outcome"] for l in out)),lanes=out,
        crossing_rule="linear interpolation between accepted adjacent physics ticks strictly before first stair contact; null if no observed crossing")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt",type=Path)
    p.add_argument("--toe-manifest",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    doc=analyze(a.receipt,a.toe_manifest)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n")
    print(doc["run_id"],doc["outcome_counts"],doc["max_abs_contact_y_from_own_lane_m"],flush=True)


if __name__=="__main__":
    main()
