"""Replay original accepted PhysX rows for deterministic control-only downhill finishes."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from simulation.isaaclab.stair_contact_motion import LEGACY, MATERIAL
from simulation.isaaclab.stair_contacts import MIN_TOP_NORMAL_Z
from simulation.isaaclab.stair_first_contact import classify_first_contact
from simulation.isaaclab.stair_slip import DT, LoadedFootSlip
from simulation.isaaclab.stair_slip_replay import verify_safe_archive


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def rot(q):
    return Rotation.from_quat(q[..., [1,2,3,0]])


def load_selected(prov, slots):
    path=Path(prov["receipt"]); receipt=json.loads(path.read_text())
    assert sha(path)==prov["receipt_sha256"]
    data=path.parent/receipt["dataset"]["path"]
    assert sha(data)==receipt["dataset"]["sha256"]==prov["dataset_sha256"]
    verify_safe_archive(path,receipt)
    lanes={i:{"meta":receipt["lanes"][i]} for i in slots}
    with np.load(data) as raw:
        for stream,cols in [
            ("physics", "accepted_tick foot_pose foot_vel foot_surface_load torso_pose torso_vel descent_levels"),
            ("action", "episode_tick command requested_command raw_action"),
            ("contact", "accepted_tick points sensor_id surface_id"),
        ]:
            index=raw[stream+"_slot"]
            masks={i:index==i for i in slots}
            for col in cols.split():
                values=raw[stream+"_"+col]
                for i,selected in masks.items():
                    lanes[i][stream+"_"+col]=values[selected]
    return receipt,lanes


def loaded_witness(row,receipt,at):
    lane=row["meta"]; s=lane["support"]; mask=(row["contact_sensor_id"]<2)&(row["contact_points"][:,0]>0)&(row["contact_points"][:,6]>=MIN_TOP_NORMAL_Z)
    pts=row["contact_points"][mask].astype(float); foot=row["contact_sensor_id"][mask]; t=row["contact_accepted_tick"][mask]
    pose=np.concatenate(([lane["initial_state"]["foot_pose"]],row["physics_foot_pose"]))
    vel=np.concatenate(([lane["initial_state"]["foot_vel"]],row["physics_foot_vel"]))
    prev,now=pose[t-1,foot],pose[t,foot];p=pts[:,1:4];n=pts[:,4:7]
    local=rot(now[:,3:]).inv().apply(p-now[:,:3])
    vmat=(p-prev[:,:3]-rot(prev[:,3:]).apply(local))/DT
    vpre=vel[t-1,foot,:3]+np.cross(vel[t-1,foot,3:],p-prev[:,:3])
    size=lane["accepted_ticks"]
    f=np.zeros((size,2));np.add.at(f,(t-1,foot),pts[:,0])
    native=row["physics_foot_surface_load"].sum(axis=2)
    np.testing.assert_allclose(f,native[:,:,1],rtol=1e-6,atol=2e-5)
    results={}
    for method,v in ((LEGACY,vpre),(MATERIAL,vmat)):
        tangent=np.linalg.norm(v - n*np.sum(v*n,axis=1)[:,None],axis=1)
        weighted=np.zeros_like(f);np.add.at(weighted,(t-1,foot),pts[:,0]*tangent)
        tr=LoadedFootSlip(method);requested=None
        for tick,(load,vs) in enumerate(zip(f,weighted),start=1):
            tr.observe(tick,load,vs,s["support_threshold_n"])
            if tick==at:
                requested=dict(left_and_right_load_n=load.tolist(),left_and_right_speed_m_s=np.divide(vs,load,out=np.zeros(2),where=load>0).tolist(),
                               ongoing_path_mm=(np.array(tr.distance)*1000).tolist(),duration_ticks=list(tr.bursts),
                               window_excess_mm=(np.array(tr.excess)*1000).tolist())
        if method==LEGACY:
            measured=tr.witness; actual=s["slip_violation"]
            assert (measured is None)==(actual is None)
            if actual:
                assert measured["foot"]==actual["foot"] and measured["accepted_tick"]==actual["accepted_tick"]
                assert abs(actual["contiguous_path_m"]-measured["contiguous_path_m"])<1e-5
        first=tr.witness
        if first:
            idx=0 if first["foot"]=="left" else 1
            surface_load=row["physics_foot_surface_load"][first["accepted_tick"]-1,idx,:,1]
            first=dict(first, loaded_surfaces_n={receipt["surface_names"][j]:float(load) for j,load in enumerate(surface_load) if load>0})
        results[method]=dict(at_matched_tick=requested, first_violation=first, max_burst_mm=(np.array(tr.max_burst_m)*1000).tolist(),
                             max_duration_ms=(np.asarray(tr.max_burst_ticks)*2).tolist(),max_window_mm=(np.asarray(tr.max_window_m)*1000).tolist())
    return results


def summary(row,receipt,tick):
    lane=row["meta"]; assert np.array_equal(row["physics_accepted_tick"],np.arange(1,lane["accepted_ticks"]+1))
    sup=lane["support"]; profile=loaded_witness(row,receipt,tick)
    first=classify_first_contact(lane,receipt["surface_names"],receipt["terrain_sensor_links"],row["contact_accepted_tick"],
            row["contact_sensor_id"],row["contact_surface_id"],row["contact_points"])
    j=np.searchsorted(row["action_episode_tick"],tick-1,side="right")-1
    load=row["physics_foot_surface_load"][tick-1,:,:,1]
    at=dict(tick=tick, time_s=tick*DT, descent_levels=int(row["physics_descent_levels"][tick-1]), command=row["action_command"][j].tolist(),
            requested=row["action_requested_command"][j].tolist(), left_right_top_load_n=load.sum(1).tolist(),
            left_right_surfaces_n=[{receipt["surface_names"][i]:float(value) for i,value in enumerate(foot) if value>0} for foot in load],
            torso_x=float(row["physics_torso_pose"][tick-1,0]), torso_vx=float(row["physics_torso_vel"][tick-1,0]))
    forbidden=sup["forbidden_contact"]
    if forbidden:
        i=receipt["terrain_sensor_links"].index(forbidden["link"]); r=receipt["surface_names"].index(forbidden["surface"])
        rows=(row["contact_accepted_tick"]==forbidden["accepted_tick"])&(row["contact_sensor_id"]==i)&(row["contact_surface_id"]==r)
        raw=row["contact_points"][rows]
        verify=(raw[:,0]==forbidden["normal_n"])&np.all(raw[:,1:4]==forbidden["point_w"],axis=1)&np.all(raw[:,4:7]==forbidden["normal_w"],axis=1)
        assert verify.any()
    return dict(terminal=lane["outcome"], terminal_tick=lane["accepted_ticks"], terminal_s=lane["accepted_s"],first_contact=first,
                descent_levels=sup["descent_levels"], stable_tread_times_left_right_s=sup["descent_support_times_s"],
                landing_reached_s=sup["landing_first_reached_s"], stopped_s=sup["stopped_s"],
                bilateral_landing_contact_s=sup["bilateral_stop_contact_s"], matched_tick=at,
                normal_threshold_n=sup["support_threshold_n"], forbidden_contact=forbidden,slip=profile)


def audit_primary(summary_path):
    summary=json.loads(summary_path.read_text())
    prov=summary["provenance"]
    meta=json.loads(Path(prov["receipt"]).read_text())
    slots=[lane["slot"] for lane in meta["lanes"] if lane["outcome"]=="complete"]
    assert len(slots)==summary["by_course"]["all"]["safe"]
    rec,states=load_selected(prov,slots)
    rows={}
    for slot in slots:
        lane=states[slot]["meta"]
        result=loaded_witness(states[slot],rec,lane["accepted_ticks"])[MATERIAL]
        rows[slot]=dict(kind=lane["course"],rise_m=lane["rise_m"],going_m=lane["going_m"],
                        stopped_s=lane["support"]["stopped_s"],ordered_descent=lane["support"]["descent_levels"],
                        **result)
    return dict(score=str(summary_path),score_sha256=sha(summary_path),
                provenance={k:prov[k] for k in ("receipt","receipt_sha256","dataset_sha256","checkpoint_sha256","seed","update")},
                original_passes=len(slots),trials=75,material_replay_on_completed_trajectories=rows)


def compare(result_path):
    m=json.loads(result_path.read_text())
    prov={arm:m[arm]["provenance"] for arm in ("control","adaptive")}
    ids=[line["slot"] for line in m["paired_lanes"] if line["course"]=="down" and line["control"]["safe_complete"] and not line["adaptive"]["safe_complete"]]
    all_passers={arm:[r["slot"] for r in m["paired_lanes"] if r[arm]["safe_complete"]] for arm in prov}
    slots=sorted(set(ids+all_passers["control"]+all_passers["adaptive"]))
    materials={};reports={}
    for arm in prov:
        rec,states=load_selected(prov[arm], slots)
        reports[arm]=(rec,states)
        materials[arm]={}
        for i in all_passers[arm]:
            r=states[i];lane=r["meta"]
            replay=loaded_witness(r,rec,lane["accepted_ticks"])[MATERIAL]
            materials[arm][i]=dict(kind=lane["course"],rise=lane["rise_m"],going=lane["going_m"],**replay,
                                   ordered_levels=lane["support"]["descent_levels"],stopped_s=lane["support"]["stopped_s"])
    pairs={}
    for i in ids:
        a,b=(reports[arm][1][i] for arm in ("control","adaptive"))
        end=min(a["meta"]["accepted_ticks"],b["meta"]["accepted_ticks"])
        n=min(len(a["physics_foot_pose"]),end)
        xyz=np.linalg.norm(a["physics_foot_pose"][:n,:,:3]-b["physics_foot_pose"][:n,:,:3],axis=2)
        first_cm=np.flatnonzero(xyz.max(1)>.01)
        initial_error={k:float(abs(np.array(a["meta"]["initial_state"][k])-np.array(value)).max())
                       for k,value in b["meta"]["initial_state"].items()}
        pairs[i]=dict(rise_m=a["meta"]["rise_m"],going_m=a["meta"]["going_m"],geometry=a["meta"]["course_geometry"]["geometry"],
                      maximum_abs_initial_state_difference=initial_error,
                      first_foot_link_separation_above_cm_tick=int(first_cm[0]+1) if len(first_cm) else None,
                      max_abs_first_raw_joint_action_difference=float(abs(a["action_raw_action"][0]-b["action_raw_action"][0]).max()),
                      control=summary(a,reports["control"][0],end),adaptive=summary(b,reports["adaptive"][0],end))
    return dict(frozen_score=str(result_path),score_sha256=sha(result_path),provenance=prov,canonically_safe=all_passers,
                material_replay_on_completed_trajectories=materials,control_only_downhill=pairs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("frozen_score",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--primary-only",action="store_true")
    a=p.parse_args();r=(audit_primary if a.primary_only else compare)(a.frozen_score);a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+"\n")
    print("checked", list(r.get("control_only_downhill",r["material_replay_on_completed_trajectories"])))
