# Author: Codex (IIC)
"""Check every frozen safe finish independently from raw PhysX force, normal, foot pose and twist."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from simulation.isaaclab.stair_contact_motion import LEGACY, MATERIAL, POST, RULE_IDS
from simulation.isaaclab.stair_contacts import MIN_TOP_NORMAL_Z
from simulation.isaaclab.stair_slip import DT, LoadedFootSlip
from simulation.isaaclab.stair_slip_history_inputs import digest
from simulation.isaaclab.stair_slip_replay import verify_safe_archive
from simulation.isaaclab.stair_train import replace_json


def rotation(q):
    return Rotation.from_quat(q[:,[1,2,3,0]])


def verify_panel(seal, arm):
    """Independently check a single sealed evaluation's active detector and all claimed finishes."""
    s=json.loads(seal.read_text());receipt=Path(s["receipt"]);m=json.loads(receipt.read_text())
    if any(lane['support']['slip_rule_id'] != RULE_IDS[arm] for lane in m['lanes']):
        raise ValueError('Requested estimator differs from the recorded per-lane guard')
    origin=receipt.parent/m["dataset"]["path"]
    if digest(receipt)!=s["receipt_sha256"] or digest(origin)!=s["dataset_sha256"]:
        raise ValueError("Changed frozen evidence")
    # This separately validates original accepted 500-tick bilateral final hold,
    # no hardware/collision/path/balance violation, sequential treads and slip report.
    verify_safe_archive(receipt,m)
    rows=[]
    prefixes=[]
    with np.load(origin,allow_pickle=False) as arc:
        keys=("physics_slot","physics_accepted_tick","physics_foot_pose","physics_foot_vel","physics_foot_surface_load",
              "contact_slot","contact_sensor_id","contact_accepted_tick","contact_points")
        trace={k:arc[k] for k in keys}
    for lane in m["lanes"]:
        i=lane["slot"]
        p=trace["physics_slot"]==i
        c=trace["contact_points"]
        use=(trace["contact_slot"]==i) & (trace["contact_sensor_id"]<2) & (c[:,0]>0) & (c[:,6]>=MIN_TOP_NORMAL_Z)
        points=c[use].astype(np.float64)
        feet=trace["contact_sensor_id"][use];tick=trace["contact_accepted_tick"][use]
        pose=np.concatenate(([lane["initial_state"]["foot_pose"]],trace["physics_foot_pose"][p]))
        vel=np.concatenate(([lane["initial_state"]["foot_vel"]],trace["physics_foot_vel"][p]))
        n=lane["accepted_ticks"]; normal=points[:,4:7]
        force=np.zeros((n,2));np.add.at(force,(tick-1,feet),points[:,0])
        impulse=trace["physics_foot_surface_load"][p].sum(axis=2)
        if not np.allclose(force,impulse[:,:,1],rtol=1e-7,atol=1e-5):
            raise ValueError("Raw upward normal force disagrees with terminal evidence")
        before,after=pose[tick-1,feet],pose[tick,feet]
        v0,v1=vel[tick-1,feet],vel[tick,feet]
        offset=rotation(after[:,3:]).inv().apply(points[:,1:4]-after[:,:3])
        vmat=(points[:,1:4]-(before[:,:3]+rotation(before[:,3:]).apply(offset)))/DT
        motions={LEGACY:v0[:,:3]+np.cross(v0[:,3:],points[:,1:4]-before[:,:3]),
                 POST:v1[:,:3]+np.cross(v1[:,3:],points[:,1:4]-after[:,:3]),
                 MATERIAL:vmat}
        checks={}
        for name,vec in motions.items():
            tang=np.linalg.norm(vec-normal*np.sum(vec*normal,axis=1)[:,None],axis=1)
            weighted=np.zeros_like(force);np.add.at(weighted,(tick-1,feet),points[:,0]*tang)
            tr=LoadedFootSlip(name)
            for t,(f,v) in enumerate(zip(force,weighted,strict=True),start=1):
                tr.observe(t,f,v,lane["support"]["support_threshold_n"])
            if name==arm:
                # Legacy uses PhysX float32 twists; independent rotations operate
                # in float64. Compare speed (m/s) only when each foot is loaded.
                loaded=force>=lane["support"]["support_threshold_n"]
                err=float(np.max(np.abs(weighted-impulse[:,:,2])[loaded]/force[loaded], initial=0.0))
                actual=lane["support"].get("slip_violation")
                stamps=lambda item:None if item is None else (item["accepted_tick"],item["foot"],item["exceeded"])
                if stamps(actual)!=stamps(tr.witness) or err>5e-5:
                    raise ValueError(f"Inconsistent raw slip: slot={i}, {err}, {actual}, {tr.witness}")
            checks[name]=tr.report()
        prefixes.append(dict(slot=i,course=lane["course"],rise_m=lane["rise_m"],going_m=lane["going_m"],native_terminal=lane["outcome"],
                             measured_ticks=n,first_witness={key:x["slip_violation"] for key,x in checks.items()}))
        if lane["outcome"]!="complete":
            continue
        hold=lane["support"]["bilateral_stop_contact_s"]
        bilateral=bool(n>=500 and np.all(force[-500:] >= lane["support"]["support_threshold_n"]))
        if hold<1.-1e-12 or not bilateral:
            raise ValueError("Incomplete 1 s force-qualified bilateral stop")
        rows.append(dict(slot=i,kind=lane["course"],rise_m=lane["rise_m"],going_m=lane["going_m"],accepted_ticks=n,
                         ordered_ascent=lane["support"]["ascent_levels"],ordered_descent=lane["support"]["descent_levels"],
                         bilateral_stop_s=hold,positive_top_contact_points=len(points),both_feet_loaded_final_500_ticks=bilateral,
                         active_estimator_loaded_speed_difference_max_m_s=err,detector_replay=checks))
    prior_terminal_slips=[c for c in prefixes if c["native_terminal"]=="loaded_foot_slip"]
    other=MATERIAL if arm==LEGACY else LEGACY
    prefixes_result=dict(raw=str(origin),raw_sha256=digest(origin),total=len(prefixes),native_slip_failures=len(prior_terminal_slips),
            other_estimator_violated_by_native_slip_endpoint=sum(c["first_witness"][other] is not None for c in prior_terminal_slips),
            other_estimator_clear_at_native_slip_endpoint=sum(c["first_witness"][other] is None for c in prior_terminal_slips),lanes=prefixes)
    finish=dict(raw=str(origin),raw_sha256=digest(origin),independently_confirmed=len(rows),completed=rows)
    return finish, prefixes_result


def investigate(study):
    evidence, all_prefixes = {}, {}
    for arm in (LEGACY,MATERIAL):
        seal = study/f"frozen-{arm}"/"verified.json"
        if seal.exists():
            evidence[arm], all_prefixes[arm] = verify_panel(seal, arm)
    replace_json(study/"frozen-finish-point-verification.json",evidence)
    replace_json(study/"frozen-dual-rule-prefixes.json",all_prefixes)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    investigate(p.parse_args().study)
