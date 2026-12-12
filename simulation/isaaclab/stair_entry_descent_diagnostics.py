# Author: Codex (IIC)
"""Inspect each missed downward first-foot support without changing issued commands."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_entry_optical_replay import relative_feet
from simulation.isaaclab.stair_entry_descent_map_probe import OpticalMapProbe
from simulation.isaaclab.stair_entry_readiness_v2 import BoundedStairEntryReadiness
from simulation.isaaclab.stair_episode_archive import file_sha256
from simulation.isaaclab.stair_policy import load_config


def intervals(mask):
    padded = np.r_[False, mask, False].astype(int)
    starts = np.flatnonzero(np.diff(padded) == 1) + 1
    ends = np.flatnonzero(np.diff(padded) == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e-s+1 >= 20]


def diagnose(lane, first, data, cfg):
    slot = lane["slot"]
    pp = np.flatnonzero(data["physics_slot"] == slot)
    aa = np.flatnonzero(data["action_slot"] == slot)
    dd = np.flatnonzero(data["depth_slot"] == slot)
    ticks = data["physics_accepted_tick"][pp]
    if not np.array_equal(ticks, np.arange(1,len(pp)+1)):
        raise ValueError("Physics samples unavailable for support scoring")
    initial = lane["initial_state"]
    torso = np.concatenate(([initial["torso_pose"]], data["physics_torso_pose"][pp]))
    feet = np.concatenate(([initial["foot_pose"]], data["physics_foot_pose"][pp]))
    load = data["physics_foot_surface_load"][pp, :, first]
    threshold = lane["support"]["support_threshold_n"]
    force_ok = (load[:,:,1] >= threshold) & (load[:,:,2] <= .2*load[:,:,1])
    windows = [intervals(m) for m in force_ok.T]
    # Evaluate onboard signals only. Force windows are isolated to offline scoring.
    gate = BoundedStairEntryReadiness(1, cfg)
    shadow = OpticalMapProbe()
    nframe = 0
    by_side = [[], []]
    alternatives = {k:dict(run=np.zeros(2,dtype=int),claim=None) for k in ("all_tests","remove_only_age","relative_height_no_absolute_z","third_rim_optical_map","registered_sole_and_observed_swing")}
    mismatches = 0
    image_pose = None
    for j in aa:
        t = int(data["action_episode_tick"][j])
        while nframe < len(dd) and data["depth_exposure_tick"][dd[nframe]] <= t:
            k = dd[nframe]
            ft = data["depth_exposure_tick"][k]
            image_pose = torso[ft]
            gate.capture(int(ft), data["depth_raw_axial_m"][k:k+1], torso[ft:ft+1,3:])
            shadow.capture(gate,data["depth_raw_axial_m"][k],torso[ft,3:])
            shadow.optical_foot_samples(relative_feet(torso[ft],feet[ft]),torso[ft,3:],int(ft))
            nframe += 1
        cmd = gate.command(t, data["action_requested_command"][j:j+1], data["action_observed_gravity"][j:j+1],
                           data["action_observed_angular"][j:j+1], relative_feet(torso[t], feet[t])[None])
        diag = gate.last[0]
        mismatches += int(not np.allclose(cmd[0], data["action_command"][j], rtol=0., atol=2e-4))
        tests = diag.get("landing_checks")
        if not tests:
            for alt in alternatives.values():
                alt["run"][:] = 0
            continue
        shadow_ok=shadow.checks(gate,t,relative_feet(torso[t],feet[t]),data["action_observed_gravity"][j],
                                data["action_observed_angular"][j],data["action_requested_command"][j],tests)
        target = gate.tread[0]
        e = gate.edge[0]
        # Post-hoc geometry labels identify which distant lip was still visible.
        # These coordinates never enter the gate or counterfactual eligibility.
        label = "unobserved"
        if e is not None:
            q = image_pose[3:]
            yaw = np.arctan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]**2+q[3]**2))
            estimated_world_x = image_pose[0]+e.x*np.cos(yaw)
            front = lane["course_geometry"]["geometry"]["start_x_m"]
            n = int(round((estimated_world_x-front)/lane["going_m"]))
            label = str(n+1) if 0 <= n < 4 and abs(estimated_world_x-front-n*lane["going_m"]) < .055 else "unmatched"
        for foot, check in enumerate(tests):
            signed_height_good = abs(check["height_error_m"]) < .019
            absolute_height_good = abs(check["surface_gap_m"]) < .015
            still_requested = data["action_requested_command"][j,0] > 0
            checks = dict(recent_optical=check["recent"], first_edge_crossed=check["crossed"], within_tread=check["inside"],
                          stationary=check["stationary"], departure_foot=check["departure_foot"],
                          relative_height=bool(signed_height_good), absolute_height=bool(absolute_height_good))
            passed = (still_requested and check["crossed"] and check["inside"] and check["stationary"] and signed_height_good)
            options = dict(all_tests=passed and check["recent"] and check["departure_foot"] and absolute_height_good,
                           remove_only_age=passed and check["departure_foot"] and absolute_height_good,
                           relative_height_no_absolute_z=passed,third_rim_optical_map=shadow_ok[foot],
                           registered_sole_and_observed_swing=(still_requested and shadow.consecutive[foot]>=3))
            for key, eligible in options.items():
                alt = alternatives[key]
                alt["run"][foot] = alt["run"][foot]+1 if eligible else 0
                required = 1 if key == "registered_sole_and_observed_swing" else 3
                if alt["claim"] is None and alt["run"][foot] >= required:
                    alt["claim"] = dict(tick=t,foot=("left","right")[foot],
                                        valid=bool(t >= 20 and force_ok[t-20:t,foot].all()))
            if any(begin+19 <= t <= end for begin,end in windows[foot]):
                by_side[foot].append(dict(tick=t,failed=[k for k,v in checks.items() if not v],
                    last_optical_age_s=(t-target.last_observed_tick)/500,
                    relative_height_error_m=check["height_error_m"],plane_gap_m=check["surface_gap_m"],
                    observed_lip_posthoc=label, shadow_assigned_lip=None if shadow.readback is None else shadow.readback["ordinal"],
                    shadow_plane_error_m=None if shadow.readback is None else float(shadow.readback["z"]+image_pose[2]-
                        (lane["course_geometry"]["spawn_floor_z_m"]-lane["rise_m"])), observed_edge_m=None if e is None else e.x, tracked_front_m=target.front, tracked_back_m=target.back,
                    tracked_first_plane_absolute_error_m=float(target.target_z+torso[t,2]-
                        (lane["course_geometry"]["spawn_floor_z_m"]-lane["rise_m"]))))
    records=[]
    for foot, spans in enumerate(windows):
        if not spans:
            continue
        events=by_side[foot]
        def bounds(key):
            values=[e[key] for e in events]
            return [min(values),max(values)] if values else None
        records.append(dict(foot=("left","right")[foot], support_intervals=spans, stable_50hz_decisions=len(events),
                            failed_checks=dict(Counter(item for e in events for item in e["failed"])),
                            age_range_s=bounds("last_optical_age_s"), optical_labels=dict(Counter(e["observed_lip_posthoc"] for e in events)),
                            shadow_correct_ordinal=sum(e["shadow_assigned_lip"] is not None and str(e["shadow_assigned_lip"])==e["observed_lip_posthoc"] for e in events),
                            shadow_wrong_ordinal=sum(e["shadow_assigned_lip"] is not None and str(e["shadow_assigned_lip"])!=e["observed_lip_posthoc"] for e in events),
                            first_plane_error_range_m=bounds("tracked_first_plane_absolute_error_m"),
                            earliest_qualified=events[0] if events else None,
                            fewest_failed=min(events,key=lambda e:len(e["failed"])) if events else None))
    return dict(slot=slot, rise_m=lane["rise_m"],going_m=lane["going_m"],outcome=lane["outcome"],
                full_command_replay_mismatches_2e_4=mismatches, physical_first_supports=records,
                counterfactual_tests={key:value["claim"] for key,value in alternatives.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt",type=Path); parser.add_argument("output",type=Path)
    parser.add_argument("--model",type=Path,default=Path("/workspace/stair-model"))
    args=parser.parse_args()
    p=args.receipt.resolve(); m=json.loads(p.read_text()); raw=p.parent/m["dataset"]["path"]
    if file_sha256(p)!=p.parent.name or file_sha256(raw)!=m["dataset"]["sha256"] or m["policy_mode"]!="student_mean":
        raise ValueError("Source identity changed")
    with np.load(raw) as n:
        keys=("action_slot action_episode_tick action_requested_command action_command action_observed_gravity "
              "action_observed_angular depth_slot depth_exposure_tick depth_raw_axial_m physics_slot "
              "physics_accepted_tick physics_torso_pose physics_foot_pose physics_foot_surface_load").split()
        data={k:n[k] for k in keys}
    cfg=load_config(args.model)["scene"]["camera"]
    rows=[diagnose(l,m["surface_names"].index("iic_tread_1"),data,cfg) for l in m["lanes"] if l["course"]=="down"]
    report=dict(receipt=str(p),receipt_sha256=p.parent.name,dataset_sha256=m["dataset"]["sha256"],
                checkpoint_sha256=m["checkpoint_sha256"],trials=len(rows),with_qualified_support=sum(bool(l["physical_first_supports"]) for l in rows),
                counterfactual_counts={})
    for key in rows[0]["counterfactual_tests"]:
        claims=[l["counterfactual_tests"][key] for l in rows if l["counterfactual_tests"][key] is not None]
        report["counterfactual_counts"][key]=dict(claims=len(claims),valid_same_foot=sum(c["valid"] for c in claims))
    report["lanes"]=rows
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
