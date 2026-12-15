"""Paired material Stair panel comparisons; full lanes for safety and joint survivors for angles and offsets."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

# Scope the independent raw validator to the published material success rules.
os.environ.update(G1_STAIR_MATERIAL_PHASE="1", G1_STAIR_SLIP_ESTIMATOR="material-displacement-v2")
from heading_bias import score
from simulation.isaaclab.stair_course import strict_course_report_valid
from simulation.isaaclab.stair_first_contact import first_stair_contact_mask
from simulation.isaaclab.stair_heading_trajectory_score import course_errors, support_cycles
from simulation.isaaclab.stair_slip import MATERIAL_GAIT_RULE_ID

CLASSES = ("up", "down", "continuous")
GRID = {(kind,h,g) for kind in CLASSES for h in (.05,.065,.10,.15,.20) for g in (.25,.26,.275,.29,.30)}
COUNTS = ("reached", "first_hit", "first_stable", "four_up", "four_down", "safe")
MEASURES = ("duration_s", "torso_at_1_5s_yaw_deg", "torso_at_1_5s_y_cm",
            "torso_final_yaw_deg", "torso_final_y_cm", "sway_first_1_5s_cm", "abs_roll_at_1_5s_deg",
            "first_cycle_drift_cm", "first_cycle_roll_residual_deg", "first_cycle_sway_cm")


def fingerprint(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def prepare(receipt):
    m = json.loads(receipt.read_bytes())
    if m["status"] != "recorded" or m["gait_rule_id"] != MATERIAL_GAIT_RULE_ID:
        raise ValueError("Expected strict native material panel")
    result = score(receipt)
    grid = {(r["course"],r["rise_m"],r["going_m"]) for r in result["rows"]}
    if grid != GRID or len(result["rows"]) != len(GRID):
        raise ValueError("Incomplete or repeated 75-condition grid")
    path = receipt.parent / m["dataset"]["path"]
    with np.load(path,allow_pickle=False) as raw:
        if not np.array_equal(raw["action_raw_action"], raw["action_behavior_mean"]):
            raise ValueError("Expected deterministic deployed actions")
        asa, ats = raw["action_slot"], raw["action_episode_tick"]
        start = ats == 0
        if not np.array_equal(asa[start], np.arange(75)):
            raise ValueError("Missing or shuffled initial policy observation")
        initial_input = sha256(raw["action_body_history"][start].tobytes()+raw["action_depth_history_sha256"][start].tobytes()).hexdigest()
        pslot, pose = raw["physics_slot"], raw["physics_torso_pose"]
        loads = raw["physics_foot_surface_load"][:,:,:,1].sum(axis=2)
        contact_slot, contact_ticks, sensors, surfaces, points = (raw["contact_"+key] for key in
            ("slot","accepted_tick","sensor_id","surface_id","points"))
    actual = []
    physics = []
    for r, lane in zip(result["rows"],m["lanes"],strict=True):
        sup, geo = lane["support"], lane["course_geometry"]
        if "training_contact_profile" in sup:
            raise ValueError("Training contact grace is ineligible for strict evaluation")
        local = contact_slot == lane["slot"]
        first = first_stair_contact_mask(lane, m["surface_names"], contact_ticks[local], sensors[local], surfaces[local], points[local])
        reached = bool(first.any())
        first_surfaces = {m["surface_names"][j] for j in surfaces[local][first]}
        safe = strict_course_report_valid(sup,expected_rule_id=MATERIAL_GAIT_RULE_ID)
        if safe != bool(r["safe"]) or safe != lane["success"] or safe and (
                sup["bilateral_stop_contact_s"]<1. or sup["stopped_s"]<1.
                or lane["course"]!="down" and sup["ascent_levels"]!=4 or lane["course"]!="up" and sup["descent_levels"]!=4):
            raise ValueError("Success is inconsistent with native ordered support, stop or guard evidence")
        i = lane["slot"]
        p = pose[pslot==i].astype(float)
        y = 100 * (p[:,1]-lane["lane_world_y_m"])
        w,x,q,z = p[:,3:7].T
        ang = np.arctan2(2*(w*z+x*q), w*w+x*x-q*q-z*z)
        roll = np.rad2deg(np.arctan2(2*(w*x+q*z),1-2*(x*x+q*q)))
        reset = np.array(lane["initial_state"]["torso_pose"])
        reset[1] = 100*(reset[1]-lane["lane_world_y_m"])
        _, _, _, sway = course_errors(ang, y, reset)
        cy = support_cycles(loads[pslot==i][500:],sup["support_threshold_n"]) if len(y)>500 else []
        # An onset of one dominant foot, opposite onset, then the original side at the same gait phase.
        if cy:
            a, b = cy[0][1].start+500,cy[0][1].stop+500
            drift, residual = float(y[b]-y[a]),float(roll[b]-roll[a])
            detrended = y[a:b+1]-np.linspace(y[a],y[b],b-a+1)
            cycle_sway = float(np.ptp(detrended))
        else:
            drift = residual = cycle_sway = None
        kind = r["course"]
        first_stable = bool(first_surfaces.intersection(("iic_tread_1","iic_upper_approach"))
                            and sup["descent_levels" if kind=="down" else "ascent_levels"]>=1)
        fields = {k:r[k] for k in ("slot","course","rise_m","going_m","outcome","duration_s",
                                  "torso_at_1_5s_yaw_deg","torso_at_1_5s_y_cm","torso_final_yaw_deg","torso_final_y_cm",
                                  "first_hit","safe")}
        fields.update(reached=int(reached),first_stable=int(first_stable),four_up=int(sup["ascent_levels"]==4),
                      four_down=int(sup["descent_levels"]==4), abs_roll_at_1_5s_deg=float(abs(roll[749])) if len(y)>=750 else None,
                      sway_first_1_5s_cm=float(sway[500:750].max()) if len(y)>=750 else None,
                      first_cycle_drift_cm=drift, first_cycle_roll_residual_deg=residual, first_cycle_sway_cm=cycle_sway)
        actual.append(fields)
        physics.append((np.rad2deg(ang),y))
    feature = lambda lane: {k:lane["course_geometry"].get(k) for k in (
        "geometry","collider_geometry","command_protocol","command_experiment","speed_targets_m_s","course_heading","horizon_s")}
    mcfg=m["reset_metadata"]
    identity=dict(seed=m["seed"],policy_mode=m["policy_mode"],gait=m["gait_rule_id"],dt=m["physics_dt_s"],
                  command=m["lanes"][0]["course_geometry"]["command_protocol"],
                  lane_configuration_sha256=fingerprint([feature(l) for l in m["lanes"]]),reset_profile=mcfg["profile"],
                  dynamics=mcfg["dynamics"],reset_deltas=mcfg.get("reset_deltas"))
    return dict(receipt=str(receipt),receipt_sha256=receipt.parent.name,dataset_sha256=m["dataset"]["sha256"],
                run_id=m["run_id"],checkpoint_sha256=m["checkpoint_sha256"],identity=identity,
                initial_state_sha256=fingerprint([l["initial_state"] for l in m["lanes"]]),initial_actor_input_sha256=initial_input,
                rows=actual),physics


def paired_stat(reference, candidate):
    present = [(a,b) for a,b in zip(reference,candidate,strict=True) if a is not None and b is not None]
    if not present:
        return {"n_paired":0}
    a,b=np.array(present).T
    return dict(n_paired=len(a),reference_mean=float(a.mean()),candidate_mean=float(b.mean()),
                paired_signed_delta_mean=float((b-a).mean()),reference_mean_abs=float(abs(a).mean()),
                candidate_mean_abs=float(abs(b).mean()),paired_abs_delta_mean=float((abs(b)-abs(a)).mean()),
                improved_abs=int((abs(b)<abs(a)).sum()),worsened_abs=int((abs(b)>abs(a)).sum()))


def difference(ref, sample):
    a,pa=ref; b,pb=sample
    if a["identity"]!=b["identity"]:
        raise ValueError(f"Unmatched physical grid, seed, reset or operator schedule {a['run_id']} {b['run_id']}")
    joined=[]
    for x,y,(ax,ay),(bx,by) in zip(a["rows"],b["rows"],pa,pb,strict=True):
        if any(x[k]!=y[k] for k in ("slot","course","going_m","rise_m")):
            raise ValueError("Condition identity mismatch")
        end = min(len(ax),len(bx))-1
        joined.append((dict(x,last_common_yaw_deg=float(ax[end]),last_common_y_cm=float(ay[end])),
                       dict(y,last_common_yaw_deg=float(bx[end]),last_common_y_cm=float(by[end]))))
    def summarize(rows):
        counts={}
        for field in COUNTS:
            pairs = Counter((x[field],y[field]) for x,y in rows)
            counts[field]=dict(reference=pairs[1,0]+pairs[1,1],candidate=pairs[0,1]+pairs[1,1],
                               both=pairs[1,1],reference_only=pairs[1,0],candidate_only=pairs[0,1])
        stats={field:paired_stat([x[field] for x,_ in rows],[y[field] for _,y in rows])
               for field in (*MEASURES,"last_common_yaw_deg","last_common_y_cm")}
        return dict(trials=len(rows), counts=counts, measurements=stats,
                    reference_failures=dict(Counter(x["outcome"] for x,_ in rows)),
                    candidate_failures=dict(Counter(y["outcome"] for _,y in rows)))
    all_stats=summarize(joined)
    return dict(reference=a["run_id"],candidate=b["run_id"],reference_sha256=a["checkpoint_sha256"],
                candidate_sha256=b["checkpoint_sha256"],initial_actor_input_bitwise_equal=a["initial_actor_input_sha256"]==b["initial_actor_input_sha256"],
                initial_state_bitwise_equal=a["initial_state_sha256"]==b["initial_state_sha256"],overall=all_stats,
                courses={k:summarize([(x,y) for x,y in joined if x["course"]==k]) for k in CLASSES})


def relative_changes(panels):
    """Subtract both within-run changes on the same four eligible condition measurements."""
    def group(conditions):
        result={}
        for key in (*COUNTS, *MEASURES):
            values=[[r[key] for r in rows] for rows in conditions if all(r[key] is not None for r in rows)]
            if not values:
                result[key]={"n":0}
                continue
            old, control, fresh, candidate=np.array(values).T
            signed=(candidate-fresh)-(control-old)
            absolute=(abs(candidate)-abs(fresh))-(abs(control)-abs(old))
            result[key]=dict(n=len(signed),continuation_change_mean=float((control-old).mean()),
                intervention_change_mean=float((candidate-fresh).mean()),difference_in_signed_changes=float(signed.mean()),
                difference_in_absolute_changes=float(absolute.mean()))
        return result
    conditions=list(zip(*(panels[k][0]["rows"] for k in ("parent","continuation","candidate_parent","candidate")),strict=True))
    return dict(method="Descriptive four-panel contrast on joint nonmissing geometry cells; one rerun per condition.",
                overall=group(conditions),courses={k:group([r for r in conditions if r[0]["course"]==k]) for k in CLASSES})


def frozen_repeat_inputs(control, repeat):
    """Inspect the earliest differing accepted observations/control/physics in equal-weight reruns."""
    if control["checkpoint_sha256"] != repeat["checkpoint_sha256"] or control["identity"] != repeat["identity"]:
        raise ValueError("The baseline repeat must use the same checkpoint and benchmark")
    def read(panel):
        m=json.loads(Path(panel["receipt"]).read_bytes())
        path=Path(panel["receipt"]).parent/m["dataset"]["path"]
        with np.load(path,allow_pickle=False) as raw:
            keys=("action_slot","action_episode_tick","action_body_history","action_depth_history_sha256","action_behavior_mean",
                  "action_command","physics_slot","physics_accepted_tick","physics_q","physics_torso_pose")
            return {k:raw[k] for k in keys}
    a,b=read(control),read(repeat)
    fields={"action_body_history":"action","action_depth_history_sha256":"action","action_behavior_mean":"action",
            "action_command":"action","physics_q":"physics","physics_torso_pose":"physics"}
    rows=[]
    for lane in range(75):
        ids={kind:(np.flatnonzero(a[kind+"_slot"]==lane),np.flatnonzero(b[kind+"_slot"]==lane)) for kind in ("physics","action")}
        row={"slot":lane}
        for field,kind in fields.items():
            ia,ib=ids[kind]
            n=min(len(ia),len(ib))
            ia,ib=ia[:n],ib[:n]
            tick=kind+("_episode_tick" if kind=="action" else "_accepted_tick")
            if not np.array_equal(a[tick][ia],b[tick][ib]):
                raise ValueError("Accepted clocks differ before crossing the first terminal")
            x,y=a[field][ia],b[field][ib]
            mismatch=(x!=y).reshape(n,-1).any(axis=1)
            first=np.flatnonzero(mismatch)
            row[field]=dict(first_difference_tick=int(a[tick][ia[first[0]]]) if len(first) else None,
                            first_frame_equal=bool(not mismatch[0]))
            if np.issubdtype(x.dtype,np.floating):
                row[field]["first_frame_max_abs"]=float(np.max(np.abs(x[0].astype(float)-y[0])))
        rows.append(row)
    summary={}
    for k in fields:
        first=[r[k]["first_difference_tick"] for r in rows if r[k]["first_difference_tick"] is not None]
        summary[k]=dict(initial_frame_equal=sum(r[k]["first_frame_equal"] for r in rows), overlapped_lanes=75,
                        first_divergence_by_tick=dict(sorted(Counter(first).items())), ever_different_in_common_prefix=len(first))
        if "first_frame_max_abs" in rows[0][k]:
            summary[k]["first_frame_max_abs"]=max(r[k]["first_frame_max_abs"] for r in rows)
    return dict(summary=summary,lanes=rows,
                exact_terminal_duration_equal=sum(x["duration_s"]==y["duration_s"] for x,y in zip(control["rows"],repeat["rows"],strict=True)))


def own_parent(candidate, parent):
    """Resolve the independent repeat from the new run's content-addressed evidence."""
    parent_meta=json.loads(parent.read_bytes())
    digest=parent_meta["checkpoint_sha256"]
    protocol=parent_meta["lanes"][0]["course_geometry"]["command_protocol"]
    root=candidate.resolve().parents[3]
    if protocol=="random-speed-entry-v5":
        m=json.loads((root/"curriculum-evaluations"/protocol/f"00000320-{digest}.json").read_bytes())
        return root/"partial-traces"/m["raw"]["receipt_path"]
    for folder in ("fixed-evaluation-metrics","fixed-evaluation-round1"):
        for p in (root.parent/folder/"checkpoints").glob("00000320-*.json"):
            m=json.loads(p.read_bytes())
            if m["summary"]["checkpoint_sha256"]==digest:
                return root.parent/m["receipt_path"]
    # A sealed native nominal baseline can precede its monitor ledger entry.
    for p in (root/"partial-traces"/"all-rollouts").glob("*/receipt.json"):
        m=json.loads(p.read_bytes())
        if m["checkpoint_sha256"]==digest and m["policy_mode"]=="student_mean" and m["run_id"].endswith("-primary"):
            return p
    raise FileNotFoundError("No independent frozen candidate-parent nominal panel found")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("parent",type=Path)
    parser.add_argument("candidate",type=Path)
    parser.add_argument("--continuation",type=Path)
    parser.add_argument("--candidate-parent",type=Path,help="Fresh independent 320 panel in the candidate run")
    args=parser.parse_args()
    candidate_parent=args.candidate_parent or own_parent(args.candidate,args.parent)
    panels={k:prepare(v) for k,v in (("parent",args.parent),("candidate_parent",candidate_parent),
                                     ("candidate",args.candidate),("continuation",args.continuation)) if v}
    result=dict(definitions={
        "fixed_exposure":"750 accepted ticks after reset (1.5s). Continuous metrics include only lanes observed at this time by both policies.",
        "final":"Each lane's last accepted state. last_common samples both at the earlier endpoint; safety counts use all 75 attempts.",
        "sway":"Maximum two-sided lateral residual in cm from 1s to 1.5s using the training 0.2s EMA and 0.8s decay. A monotonic drift has no opposite peak.",
        "cycle":"First alternating dominant-foot L-R-L/R-L-R cycle after 1s using >60% top load, 40ms sustained, <=0.8s half cycle. Roll residual and drift compare the two equal-phase onsets; sway is detrended peak-to-peak.",
        "direction":"World +Y is left; positive yaw is left. Signed and absolute paired means use the same eligible conditions.",
        "first_stable":"Native ordered-support tracker reached the first level without encountering a later tread first. First collision is the raw first stair encounter."},
        panels={k:v[0] for k,v in panels.items()},comparisons={"candidate_vs_parent":difference(panels["candidate_parent"],panels["candidate"]),
            "repeated_320_vs_original_320":difference(panels["parent"],panels["candidate_parent"])},
        repeated_320_first_divergence=frozen_repeat_inputs(panels["parent"][0],panels["candidate_parent"][0]))
    if "continuation" in panels:
        result["comparisons"]["candidate_vs_continuation"]=difference(panels["continuation"],panels["candidate"])
        result["comparisons"]["continuation_vs_parent"]=difference(panels["parent"],panels["continuation"])
        result["relative_changes"]=relative_changes(panels)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
