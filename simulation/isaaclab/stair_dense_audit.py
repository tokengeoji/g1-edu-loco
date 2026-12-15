# Author: Codex (IIC)
"""Rescore only physically accepted rows from sealed Isaac episodes, with unchanged outcomes."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from simulation.isaaclab.stair_course import Course
from simulation.isaaclab.stair_dense_signals import CLEARANCE, SPEED, SPEC, DenseSignal, body_heading_velocity, edge_table, sole_spheres
from simulation.isaaclab.stair_first_contact import classify_first_contact


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def score(receipt, shape_file):
    meta = json.loads(receipt.read_text())
    assert digest(receipt) == receipt.parent.name
    raw = receipt.with_name("episodes.npz")
    assert digest(raw) == meta["dataset"]["sha256"]
    shapes = json.loads(shape_file.read_text())["feet"]
    spheres = sole_spheres([
        [(np.asarray(s["linear"]),np.asarray(s["shift"]),s["radius_or_halfsize"],s["kind"] == "Sphere") for s in foot]
        for foot in shapes.values()])
    with np.load(raw) as data:
        def arrays(prefix, fields):
            return {f:data[prefix+"_"+f] for f in fields.split()}
        action=arrays("action","slot episode_tick accepted_tick command requested_command")
        phys=arrays("physics","slot accepted_tick action_tick foot_pose torso_pose torso_vel foot_surface_load")
        contact=arrays("contact","slot accepted_tick sensor_id surface_id points")
    per_lane=[]
    for lane in meta["lanes"]:
        slot=lane["slot"]
        a={k:v[action["slot"] == slot] for k,v in action.items()}
        p={k:v[phys["slot"] == slot] for k,v in phys.items()}
        c={k:v[contact["slot"] == slot] for k,v in contact.items()}
        g=lane["course_geometry"]["geometry"]
        course=Course(lane["course"],lane["rise_m"],going_m=lane["going_m"],steps=g["step_count"],approach_m=g["start_x_m"])
        assert all(abs(value-course.truth[key])<1e-6 for key,value in g.items() if isinstance(value,(int,float)))
        n=len(p["accepted_tick"])
        assert np.array_equal(np.arange(1,n+1),p["accepted_tick"])
        indices=np.searchsorted(a["episode_tick"],p["action_tick"])
        assert np.array_equal(a["episode_tick"][indices],p["action_tick"])
        cmd=a["command"][indices]
        before=np.concatenate((np.asarray(lane["initial_state"]["foot_pose"])[None],p["foot_pose"][:-1]))
        load=p["foot_surface_load"][...,1].sum(axis=2)
        inputs=(before,p["foot_pose"],load,np.full(n,lane["support"]["support_threshold_n"]),body_heading_velocity(p["torso_pose"][:,3:],p["torso_vel"]),cmd)
        dense=DenseSignal(CLEARANCE,edge_table([course]),spheres)
        edge=dense.costs(*inputs)
        speed=DenseSignal(SPEED).costs(*inputs)
        # Compare batched archive scoring to single physical-row calls from the stepping path.
        rng=np.random.default_rng(slot+27)
        selected=np.unique(np.r_[rng.integers(0,n,8),np.flatnonzero(edge<0)[:4],np.flatnonzero(speed<0)[:4]])
        for i in selected:
            sliced=[v[i:i+1] for v in inputs]
            np.testing.assert_allclose(dense.costs(*sliced),edge[i:i+1],atol=1e-10,rtol=0)
            np.testing.assert_allclose(DenseSignal(SPEED).costs(*sliced),speed[i:i+1],atol=1e-10,rtol=0)
        assert edge.max()<=0 and speed.max()<=0
        first=classify_first_contact(lane,meta["surface_names"],meta["terrain_sensor_links"],
                                     c["accepted_tick"],c["sensor_id"],c["surface_id"],c["points"])
        first_tick=first["first_stair_contact_tick"]
        moving=(cmd[:,0]>0)
        holding=(a["requested_command"][indices,0]>0) & ~moving
        nonzero=np.flatnonzero(edge < 0)
        pre=nonzero if first_tick is None else nonzero[nonzero+1<first_tick]
        per_lane.append(dict(slot=slot,kind=lane["course"],rise=lane["rise_m"],going=lane["going_m"],
            outcome=lane["outcome"],success=lane["outcome"] == "complete",accepted_ticks=n,actions=len(a["episode_tick"]),
            clearance_nonzero_ticks=len(nonzero),clearance_cost=float(edge.sum()),speed_cost=float(speed.sum()),
            first_stair_tick=first_tick,first_contact_collision=first["collision_on_first_stair_contact"],
            nonzero_clearance_before_first_contact_ticks=len(pre),first_clearance_tick=int(nonzero[0]+1) if len(nonzero) else None,
            forward_ticks=int(sum(moving)),readiness_hold_ticks=int(sum(holding)),
            clearance_cost_when_held=float(edge[holding].sum()),speed_cost_when_held=float(speed[holding].sum()),
            checked_single_row_calls=len(selected)))
    hits=[r for r in per_lane if r["first_contact_collision"]]
    return dict(archive=str(raw),dataset_sha256=meta["dataset"]["sha256"],receipt_sha256=digest(receipt),
                original_run=meta["run_id"],checkpoint_sha256=meta["checkpoint_sha256"],seed=meta["seed"],
                sole_shapes=str(shape_file),sole_sha256=digest(shape_file),versions=SPEC,lanes=per_lane,
                summary=dict(episodes=len(per_lane),accepted_ticks=sum(r["accepted_ticks"] for r in per_lane),
                    actions=sum(r["actions"] for r in per_lane),clearance_cost=sum(r["clearance_cost"] for r in per_lane),
                    speed_cost=sum(r["speed_cost"] for r in per_lane),clearance_episodes=sum(r["clearance_cost"]<0 for r in per_lane),
                    clearance_ticks=sum(r["clearance_nonzero_ticks"] for r in per_lane),first_contact_collisions=len(hits),
                    positive_before_first_collision=sum(r["nonzero_clearance_before_first_contact_ticks"]>0 for r in hits),
                    observed_safe=sum(r["success"] for r in per_lane),checks=sum(r["checked_single_row_calls"] for r in per_lane),
                    held_ticks=sum(r["readiness_hold_ticks"] for r in per_lane),
                    held_clearance_cost=sum(r["clearance_cost_when_held"] for r in per_lane),
                    held_speed_cost=sum(r["speed_cost_when_held"] for r in per_lane)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt",type=Path)
    parser.add_argument("shapes",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=score(args.receipt,args.shapes)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result["summary"]))
