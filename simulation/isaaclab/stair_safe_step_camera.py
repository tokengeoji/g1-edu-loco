# Author: Codex (IIC)
"""Compare stereo range samples with intersections of the assigned physical course boxes."""
import argparse
import json
from pathlib import Path
from hashlib import file_digest

import numpy as np

from simulation.isaaclab.stair_lane_layout import recorded_lane_y
from simulation.isaaclab.stair_policy import load_config, OBS_TERMS, OBS_WIDTHS
from simulation.isaaclab.stair_safe_step_archive import recorded_course, recorded_episode, rotate


def intersect(origin,rays,lo,hi):
    with np.errstate(divide="ignore",invalid="ignore"):
        t0=(lo-origin)/rays
        t1=(hi-origin)/rays
    entry=np.minimum(t0,t1).max(axis=-1)
    exit=np.maximum(t0,t1).min(axis=-1)
    return np.where((exit>=entry)&(entry>0.),entry,np.inf)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt",type=Path); p.add_argument("output",type=Path)
    p.add_argument("--checkpoint",type=Path,required=True)
    args=p.parse_args()
    m,dataset_path,receipt_sha=recorded_episode(args.receipt)
    n=np.load(dataset_path)
    cfg=load_config(Path("/workspace/stair-model"))["scene"]["camera"]; intr=cfg["pattern_cfg"]
    off=np.array(cfg["offset"]["pos"]); rot=np.array(cfg["offset"]["rot"]); rot/=np.linalg.norm(rot)
    hu=intr["horizontal_aperture"] / (2*intr["focal_length"])
    hv=intr["vertical_aperture"] / (2*intr["focal_length"])
    yy,xx=np.indices((36,64))
    rays=np.stack((np.ones_like(xx),-(2*(xx+.5)/64-1)*hu,-(2*(yy+.5)/36-1)*hv),axis=-1)
    slots,ticks,values=[n[k] for k in ("depth_slot","depth_exposure_tick","depth_raw_axial_m")]
    ps,pt,torso=[n[k] for k in ("physics_slot","physics_accepted_tick","physics_torso_pose")]
    records=[]; gaps=[]; max_dy=0.; examples={}
    for lane in m["lanes"]:
        i=lane["slot"]; my=recorded_lane_y(lane)
        c=recorded_course(lane)
        floor=dict(name="iic_floor",pos=[1.5,0.,c.truth["ground_z_m"]-.25],size=[4.,3.9,.25])
        boxes=[floor,*c.boxes]
        for kind,tgoal in [("reset",0),("pre_first_step",min(900,lane["accepted_ticks"]-1))]:
            idx=np.flatnonzero((slots==i)&(ticks<=tgoal))[-1]
            t=ticks[idx]
            state=np.array(lane["initial_state"]["torso_pose"]) if t==0 else torso[(ps==i)&(pt==t)][0]
            origin=state[:3]+rotate(state[3:],off)
            world=rotate(state[3:],rotate(rot,rays))
            depths=[]
            for b in boxes:
                ctr=np.array(b["pos"])+[0,my,0]; rad=np.array(b["size"])
                depths.append(intersect(origin,world,ctr-rad,ctr+rad))
            depths=np.array(depths); which=depths.argmin(axis=0); predicted=depths.min(axis=0)
            actual=values[idx]; valid=np.isfinite(actual)&(actual>0)
            point=origin+actual[...,None]*world
            lateral=abs(point[...,1]-my)
            max_dy=max(max_dy,lateral[valid].max(initial=0))
            terrain_idx=[j for j,b in enumerate(boxes) if b["name"] in (*c.up_treads,*c.down_treads)]
            mask=valid&np.isfinite(predicted)&np.isin(which,terrain_idx)
            error=abs(actual[mask]-predicted[mask]); gaps.extend(error.tolist())
            candidates=np.argwhere(mask & (abs(actual-predicted)<.002))
            example=None
            if len(candidates):
                r,col=candidates[len(candidates)//2]; box=boxes[which[r,col]]
                example=dict(row=int(r),column=int(col),surface=box["name"],rendered_m=float(actual[r,col]),
                    predicted_m=float(predicted[r,col]),reconstructed_point_w=point[r,col].tolist())
            records.append(dict(slot=i,course=c.kind,rise_m=c.rise_m,going_m=c.going_m,kind=kind,
                 first_edge_x_m=c.truth["start_x_m"],
                 exposure_tick=int(t),count=int(mask.sum()),within_1cm_count=int((error<.01).sum()),
                 median_error_m=float(np.median(error)) if len(error) else None,
                 max_abs_valid_y_minus_lane_m=float(lateral[valid].max(initial=0)),example=example))
    cmd=n["action_command"]; actions=n["action_body_history"]; z=n["depth_processed"]
    result=dict(run_id=m["run_id"],source_receipt_sha256=receipt_sha, dataset_sha256=m["dataset"]["sha256"],
        ray_basis="left stereo eye at measured torso pose and official optical extrinsics; intersections with assigned enabled course cuboids",
        frames=len(records),valid_samples_expected_stair=int(len(gaps)),within_1cm=int(sum(v<.01 for v in gaps)),
        q50_abs_depth_error_m=float(np.median(gaps)),q95_abs_depth_error_m=float(np.quantile(gaps,.95)),
        max_abs_valid_y_minus_lane_m=max_dy,lane_spacing_m=8.,nearest_neighbor_floor_edge_from_lane_m=4.1,
        actor=dict(body_terms=OBS_TERMS,per_frame_term_widths=OBS_WIDTHS,packed_body_width=actions.shape[-1],
                   policy_depth_frame_shape=list(z.shape[1:]),unique_commands=np.unique(cmd,axis=0).tolist(),
                   normalized_depth_bounds=[float(z.min()),float(z.max())]),records=records)
    import torch
    from simulation.isaaclab.stair_episode_archive import restore_depth_history
    from simulation.policy.training_prep.stair_network import StairMeanPolicy
    with args.checkpoint.open("rb") as f:
        if file_digest(f,"sha256").hexdigest()!=m["checkpoint_sha256"]:
            raise ValueError("Actor checkpoint differs from archive")
        f.seek(0)
        weights=torch.load(f,map_location="cpu",weights_only=True)
    torch.set_num_threads(1)
    actor=StairMeanPolicy().eval().requires_grad_(False); actor.load_state_dict(weights["mean_policy"])
    akeys=("episode_tick","depth_history_frame_ids","depth_history_frame_ticks","depth_history_sha256")
    ac={k:n["action_"+k] for k in akeys}
    fr={k:n[k] for k in ("depth_frame_id","depth_exposure_tick","depth_processed")}
    aslots=n["action_slot"]; expected=n["action_behavior_mean"]
    chosen=[]; depth=[]
    for slot in range(len(m["lanes"])):
        ids=np.flatnonzero(aslots==slot); indices=ids[[0,len(ids)//2,-1]]
        these=restore_depth_history({k:v[indices] for k,v in ac.items()},{k:v[slots==slot] for k,v in fr.items()})
        chosen.extend(indices); depth.extend(these)
    with torch.no_grad():
        restored=actor(torch.from_numpy(actions[chosen]),torch.from_numpy(np.array(depth))).numpy()
    diff=np.abs(restored-expected[chosen]); result["actor"].update(replayed_decisions=len(chosen),
        exact_depth_history_hashes_verified=len(depth),max_absolute_action_mean_error=float(diff.max()),
        rms_action_mean_error=float(np.sqrt((diff**2).mean())))
    if diff.max() > 1e-4:
        raise ValueError("Restored released observations did not reproduce the recorded actor mean")
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print({k:v for k,v in result.items() if k!="records"},flush=True)


if __name__=="__main__":
    main()
