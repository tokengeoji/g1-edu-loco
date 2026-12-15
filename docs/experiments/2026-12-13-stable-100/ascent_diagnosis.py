# Author: Codex (IIC)
"""Offline height panels, striking-foot clearance and visibility of the first tread."""
import argparse
import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve1d, minimum_filter

from simulation.isaaclab.stair_entry_readiness import StereoEntry, _rotate
from simulation.isaaclab.stair_policy import load_config

HERE = Path(__file__).resolve().parent
HEIGHTS = (.05, .065, .10, .15, .20)
DIRECTIONS = ("up", "down", "continuous")
KERNEL = np.exp(-.5 * np.arange(-1, 2)**2)
KERNEL /= KERNEL.sum()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def csv_file(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def height_groups(panel, policy):
    groups = []
    for rise, course in product(HEIGHTS, DIRECTIONS):
        rows = [l for l in panel["lanes"] if l["course"] == course and l["rise"] == rise]
        assert len({l["going"] for l in rows}) == len(rows) == 5
        groups.append(dict(policy=policy, height_cm=100*rise, course=course, trials=len(rows),
                           first_collision=sum(l["first_tread"] or l["departure_lip"] for l in rows),
                           first_tread=sum(l["first_tread"] for l in rows), departure_lip=sum(l["departure_lip"] for l in rows),
                           avg_40ms=np.mean([l["legacy_levels"] for l in rows]), avg_150ms=np.mean([l["reached"] for l in rows]),
                           first_stable=sum(l["reached"]>0 for l in rows), safe=sum(l["safe"] for l in rows)))
    return groups


def sole_points(name):
    path = HERE.parent / "2026-12-12-isaac-landing-slip/fixtures/g1-sole-shapes.json"
    shapes = json.loads(path.read_text())["feet"][name]
    centers, radii = [], []
    for shape in shapes:
        a, shift, s = np.array(shape["linear"]), np.array(shape["shift"]), shape["radius_or_halfsize"]
        if shape["kind"] == "Sphere":
            centers.append(shift)
            radii.append(s*np.linalg.norm(a[0]))
        else:
            assert shape["kind"] == "Cube"
            corners = np.array(list(product((-s,s), repeat=3))) @ a + shift
            centers.extend(corners)
            radii.extend([0.] * len(corners))
    return np.array(centers), np.array(radii)


def swing(lane, poses, loads):
    hit = lane["support"]["forbidden_contact"]
    assert hit["surface"] == "iic_tread_1" and lane["outcome"] == "foot_side_collision"
    foot = ("left_ankle_roll_link","right_ankle_roll_link").index(hit["link"])
    end = hit["accepted_tick"]-1  # zero-based array index
    assert end+1 == len(poses)
    loaded, = np.nonzero(loads[:end,foot,:,1].sum(axis=-1) >= lane["support"]["support_threshold_n"])
    begin = int(loaded[-1])+1
    if begin >= end:
        raise ValueError("No pre-impact flight after loaded stance")
    points, radii = sole_points(hit["link"])
    foot_pose = poses[begin:end,foot]
    world = foot_pose[:,None,:3] + _rotate(foot_pose[:,None,3:], points)
    z = world[:,:,2]-radii
    whole_sole = z.min(axis=1)
    toe = z[:,points[:,0].argmax()]
    peak = int(np.argmax(whole_sole))
    edge_x = lane["course_geometry"]["geometry"]["start_x_m"]
    return dict(foot=hit["link"], first_flight_tick=begin+1, impact_tick=end+1,
                max_sole_z_m=float(whole_sole[peak]), max_toe_z_m=float(toe.max()),
                max_ankle_z_m=float(foot_pose[:,2].max()), sole_peak_lead_ms=2*(end-begin-peak),
                toe_front_to_edge_at_sole_peak_m=float(edge_x-(world[peak,:,0]+radii).max()),
                impact_x_m=hit["point_w"][0], impact_z_m=hit["point_w"][2],
                impact_normal_x=hit["normal_w"][0], last_preimpact_toe_z_m=float(toe[-1]),
                last_20ms_toe_delta_m=float(toe[-1]-toe[-11]) if len(toe)>10 else None)


def preprocess(raw):
    quantized = (np.rint(raw[:,18:,16:48].astype(float)/.001)*.001).astype(np.float32)
    cropped = np.nan_to_num(quantized,nan=2.5).clip(0,2.5)
    return convolve1d(convolve1d(cropped.astype(float),KERNEL,axis=1,mode="mirror"),KERNEL,axis=2,mode="mirror")/2.5


def visibility(lane, poses, frames, exposures, actual, stereo):
    # Evaluate only frames actually indexed in the Actor history. Rows run
    # top-to-bottom in the archived image; StereoEntry stores them reversed.
    pose = np.concatenate(([lane["initial_state"]["torso_pose"]],poses))[exposures]
    rays = _rotate(pose[:,None,None,3:], stereo.rays[::-1])
    origin = pose[:,:3] + _rotate(pose[:,3:],stereo.mount)
    flat = -origin[:,None,None,2]/rays[...,2]
    assert np.max(np.abs(preprocess(frames)-actual)) < 2e-6
    # Keep identical invalid pixels and the released millimetre quantization.
    counter = preprocess(np.where(np.isfinite(frames),flat,np.nan))
    dz = rays[:,18:,16:48,2]
    inferred = origin[:,None,None,2] + actual*2.5*dz
    raw_z = origin[:,None,None,2] + frames[:,18:,16:48]*dz
    clean = minimum_filter(np.isfinite(frames[:,18:,16:48]).astype('u1'),size=(1,3,3),mode="constant") == 1
    geom = lane["course_geometry"]["geometry"]
    edge, going = geom["start_x_m"], lane["going_m"]
    def mask_at(z, lo, hi):
        dist=(z-origin[:,None,None,2])/dz
        x = origin[:,None,None,0]+dist*rays[:,18:,16:48,0]
        y = origin[:,None,None,1]+dist*rays[:,18:,16:48,1]-lane["lane_world_y_m"]
        return clean & (dist>0) & (abs(y)<.25) & (x>lo) & (x<hi)
    top = mask_at(.05,edge+.025,edge+going-.025)
    approach = mask_at(0,edge-.35,edge-.025)
    signal = (counter-actual)*2.5
    def per_frame(a, mask, minimum=8):
        return np.array([np.median(v[m]) if m.sum()>=minimum else np.nan for v,m in zip(a,mask)])
    return dict(n=top.sum(axis=(1,2)), z=per_frame(inferred,top), raw_z=per_frame(raw_z,top),
                floor_z=per_frame(inferred,approach), axial=per_frame(signal,top)), (actual,counter,top)


def compare_inputs(sample, data, lane, src):
    slot=lane["slot"]
    mask_a = data["action_slot"]==slot
    ticks=data["action_episode_tick"][mask_a]
    mask_s=sample["slot"]==slot
    rows=np.searchsorted(ticks,sample["episode_tick"][mask_s])
    assert np.array_equal(ticks[rows],sample["episode_tick"][mask_s])
    match=np.ones(len(rows),bool)
    match &= (sample["body_history"][mask_s]==data["action_body_history"][mask_a][rows]).all(axis=1)
    match &= (sample["raw_action"][mask_s]==data["action_behavior_mean"][mask_a][rows]).all(axis=1)
    for i,(frame,h) in enumerate(zip(sample["depth_history"][mask_s],data["action_depth_history_sha256"][mask_a][rows])):
        match[i] &= hashlib.sha256(frame.tobytes()).digest() == h.tobytes()
    same = (src["outcome"]==lane["outcome"] and
            src["legacy_levels"] == lane["support"]["ascent_levels"]+lane["support"]["descent_levels"])
    contact = lane["support"]["forbidden_contact"] or {}
    same &= bool(src["first_tread"]) == (contact.get("surface")=="iic_tread_1")
    lip = (lane["course"]=="down" and contact.get("surface")=="iic_upper_approach" and
           abs(contact["point_w"][0]-lane["course_geometry"]["geometry"]["start_x_m"])<=.02)
    same &= bool(src["departure_lip"]) == lip
    return bool(same), int(match.sum()), len(rows)


def action_probe(net, data, act, ticks, used, observed, flat, roi):
    """Change only clean first-tread interior pixels in all eight Actor frames."""
    import torch

    moving = data["action_episode_tick"][act] >= 500
    frame_index = np.searchsorted(ticks, used[moving])
    assert np.array_equal(ticks[frame_index],used[moving])
    original = observed[frame_index]
    changed = np.where(roi,flat,observed).astype(original.dtype)[frame_index]
    body = torch.from_numpy(data["action_body_history"][act][moving])
    with torch.inference_mode():
        pred = net(body,torch.from_numpy(original)).numpy()
        alt = net(body,torch.from_numpy(changed)).numpy()
    error = np.max(np.abs(pred-data["action_behavior_mean"][act][moving]))
    assert error <= 1e-5
    rms = np.sqrt(((alt-pred)**2).mean(axis=1))
    return dict(probe_actions=len(rms), probe_native_max_abs=float(error),
                probe_median_raw_action_rms=float(np.median(rms)),probe_peak_raw_action_rms=float(rms.max()))


def read_policy(label, idx, archive, run, stereo):
    import torch
    from simulation.policy.training_prep.stair_network import StairMeanPolicy

    rec, = archive.glob("partial-traces/all-rollouts/*/receipt.json")
    meta=json.loads(rec.read_text())
    file=rec.parent/meta["dataset"]["path"]
    assert digest(rec)==rec.parent.name and digest(file)==meta["dataset"]["sha256"]
    assert meta["policy_mode"]=="student_mean" and meta["behavior_log_std"] is None and meta["physics_dt_s"]==.002
    panel_file=run/f"fixed-{idx:06}.json"
    panel=json.loads(panel_file.read_text())
    assert meta["checkpoint_sha256"]==digest(Path(meta["checkpoint_path"]))
    torch.set_num_threads(1)
    net = StairMeanPolicy().eval()
    net.load_state_dict(torch.load(meta["checkpoint_path"],weights_only=True,map_location="cpu")["mean_policy"],strict=True)
    if label!="public":
        assert meta["checkpoint_sha256"]==panel["checkpoint_sha256"]
        assert json.loads((archive/'result.json').read_text())["optimizer_steps"]==0
    sample_file=run/f"fixed-inputs-{idx:06}.npz"
    assert panel["policy_inputs_sha256"]==digest(sample_file)
    with np.load(sample_file) as f:
        sample={k:f[k] for k in f.files}
    keys=("physics_slot","physics_accepted_tick","physics_torso_pose","physics_foot_pose","physics_foot_surface_load",
          "action_slot","action_episode_tick","action_body_history","action_behavior_mean","action_depth_history_sha256",
          "action_depth_history_frame_ticks","depth_slot","depth_exposure_tick","depth_processed","depth_raw_axial_m")
    with np.load(file) as f:
        data={k:f[k] for k in keys}
    diagnostics, matches, visible_frames=[],[],[]
    image=None
    for l,src in zip(meta["lanes"],panel["lanes"],strict=True):
        assert (l["course"],l["rise_m"],l["going_m"])==(src["course"],src["rise"],src["going"])
        o,matched,n=compare_inputs(sample,data,l,src)
        ph=data["physics_slot"]==l["slot"]
        torso=data["physics_torso_pose"][ph].astype(float)
        w,x,y,z=torso[:,3:].T
        y_error=abs(np.abs(torso[:,1]-l["lane_world_y_m"]).mean()-src["lateral_mae_m"])
        yaw_error=abs(np.degrees(abs(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))).mean()-src["yaw_mae_deg"])
        matches.append(dict(slot=l["slot"],outcome_count_collision_match=o,matched=matched,total=n,
                            lateral_mae_diff_m=y_error,yaw_mae_diff_deg=yaw_error))
        if not o or matched!=n or y_error>1e-5 or yaw_error>1e-4:
            raise ValueError(f"Replay mismatch for {label} lane {l['slot']}: {matches[-1]}")
        if (l["course"],l["rise_m"])!=("up",.05): continue
        slot=l["slot"]
        assert np.array_equal(data["physics_accepted_tick"][ph],np.arange(1,l["accepted_ticks"]+1))
        k=swing(l,data["physics_foot_pose"][ph],data["physics_foot_surface_load"][ph])
        act=data["action_slot"]==slot
        clk=data["action_episode_tick"][act]
        used=data["action_depth_history_frame_ticks"][act]
        sel=(data["depth_slot"]==slot) & np.isin(data["depth_exposure_tick"],np.unique(used))
        ticks=data["depth_exposure_tick"][sel]
        v,imgs=visibility(l,data["physics_torso_pose"][ph],data["depth_raw_axial_m"][sel],ticks,data["depth_processed"][sel],stereo)
        probe=action_probe(net,data,act,ticks,used,*imgs)
        for j,t in enumerate(ticks):
            visible_frames.append(dict(policy=label,slot=slot,going=l["going_m"],exposure_tick=t,interior_pixels=v["n"][j],
                                       **{key:float(v[key][j]) if np.isfinite(v[key][j]) else None for key in ("z","raw_z","axial","floor_z")}))
        at_start=np.flatnonzero(ticks==0).item()
        final=np.searchsorted(ticks,used[-1])
        assert np.array_equal(ticks[final],used[-1])
        usable=(v["n"]>=8)
        moving=(ticks>=500) & usable
        early=usable & (ticks < k["first_flight_tick"])
        valid_t=np.flatnonzero(usable)
        def median_or_none(a):
            a=a[np.isfinite(a)]
            return float(np.median(a)) if len(a) else None
        diagnostics.append(dict(policy=label,slot=slot,going_m=l["going_m"],**k,**probe,recorded_samples_matched=matched,
                                recorded_samples=n,first_depth_z_m=float(v["z"][at_start]),first_depth_pixels=int(v["n"][at_start]),
                                preflight_usable_exposures=int(early.sum()),moving_usable_exposures=int(moving.sum()),
                                moving_z_m=median_or_none(v["z"][moving]),moving_raw_z_m=median_or_none(v["raw_z"][moving]),
                                moving_flat_control_z_m=median_or_none(v["floor_z"][moving]),moving_vs_flat_axial_m=median_or_none(v["axial"][moving]),
                                last_usable_lead_ms=2*(k['impact_tick']-int(ticks[valid_t[-1]])) if len(valid_t) else None,
                                last_action_tick=int(clk[-1]),last_action_usable_history=int(usable[final].sum()),
                                last_action_newest_usable=bool(usable[final[-1]])))
        if slot==0:
            j=at_start
            image=tuple(arr[j] for arr in imgs)
    return height_groups(panel,label), diagnostics, visible_frames, dict(policy=label,archive_sha256=digest(file),receipt_sha256=rec.parent.name,
          fixed_sha256=digest(panel_file),sample_sha256=digest(sample_file),checkpoint_sha256=meta["checkpoint_sha256"],
          matches=matches), image


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=Path("/workspace/runs/g1-stable-step-100"))
    p.add_argument("--public",type=Path,default=Path("/workspace/runs/g1-stable-step-phase1/public"))
    p.add_argument("--replays",type=Path,default=Path("/workspace/runs/g1-stable-step-5cm-diagnosis"))
    p.add_argument("--policies",nargs="+",default=["public","ppo50","ppo100"])
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    stereo=StereoEntry(load_config("/workspace/stair-model")["scene"]["camera"])
    panels,diagnostics,frames,sources=[],[],[],[]
    args.out.mkdir(parents=True,exist_ok=True)
    for name in args.policies:
        public=name=="public"
        g,d,f,s,img=read_policy(name,1 if public else int(name[3:]),args.public if public else args.replays/name,args.run,stereo)
        panels.extend(g);diagnostics.extend(d);frames.extend(f);sources.append(s)
        if public:
            import matplotlib.pyplot as plt
            actual,flat,roi=img
            fig,axes=plt.subplots(1,3,figsize=(11.5,3),layout="constrained")
            delta=np.ma.masked_where(~roi,100*(flat-actual)*2.5)
            for ax,values,title,limits,units in zip(axes,(actual,flat,delta),
                    ("Recorded actor image","Flat-plane reference","Difference on first tread"),((0,1),(0,1),(-8,8)),
                    ("normalized depth","normalized depth","axial difference (cm)")):
                im=ax.imshow(values,interpolation="nearest",vmin=limits[0],vmax=limits[1],cmap="coolwarm" if ax==axes[-1] else "viridis")
                ax.set_facecolor("#d9d9d9")
                ax.contour(roi,levels=[.5],colors="white",linewidths=.9)
                ax.set_title(title);ax.set_xticks([]);ax.set_yticks([])
                fig.colorbar(im,ax=ax,shrink=.78,label=units)
            fig.suptitle("5 cm ascent at reset | white outline: first-tread interior used in the comparison")
            fig.savefig(args.out/"first-tread-depth.png",dpi=150)
            plt.close(fig)
    for name,rows in (("height-panel",panels),("swing-depth",diagnostics),("depth-exposures",frames)):
        csv_file(args.out/(name+".csv"),rows)
    (args.out/"source-checks.json").write_text(json.dumps(sources,indent=2)+"\n")


if __name__=="__main__":
    main()
