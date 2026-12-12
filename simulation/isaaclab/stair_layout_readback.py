# Author: Codex (IIC)
"""Native regression for torso yaw and translation readback in a real 75-lane scene."""
import argparse
import json
from pathlib import Path
from random import Random
import traceback

import numpy as np


def check(output):
    from simulation.isaaclab.stair_course import geometry_batch
    from simulation.isaaclab.stair_lane_layout import lane_layout, lane_center_y, lane_elevation
    from simulation.isaaclab.stair_policy import load_config
    from simulation.isaaclab.stair_smoke import USD
    from simulation.isaaclab.stair_vector_env import StairVectorEnv
    from simulation.isaaclab.stair_safe_step_eval import trial_grid
    mode = lane_layout()
    if mode not in ("centered", "compact-yz-v1"):
        raise ValueError("Select a centered or compact physical layout")
    courses = geometry_batch(75)
    env = StairVectorEnv(courses,load_config(Path("/workspace/stair-model")),USD,"cuda:0")
    requested = []
    for row in trial_grid("nominal1"):
        rng = Random(row["pair_id"])
        requested.append(dict(x_m=rng.choice((-.08,.08)),y_m=0.,yaw_rad=rng.choice((-.008,.008))))
    state = env.reset(reset_deltas=requested)
    observed = state["torso_pose"].detach().cpu().numpy().astype(float)
    base = np.asarray(env.reset_metadata["baseline_torso_xy_yaw"])
    w,x,y,z = observed[:,3:].T
    yaw = np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    measured = np.column_stack((observed[:,:2]-base[:,:2], (yaw-base[:,2]+np.pi)%(2*np.pi)-np.pi))
    target=np.asarray([[r[k] for k in ("x_m","y_m","yaw_rad")] for r in requested])
    residual=np.abs(measured-target)
    centers=np.array([course.collider_geometry["lane_world_y_m"] for course in courses])
    planned=np.array([lane_center_y(i,mode) for i in range(len(courses))])
    elevations=np.array([course.collider_geometry.get("lane_world_z_m",0.) for course in courses])
    coordinates = list(zip(centers, elevations))
    distinct = len(set(coordinates)) == len(courses)
    correctly_placed = np.array_equal(elevations,[lane_elevation(i,mode) for i in range(len(courses))])
    if not (distinct and correctly_placed and np.isfinite(residual).all() and residual.max()<=5e-5 and np.array_equal(centers,planned)
            and np.max(abs(base[:,1]-centers))<=5e-5 and np.all(np.diff(np.unique(centers))==8.)):
        raise ValueError("Live reset or terrain layout differs from its registered physical coordinates")
    doc=dict(layout=mode,all_accepted=True,physical_lanes=75,existing_max_readback_error=5e-5,
             max_abs_x_y_yaw_errors=residual.max(axis=0).tolist(),old_failure_slot=64,
             lanes=[dict(slot=i,physical_terrain_center_y_m=y,physical_terrain_elevation_m=float(elevations[i]),baseline=base[i].tolist(),
                         requested=r,measured=measured[i].tolist(),absolute_error=residual[i].tolist())
                    for i,(y,r) in enumerate(zip(centers,requested))])
    output.write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n")
    print("CENTERED_RESET_COMPLETE",doc["max_abs_x_y_yaw_errors"],flush=True)


def check_mirrors(output):
    from copy import copy
    from simulation.isaaclab.stair_course import Course
    from simulation.isaaclab.stair_env import spawn_course
    from simulation.isaaclab.stair_generalization import StressCourse, physical_receipt
    from simulation.isaaclab.stair_lane_layout import lane_layout, lane_elevation, render_offsets
    from simulation.isaaclab.stair_policy import load_config
    from simulation.isaaclab.stair_smoke import USD
    from simulation.isaaclab.stair_vector_depth import VectorStairDepth
    from simulation.isaaclab.stair_vector_env import StairVectorEnv
    from simulation.isaaclab.stair_safe_step_camera import intersect
    from simulation.isaaclab.stair_safe_step_archive import rotate
    from simulation.isaaclab.stair_vision_probe import arr

    if lane_layout() not in ("centered", "compact-yz-v1"):
        raise ValueError("Select centered physical lane coordinates")
    kinds = ("up", "down", "continuous")
    physical = [StressCourse(dict(course=kind,factor="low_friction",seed="fixture"),True) for kind in kinds]
    env = StairVectorEnv(physical,load_config(Path("/workspace/stair-model")),USD,"cuda:0",
                         camera_factory=lambda cfg,n,dev: VectorStairDepth(n,cfg,dev))
    wrong = [Course(kind,.15,going_m=.275,approach_m=1.10) for kind in kinds]
    centers = [env.lanes]
    for j, courses in enumerate((physical,wrong),1):
        centers.append([spawn_course(j*len(courses)+i,copy(c))[0] for i,c in enumerate(courses)])
    receipts=[physical_receipt(env,i,c) for i,c in enumerate(physical)]
    env.reset()
    views,records=[],[]
    for j,(label, y, courses) in enumerate(zip(("actual","same_geometry","wrong_distance"),centers,(physical,physical,wrong))):
        pose=env.state["torso_pose"].clone()
        pose[:,1:3]+=render_offsets(env.lanes_t,len(courses),j,y)
        axial, meta=env.camera.read(env.sim,pose)
        z=arr(axial); k=arr(meta["dense_intrinsics"]); eye=arr(meta["scene_pose_readback_w"][:,0])
        rr,cc=map(arr,(env.camera.row,env.camera.col))
        views.append(z.copy())
        for i,c in enumerate(courses):
            u=(cc+.5-k[i,0,2])/k[i,0,0]; v=(rr+.5-k[i,1,2])/k[i,1,1]
            rays=rotate(eye[i,3:],np.stack((np.ones_like(u),-u,-v),axis=-1))
            depths=[]
            for box in c.boxes:
                center=np.array(box["pos"])+[0.,y[i],lane_elevation(j*len(courses)+i,lane_layout())]
                half=np.array(box["size"])
                depths.append(intersect(eye[i,:3],rays,center-half,center+half))
            depths=np.array(depths)
            expected=depths.min(axis=0); hits=depths.argmin(axis=0)
            flight=[j for j,b in enumerate(c.boxes) if b["name"] in (*c.up_treads,*c.down_treads)]
            mask=np.isfinite(z[i]) & np.isfinite(expected) & np.isin(hits,flight)
            err=np.abs(expected[mask]-z[i,mask])
            lateral=np.abs((eye[i,1]+z[i]*rays[...,1])-y[i])
            if not len(err) or np.mean(err<.01)<.95 or np.nanmax(lateral)>=4.1:
                raise ValueError(f"Optical isolation or physical silhouette mismatch on {label} lane {i}")
            records.append(dict(view=label,slot=i,kind=c.kind,course_center_y_m=float(y[i]),
                measured_left_eye_y_m=float(eye[i,1]),expected_stair_pixels=len(err),within_1cm=int((err<.01).sum()),
                maximum_valid_point_y_from_current_view_center_m=float(np.nanmax(lateral)),
                static_friction=receipts[i]["surfaces"][physical[i].approach_name]["static_friction"]))
    a,b,c=views
    effect=[]
    for i in range(len(kinds)):
        valid=np.isfinite(b[i])&np.isfinite(c[i])
        changed=int((np.abs(b[i,valid]-c[i,valid])>.01).sum())
        if changed<1:
            raise ValueError("Opposite-distance camera view was unchanged")
        effect.append(changed)
    output.write_text(json.dumps(dict(records=records,wrong_geometry_changed_stereo_pixels_over_1cm=effect),
                                 indent=2,allow_nan=False)+"\n")
    print("CENTERED_MIRRORS_COMPLETE",effect,flush=True)


def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--render-probe",action="store_true")
    args=p.parse_args()
    app=AppLauncher(headless=True,enable_cameras=True,device="cuda:0").app
    try:
        (check_mirrors if args.render_probe else check)(args.output)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close(wait_for_replicator=False,skip_cleanup=True)


if __name__=="__main__":
    main()
