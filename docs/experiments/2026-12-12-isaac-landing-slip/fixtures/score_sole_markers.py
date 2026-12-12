# Author: Codex (IIC)
"""Independent virtual-paint measurement for the original G1 slip events."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

def read(path):
    return json.loads(path.read_text())

def digest(path):
    with path.open("rb") as src:return file_digest(src,"sha256").hexdigest()

def normalized_sphere(count):
    i=np.arange(count)
    z=1.-2.*(i+.5)/count
    theta=i*np.pi*(3.-np.sqrt(5.))
    radius=np.sqrt(1.-z**2)
    return np.c_[radius*np.cos(theta),radius*np.sin(theta),z]

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("study",type=Path);args=ap.parse_args()
    root=args.study;spec=read(root/"g1-sole-shapes.json")
    cloud=normalized_sphere(3072)
    cube_corners=np.array([[x,y,z] for x in (-1.,1.) for y in (-1.,1.) for z in (-1.,1.)])
    marks={}
    for foot,shapes in spec["feet"].items():
        tags=[];points=[]
        for s in shapes:
            cloud0=cloud if s["kind"]=="Sphere" else cube_corners
            m=s["radius_or_halfsize"]*cloud0@np.array(s["linear"])+np.array(s["shift"])
            points.append(m);tags.append([s["path"].split("/collisions/")[-1]+":"+str(i) for i in range(len(m))])
        marks[foot]=(points,tags)
    output=[];allrows=[]
    for src in sorted((root/"cases").glob("*.json")):
        v=read(src);slot=v["slot"];foot=v["foot"];number=v["rollout"];pts,tags=marks[foot+"_ankle_roll_link"]
        ep=root/"replay-inputs"/(src.stem+".json");cached=root/"replay-inputs"/(src.stem+".npz");meta=read(ep)
        assert digest(cached)==meta["cache_sha256"] and v["receipt_sha256"]==meta["receipt_sha256"]
        assert digest(Path(v["receipt"]))==v["receipt_sha256"]
        lane=read(Path(v["receipt"]))["lanes"][slot];gt=v["geometry"];g=lane["lane_world_y_m"]
        fidx=("left","right").index(foot)
        with np.load(cached,allow_pickle=False) as a:
            pose=np.concatenate([np.array(lane["initial_state"]["foot_pose"])[None],a["physics_foot_pose"]])[:,fidx]
        sample=pose[:,3:];rot=Rotation.from_quat(sample[:,[1,2,3,0]]).as_matrix()
        metrics=[];start=v["burst_from_tick"]
        end=start+v["burst_ticks"]-1
        for rec in v["timeline"]:
            t=rec["tick"]
            if not start<=t<=end:continue
            assert rec["load_n"]>=v["threshold_n"] and len(rec["surfaces"])==1
            surface,=rec["surfaces"]
            if surface=="iic_approach":xmin,xmax,h=gt["approach_start_x_m"],gt["start_x_m"],0.
            elif surface=="iic_tread_1":xmin,xmax,h=gt["start_x_m"],gt["start_x_m"]+gt["going_m"],gt["riser_height_m"]
            else: raise ValueError(surface)
            center=.5*(pose[t-1,:3]+pose[t,:3]);avg=.5*(rot[t]+rot[t-1])
            # Retain the lowest marked point on each native shape actually above this tread.
            choices=[]
            for point,tag in zip(pts,tags):
                world=point@avg.T+center
                inside=(world[:,0]>=xmin)&(world[:,0]<=xmax)&(np.abs(world[:,1]-g)<=gt["width_m"]/2)
                ids=np.flatnonzero(inside)
                if not len(ids): continue
                ident=ids[world[ids,2].argmin()]
                dxy=(pose[t,:3]-pose[t-1,:3]+point[ident]@(rot[t]-rot[t-1]).T)[:2]
                choices.append((world[ident,2],1000*np.linalg.norm(dxy),tag[ident],world[ident,0],world[ident,1]))
            low=min(p[0] for p in choices);selected=[p for p in choices if p[0]<=low+.001]
            metrics.append([q*1. for q in (min(p[1] for p in selected),selected[0][1],max(p[1] for p in selected))])
            allrows.append(dict(rollout=number,tick=t,foot=foot,surface=surface,load_n=rec["load_n"],
                              min_mark_z_minus_surface_m=low-h,selected_markers=[dict(id=p[2],x_m=p[3],y_m=p[4],z_m=p[0],distance_mm=p[1]) for p in selected]))
        assert len(metrics)==v["burst_ticks"]
        bounds=np.sum(metrics,axis=0)
        measured=v["burst_window_distance_mm"]
        output.append(dict(rollout=number,foot=foot,ticks=[start,end],marker_path_range_mm=[bounds[0],bounds[2]],
                        solver_point_displacement_mm=measured["displacement"],prior_twist_mm=measured["old"],post_twist_mm=measured["post"],
                        marker_threshold="all_over" if bounds[0]>9 else "all_under" if bounds[2]<=9 else "straddles",
                        cache_sha256=meta["cache_sha256"],source_receipt_sha256=v["receipt_sha256"]))
    from collections import Counter
    verdicts=Counter(row["marker_threshold"] for row in output);comp={}
    for method in ("solver_point_displacement_mm","prior_twist_mm","post_twist_mm"):
        c=Counter()
        for row in output:
            marker=row["marker_threshold"]
            if marker=="straddles":c["unclassified"]+=1;continue
            truth=marker=="all_over";measure=row[method]>9
            c[("tp" if truth else "fp") if measure else ("fn" if truth else "tn")]+=1
        comp[method]=c
    report=dict(method="Pinned Unitree sole USD collider geometry; each of five native 5mm spheres marked at 3072 permanent Fibonacci-distributed surface points, native box at its 8 corners. For each loaded 2ms interval, take lowest marker per shape geometrically over the named top of the static tread. All candidates within 1mm height of the lowest retained. Follow the SAME permanent marker at both ends of the tick. Bounds sum minimum/maximum individual marker travel across accepted intervals. Load determines step inclusion; reference does not use solver point coordinates or velocities. Fixed original burst window vs unchanged 9mm distance feature only.",limits="Possible PhysX speculative contacts and load sharing across marks; interval does not claim the exact force-weighted contact centroid or full-course counterfactual.",source="g1-sole-shapes.json",ticks=len(allrows),cases=len(output),threshold_cases=verdicts,confusion_vs_unambiguous_marker_ranges=comp,rows=output)
    (root/"g1-marker-check.json").write_text(json.dumps(report,indent=2)+"\n")
    (root/"g1-marker-ticks.json").write_text(json.dumps(allrows,separators=(",",":"))+"\n")
    print(json.dumps(dict(cases=len(output),ticks=len(allrows),verdicts=verdicts,comparison=comp,selected=[row for row in output if row["rollout"] in (256,258,259,265)])))
if __name__=="__main__":main()
