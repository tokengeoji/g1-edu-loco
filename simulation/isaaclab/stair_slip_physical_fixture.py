# Author: Codex (IIC)
"""Compare load-gated slip rules to fixed material marks on controlled Isaac PhysX specimens."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from simulation.isaaclab.stair_slip import DT, LoadedFootSlip, slip_criteria


# The sphere's marks are permanent material points, chosen by geometry rather than the solver contact buffer.
RADIUS = .055
BOX_HALF = np.array([.088,.045,.015])
LOAD_N = 35.
MASS_KG = 20.
SPECS = [
    ("static_support", "box", 0, 0.), ("flat_touchdown", "box", 0, 0.),
    ("braked_touchdown", "box", 0, 0.), ("no_slip_rolling", "sphere", 0, .35),
    ("slide_6mm", "box", 4, .75), ("slide_8mm","box", 4, 1.),
    ("slide_10mm","box", 5, 1.), ("slide_12mm","box", 8, .75),
    ("longer_slow_slide","box", 25, .24),
]
MODELS = ("pre_step_twist", "post_step_twist", "finite_material_contact", "independent_markers")


def rotate(q):
    return Rotation.from_quat(q[..., [1,2,3,0]]).as_matrix()


def marks(kind):
    if kind == "box":
        return BOX_HALF * np.array([[x,y,-1.] for x in (-1.,1.) for y in (-1.,1.)])
    theta = np.arange(1440) * (2*np.pi/1440)
    return RADIUS * np.stack([np.sin(theta),np.zeros_like(theta),-np.cos(theta)],axis=-1)


def capture(destination, sweep, stroke):
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import DynamicCuboid, DynamicSphere, FixedCuboid
    from isaacsim.core.api.materials import PhysicsMaterial
    from isaacsim.core.prims import RigidPrim

    world=World(stage_units_in_meters=1., physics_dt=DT, rendering_dt=1/30, backend="numpy",device="cpu")
    programs=([(f"braked_touchdown_{speed:.3f}", "box", 0, float(speed))
              for speed in np.arange(1.35,2.401,.025)] if sweep else SPECS)
    if stroke:
        programs=[(f"braked_touchdown_stroke_{speed:.3f}", "box", 4, float(speed))
                  for speed in np.arange(.75,1.051,.0125)]
    pairs=[(name,kind,samples,speed,direction) for name,kind,samples,speed in programs for direction in (1,-1)]
    for slot,(name,kind,_,_,direction) in enumerate(pairs):
        mu=.03 if "slide" in name else .95
        mat=PhysicsMaterial(f"/World/Mat_{slot:02d}",static_friction=mu, dynamic_friction=mu,restitution=0.)
        tread_length = 3. if sweep or stroke else 2.
        FixedCuboid(f"/World/Tread_{slot:02d}",name=f"tread_{slot:02d}",size=1.,scale=np.array([tread_length,.45,.12]),
                    position=np.array([0.,slot*.65,-.06]), physics_material=mat)
        height=RADIUS if kind=="sphere" else BOX_HALF[2]
        position=np.array([0.,slot*.65,height+(.13 if "touchdown" in name else .0002)])
        common=dict(prim_path=f"/World/Foot_{slot:02d}",name=f"foot_{slot:02d}",position=position,
                    mass=MASS_KG, physics_material=mat)
        if kind=="box":
            DynamicCuboid(**common,size=1.,scale=2*BOX_HALF)
        else:
            DynamicSphere(**common,radius=RADIUS)
    bodies=RigidPrim("/World/Foot_.*",name="instrumented_feet", track_contact_forces=True,
                     contact_filter_prim_paths_expr=["/World/Tread_.*"],max_contact_count=1024)
    world.scene.add(bodies)
    world.reset()
    assert list(bodies.prim_paths)==[f"/World/Foot_{i:02d}" for i in range(len(pairs))]
    poses=[];before_v=[];after_v=[]; points=[]; counts=[]
    positions,quats=bodies.get_world_poses(); poses.append(np.concatenate([positions,quats],axis=1))
    n=len(pairs)
    landed=np.full(n,-1,dtype=int)
    for tick in range(1,351):
        vel=bodies.get_velocities()
        force_edit=False
        for slot,(name,kind,pulse,speed,sign) in enumerate(pairs):
            if name.startswith("braked_touchdown") and tick==1:
                vel[slot,0]=sign*(speed if sweep else 1.25);force_edit=True
            if stroke and landed[slot]>0 and landed[slot]<tick<=landed[slot]+pulse+1:
                vel[slot,[0,1,3,4,5]]=[sign*speed if tick<=landed[slot]+pulse else 0.,0.,0.,0.,0.];force_edit=True
            if name=="no_slip_rolling" and tick==151:
                vel[slot,[0,4]]=[sign*speed,sign*speed/RADIUS];force_edit=True
            if "slide" in name and 151<=tick<=151+pulse:
                vel[slot,[0,1,3,4,5]]=[sign*speed if tick<151+pulse else 0.,0.,0.,0.,0.];force_edit=True
        if force_edit:
            bodies.set_velocities(vel)
        before_v.append(bodies.get_velocities().copy())
        world.step(render=False)
        positions,quats=bodies.get_world_poses();poses.append(np.concatenate([positions,quats],axis=1))
        after_v.append(bodies.get_velocities().copy())
        forces,xyz,normal,sep,count,start=bodies.get_contact_force_data(dt=DT)
        assert count.shape==(n,1)
        selected=np.zeros((n,8,8)); per_slot=np.zeros(n,np.int32)
        for slot in range(n):
            i=int(start[slot,0]);j=i+int(count[slot,0])
            rows=np.c_[forces[i:j],xyz[i:j],normal[i:j],sep[i:j]]
            assert len(rows)<=8
            selected[slot,:len(rows)] = rows
            per_slot[slot]=len(rows)
            if landed[slot]<0 and rows[rows[:,6]>=.95,0].sum()>=LOAD_N:
                landed[slot]=tick
        points.append(selected);counts.append(per_slot)
    path=destination/"physical-fixture-raw.npz"
    with path.open("xb") as f:
        np.savez_compressed(f,pose=np.array(poses),twist_pre=np.array(before_v),twist_post=np.array(after_v),
                            contacts=points,contact_count=counts,
                            box_markers_body=marks("box"),sphere_markers_body=marks("sphere"),dt_s=DT,
                            tread_origins=np.array([[0,slot*.65,0] for slot in range(n)]),
                            names=np.array([x[0] for x in pairs]),directions=[x[-1] for x in pairs],
                            programs_json=json.dumps(programs))
    return path


def score(path):
    with np.load(path,allow_pickle=False) as data:
        pose=data["pose"].astype(float); before=data["twist_pre"].astype(float);after=data["twist_post"].astype(float)
        cp=data["contacts"];counts=data["contact_count"];rotation=rotate(pose[...,3:].reshape(-1,4)).reshape(*pose.shape[:2],3,3)
        directions=data["directions"]
        names=data["names"]
        programs=json.loads(str(data["programs_json"])) if "programs_json" in data else SPECS
        physics=cp.shape[0]
    results=[];all_rows=[]
    for slot,name in enumerate(names):
        kind="sphere" if name=="no_slip_rolling" else "box"
        pts=marks(kind)
        origin=pose[:,slot,:3]; rot=rotation[:,slot]; step=origin[1:]-origin[:-1]
        trackers=[LoadedFootSlip() for _ in MODELS]
        record=np.zeros((physics,9))
        for i in range(physics):
            contacts=cp[i,slot,:counts[i,slot]]
            # This fixture uses an upward-facing stationary horizontal tread.
            contacts=contacts[(contacts[:,0]>0.) & (contacts[:,6]>=.95)]
            fn=contacts[:,0]
            total=float(fn.sum())
            pre,post,diff=(0.,0.,0.)
            if total:
                point=contacts[:,1:4];norm=contacts[:,4:7]
                values=[]
                for twist,center in ((before[i,slot],origin[i]),(after[i,slot],origin[i+1])):
                    v=twist[:3]+np.cross(twist[3:],point-center)
                    tang=v-(v*norm).sum(axis=1,keepdims=True)*norm
                    values.append(np.average(np.linalg.norm(tang,axis=1),weights=fn))
                local=(point-origin[i+1])@rot[i+1]
                v=(step[i]+local@(rot[i+1]-rot[i]).T)/DT
                tang=v-(v*norm).sum(axis=1,keepdims=True)*norm
                pre,post=values;diff=np.average(np.linalg.norm(tang,axis=1),weights=fn)
            # Independent virtual paint marks. The plane normal defines the lowest permanent
            # material mark. Follow that same mark at both ends of this interval. A rolling
            # specimen may change which mark is lowest. Never difference changing marks.
            low=pts@(rot[i][2]+rot[i+1][2])*.5
            visible=low<=low.min()+(1e-8 if kind=="sphere" else 5e-5)
            delta=step[i]+pts[visible]@(rot[i+1]-rot[i]).T
            gt=float(np.linalg.norm(delta[:,:2],axis=1).mean()/DT)
            speeds=(pre,post,diff,gt)
            record[i]=[i+1,total,*speeds,step[i,0],np.where(visible)[0][0],visible.sum()]
            for tr,v in zip(trackers,speeds):tr.observe(i+1,(total,0.),(float(v)*total,0.),LOAD_N)
        stats={}
        for method,tracker in zip(MODELS,trackers):
            rr=tracker.report()
            stats[method]=dict(failed=rr["slip_violation"] is not None,witness=rr["slip_violation"],
                               max_path_m=rr["slip_max_contiguous_path_m"][0],max_duration_s=rr["slip_max_contiguous_s"][0],
                               max_1s_excess_m=rr["slip_max_window_excess_m"][0],total_loaded_m=rr["slip_total_loaded_path_m"][0])
        results.append(dict(slot=slot,name=name,direction=int(directions[slot]),loaded_ticks=int((record[:,1]>=LOAD_N).sum()),
                    center_total_x_m=float(step[:,0].sum()),methods=stats))
        all_rows.append(record)
    assert all(r["loaded_ticks"]>100 for r in results)
    destination=path.parent
    scored=destination/"physical-fixture-series.npz"
    np.savez_compressed(scored,series=np.array(all_rows),columns=["tick","top_load_N",*MODELS,"center_dx_m","first_lowest_mark_id","count_lowest_marks"])
    def sha(p):
        with p.open("rb") as stream:return file_digest(stream,"sha256").hexdigest()
    compare={}
    for method in MODELS[:-1]:
        compare[method]=dict(tp=0,tn=0,fp=0,fn=0)
        for r in results:
            gt=r["methods"]["independent_markers"]["failed"]; measured=r["methods"][method]["failed"]
            compare[method][("tp" if gt else "fp") if measured else ("fn" if gt else "tn")]+=1
    report=dict(engine="Isaac Sim / PhysX regular CPU scene, gravity, fixed tread, dynamic rigid loaded specimen; 500 Hz.",dt_s=DT,
                criteria=slip_criteria(),threshold_n=LOAD_N,specimen_mass_kg=MASS_KG,
                independent_reference="Permanent sole corner marks on the flat sole; 1440 marked positions on equator of rolling sphere. Horizontal displacement of the same geometrically lowest mark(s) over consecutive 2ms poses; stationary known tread; native normal impulses only determine the 35N loaded interval. Measured slide includes solver response to applied velocity pulse.",
                body_type_limits="Controlled rigid flat and rounded contact specimens, separate from raw full-G1 rollout validation. Constraint-driven pulses apply to marked specimens only.",
                programs=programs,ticks_per_case=physics,raw_path=str(path),raw_sha256=sha(path),
                series_path=str(scored),series_sha256=sha(scored),confusion_against_markers=compare,results=results)
    (destination/"physical-fixture.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(dict(comparison=compare,results=[(r["name"],r["direction"],[(k,round(v["max_path_m"]*1000,3),v["failed"]) for k,v in r["methods"].items()]) for r in results])))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--score-only",action="store_true")
    sweep_modes=parser.add_mutually_exclusive_group()
    sweep_modes.add_argument("--touchdown-sweep",action="store_true")
    sweep_modes.add_argument("--touchdown-stroke-sweep",action="store_true")
    args=parser.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    if args.score_only:
        score(args.out/"physical-fixture-raw.npz");return
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True,"disable_viewport_updates":True,"max_gpu_count":1,"multi_gpu":False})
    try:
        path=capture(args.out,args.touchdown_sweep,args.touchdown_stroke_sweep)
        score(path)
    finally:
        app.close()
if __name__=="__main__":main()
