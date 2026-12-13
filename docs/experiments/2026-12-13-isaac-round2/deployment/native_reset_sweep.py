"""Exercise seeded Round 2 75-lane pose resets in native Isaac and independently recompute signed readback errors."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback


def run(out, revision, future, prospective):
    import numpy as np
    import torch
    from simulation.isaaclab.stair_course import initial_batch
    from simulation.isaaclab.stair_policy import load_config
    from simulation.isaaclab.stair_smoke import USD
    from simulation.isaaclab.stair_train import sample_approach_offsets
    from simulation.isaaclab.stair_vector_env import StairVectorEnv

    torch.set_num_threads(1)
    env=StairVectorEnv(initial_batch(75),load_config(Path("/workspace/stair-model")),USD,"cuda:0")
    identity=[(31001,i) for i in (322,326,*range(327,327+future))]+[(71173,i) for i in range(327,337)]
    assert len(identity)==future+12
    if prospective:
        if future != 128:
            raise ValueError("Prospective panel requires the preregistered 140 development draws")
        identity += [(31001,i) for i in range(455,519)]
        identity += [(s,i) for s in (82279,93601) for i in range(455,487)]
        assert len(identity) == 268
    env.reset()
    def pose():
        m=env.state["torso_pose"].detach().double().cpu().numpy()
        w,x,y,z=m[:,3],m[:,4],m[:,5],m[:,6]
        return np.column_stack((m[:,0],m[:,1],np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))))
    fields=("seed","rollout","lane","baseline_x","baseline_y","baseline_yaw","requested_dx","requested_dy",
            "requested_dyaw","measured_x","measured_y","measured_yaw","signed_x_error","signed_y_error",
            "signed_yaw_error","world_y_ulp","nearest_float32_y","measured_y_minus_nearest","guard_pass",
            "changed_by_guard")
    probes=[]
    out.mkdir(parents=True,exist_ok=True)
    with (out/"lanes.csv").open("x",newline="") as f:
        writer=csv.writer(f);writer.writerow(fields)
        maxima=np.zeros(3)
        for seed,rollout in identity:
            env.reset(reset_profile="release")
            baseline=pose()
            offsets=sample_approach_offsets(seed,rollout,75)
            error=None
            try:
                env.reset(reset_profile="release",reset_deltas=offsets,training_domain=(seed,rollout))
            except RuntimeError as exc:
                if "reset" not in str(exc).lower():raise
                error=str(exc)
            receipt=env.domain.receipt
            assert receipt["identity"]==(seed,rollout)
            requested=np.array([[a["x_m"],b["y_m"]+a["y_m"],b["yaw_rad"]+a["yaw_rad"]]
                                for a,b in zip(offsets,receipt["samples"],strict=True)])
            actual=pose()
            diff=actual-baseline-requested
            diff[:,2]=(diff[:,2]+np.pi)%(2*np.pi)-np.pi
            maxerr=np.abs(diff).max(axis=0)
            maxima=np.maximum(maxima,maxerr)
            native_corrected=getattr(env,"reset_roundoff_correction",None)
            corrections=(native_corrected or {}).get("slots",[])
            outside=np.flatnonzero((np.abs(diff)>5e-5).any(axis=1)).tolist()
            nearest=(baseline[:,1]+requested[:,1]).astype(np.float32)
            for lane in range(75):
                writer.writerow([seed,rollout,lane,*baseline[lane],*requested[lane],*actual[lane],
                    *diff[lane],float(np.spacing(nearest[lane])),float(nearest[lane]),float(actual[lane,1]-nearest[lane]),
                    error is None,lane in corrections])
            f.flush()
            probes.append(dict(seed=seed,rollout=rollout,native_guard_pass=error is None,native_error=error,
                independently_outside_lanes=outside,maximum_abs_errors=maxerr.tolist(),native_correction=native_corrected))
    source=Path.cwd()
    files={str(i): hashlib.sha256((source/"simulation/isaaclab"/i).read_bytes()).hexdigest()
           for i in ("stair_reset_readback.py","stair_vector_env.py","stair_domain.py","stair_straight_exposure.py")}
    summary=dict(source_checkout=str(source),source_base_commit=revision,effective_source_sha256=files,native_isolated_camera_free=True,
                 native_isaac_cuda=True,training_environment={k:v for k,v in os.environ.items() if k.startswith("G1_STAIR_")},
                 fixed_tolerance_per_axis=5e-5,draws=len(probes),physical_lanes=75,lane_resets=len(probes)*75,
                 passed_draws=sum(p["native_guard_pass"] for p in probes),max_abs_xyz_yaw=maxima.tolist(),
                 independent_outside_count=sum(len(p["independently_outside_lanes"]) for p in probes),
                 lanes_csv_sha256=hashlib.sha256((out/"lanes.csv").read_bytes()).hexdigest(),draw_detail=probes)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print("RESET_SWEEP_COMPLETE",summary["passed_draws"],summary["draws"],summary["max_abs_xyz_yaw"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);p.add_argument("commit");p.add_argument("--future",type=int,default=50);p.add_argument("--prospective",action="store_true");args=p.parse_args()
    assert subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()==args.commit
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device="cuda:0",enable_cameras=False).app
    try:
        run(args.out,args.commit,args.future,args.prospective)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close(wait_for_replicator=False,skip_cleanup=True)
