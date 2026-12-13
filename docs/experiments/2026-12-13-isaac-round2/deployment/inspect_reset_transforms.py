"""Collect native articulated world transforms and actual root-neighbour responses in isolated reset-only scenes."""
from pathlib import Path
import argparse, json, os, sys, traceback


def collect(out):
    import torch
    from simulation.isaaclab import stair_reset_readback as module
    from simulation.isaaclab.stair_course import initial_batch
    from simulation.isaaclab.stair_policy import load_config
    from simulation.isaaclab.stair_smoke import USD
    from simulation.isaaclab.stair_train import sample_approach_offsets
    from simulation.isaaclab.stair_vector_env import StairVectorEnv
    env=StairVectorEnv(initial_batch(75),load_config(Path("/workspace/stair-model")),USD,"cuda:0")
    recorded=[]
    original_write=env._write_state
    link_names=list(env.robot.body_names)
    wanted=[(ix,n) for ix,n in enumerate(link_names) if any(v in n for v in ("pelvis","waist","torso"))]
    indices=(322,326,328,398,449)
    lanes=(64,64,32,32,64)
    for roll,lane in zip(indices,lanes,strict=True):
        history=[]
        def capture_write(root,q,dq,efforts,ids=None):
            original_write(root,q,dq,efforts,ids)
            state=env.robot.data
            poses=state.body_link_pose_w
            history.append(dict(ids="all" if ids is None else ids.tolist(),poses={
                str(slot):{name:poses[slot,index].tolist() for index,name in wanted}
                for slot in (0,lane)}))
        env._write_state=capture_write
        def observe(e,root,joints,zeros,baseline,deltas,turned_root_y,turned_torso_y):
            ix=torch.tensor([lane],device=root.device)
            def y(t): return float(t[lane])
            requested=root[ix].clone()
            def native():
                s=e._read_state()
                return dict(root_y_m=y(s["root"][:,1]),torso_y_m=y(s["torso_pose"][:,1]))
            d=dict(rollout=roll,slot=lane,baseline_torso_y=y(baseline[:,1]),dx=y(deltas[:,0]),dy=y(deltas[:,1]),yaw=y(deltas[:,2]),
                   turned_root_y=y(turned_root_y),turned_torso_y=y(turned_torso_y),issued_root_y=y(root[:,1]),
                   first_native=native(),native_body_order=link_names,writes=history,root_wxyz=root[lane,3:7].tolist(),root_neighbors=[])
            original=requested[0,1].clone()
            for n in (0,-1,1,-2,2,-3,3,-4,4):
                goal=original.clone()
                for _ in range(abs(n)):
                    goal=torch.nextafter(goal,torch.full_like(goal,float("inf") if n>0 else float("-inf")))
                revised=requested.clone();revised[:,1]=goal
                e._write_state(revised,joints[ix],zeros[ix],zeros,ix)
                d["root_neighbors"].append(dict(root_ulp_offset=n,issued_root_y=float(goal),**native()))
            e._write_state(requested,joints[ix],zeros[ix],zeros,ix)
            e.state=e._read_state()
            recorded.append(d)
            return None
        module.check_reset=observe
        env.reset(reset_profile="release",reset_deltas=sample_approach_offsets(31001,roll,75),training_domain=(31001,roll))
    out.mkdir(exist_ok=True,parents=True)
    (out/"transforms.json").write_text(json.dumps(recorded,indent=2)+"\n")
    print("TRANSFORMS",len(recorded),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);p.add_argument("revision");args=p.parse_args()
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device="cuda:0",enable_cameras=False).app
    try:collect(args.out)
    except BaseException:traceback.print_exc();raise
    finally:app.close(wait_for_replicator=False,skip_cleanup=True)
