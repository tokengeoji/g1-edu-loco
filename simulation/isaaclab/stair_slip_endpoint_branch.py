# Author: Codex (IIC)
"""Restart Isaac from a measured old slip endpoint, maintaining policy, PD, guard and sensor clocks."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


def restore_inputs(inputs, saved, cutoff):
    import torch
    from simulation.isaaclab.stair_policy import DEPTH_HIST_SLOTS, OBS_WIDTHS
    def gpu(row):
        return torch.from_numpy(np.array(row,copy=True)).to(inputs.device)
    inputs.reset()
    times = saved["action_episode_tick"]
    # A decision at the restoration tick itself has not yet been issued.
    j = int(np.searchsorted(times,cutoff,side="left"))-1
    if j<0:
        raise ValueError("Restoration requires a prior issued action")
    inputs.last_inference_tick=int(times[j])
    body=saved["action_body_history"][j]
    cursor=0
    for width,history in zip(OBS_WIDTHS,inputs.histories):
        size=width*history.maxlen
        history.extend(gpu(item[None]) for item in body[cursor:cursor+size].reshape(history.maxlen,width))
        cursor+=size
    if cursor!=len(body):
        raise ValueError("Body history does not match released policy")
    restored_body=torch.cat([torch.stack(tuple(h),dim=1).flatten(1) for h in inputs.histories],dim=1)[0]
    if not np.array_equal(restored_body.cpu().numpy(),body):
        raise ValueError("Stored inference body history was not restored byte-exactly")
    inputs.previous=gpu(saved["action_raw_action"][j:j+1])
    frames=saved["depth_exposure_tick"]
    def frame(tick):
        pos=int(np.searchsorted(frames,tick,side="right")-1)
        return int(saved["depth_frame_id"][pos]),int(frames[pos]),gpu(saved["depth_processed"][pos:pos+1])
    ticks=list(times[max(0,j+1-inputs.depth_history.maxlen):j+1])
    ticks=[ticks[0]]*(inputs.depth_history.maxlen-len(ticks))+ticks
    inputs.depth_history.extend(frame(tick) for tick in ticks)
    selected=[inputs.depth_history[i][2] for i in DEPTH_HIST_SLOTS]
    old_depth=torch.stack(selected,dim=1)[0].cpu().numpy()
    rebuilt=hashlib.sha256(old_depth.tobytes()).digest()
    if rebuilt != saved["action_depth_history_sha256"][j].tobytes():
        raise ValueError("Released depth-history buffer does not reconstruct last native inference")
    inputs.latest=frame(cutoff)
    inputs.frame_id=inputs.latest[0]
    return j,dict(restored_last_inference_tick=int(times[j]),last_inference_depth_sha256=rebuilt.hex(),
                  last_inference_body_sha256=hashlib.sha256(body.tobytes()).hexdigest(),
                  latest_exposure_tick=inputs.latest[1],restored_body_taps=8,restored_depth_decisions=len(ticks))


def prepared(path, slot=15):
    actions=("episode_tick","raw_action","behavior_mean","command","body_history","depth_history_sha256",
             "mapped_target","position_target","applied_target")
    physical=("q","dq","root","torque","foot_pose","foot_vel","torso_pose","torso_vel","accepted_tick")
    depth=("processed","exposure_tick","frame_id")
    m=json.loads(path.read_text())
    f=path.parent/m["dataset"]["path"]
    from simulation.isaaclab.stair_slip_history_inputs import digest
    if digest(f)!=m["dataset"]["sha256"]:
        raise ValueError("Changed native physical source")
    with np.load(f,allow_pickle=False) as arc:
        saved={}
        for prefix,keys in (("action",actions),("physics",physical),("depth",depth)):
            mask=arc[prefix+"_slot"]==slot
            for key in keys:
                name=prefix+"_"+key
                saved[name]=arc[name][mask]
    return m,saved


def run_case(env, actor, inputs, meta, originals, arm, args, out):
    import torch
    from simulation.isaaclab.stair_slip_branch_state import restore_prefix
    from simulation.isaaclab.stair_slip_history_inputs import digest
    from simulation.isaaclab.stair_slip_history_replay import PhysicalRecord
    from simulation.isaaclab.stair_train import replace_json
    from simulation.isaaclab.stair_vector_trace import _policy_sha
    from simulation.isaaclab.stair_vector_collect import _capture_policy_depth
    from simulation.isaaclab.stair_course import strict_course_report_valid
    n=meta["rollout"]
    receipt=Path(meta["receipt"])
    original,saved=prepared(receipt)
    old_end=meta["endpoint_tick"]
    cutoff=old_end if args.start=="endpoint" else 10*((old_end-1)//10)
    rng_file=args.study/"original-cuda-exploration"/f"{n:04d}.npz"
    rng_info=rng_file.with_suffix(".json")
    while not rng_info.exists():
        time.sleep(2)
    rng=json.loads(rng_info.read_text())
    if not rng["all_draws_bit_identical"] or digest(rng_file)!=rng["continuation_sha256"]:
        raise ValueError("Native exploration and continuation RNG have not been verified")
    with np.load(rng_file) as archive:
        future_noise=torch.from_numpy(archive["raw_exploration"]).to(env.device)
        future_ticks=archive["ticks"]
    w=torch.load(meta["checkpoint"],weights_only=True,map_location="cpu")
    actor.load_state_dict(w["mean_policy"])
    if _policy_sha(actor,w["log_std"])!=meta["behavior_policy_sha256"]:
        raise ValueError("Changed archived behavioral policy")
    env.reset(reset_deltas=None if meta["reset_delta"] is None else [meta["reset_delta"]])
    env.camera.reset()
    row=cutoff-1
    if saved["physics_accepted_tick"][row]!=cutoff:
        raise ValueError("Original physics row missing")
    expected={key:torch.as_tensor(saved["physics_"+key][row:row+1],device=env.device) for key in env.state}
    env._write_state(expected["root"],expected["q"],expected["dq"],expected["torque"])
    env.state=env._read_state()
    residual={key:float((actual-expected[key]).abs().max()) for key,actual in env.state.items()}
    if max(residual[k] for k in ("q","dq","root","torque"))>5e-5 or max(residual[k] for k in ("foot_pose","torso_pose"))>2e-4:
        raise RuntimeError(f"Unable to restore recorded generalized state for rollout {n}: {residual}")
    env.tick=cutoff
    env.accepted_ticks[0]=cutoff
    env.engine_start=env.sim.current_time_step_index-env.tick
    j,observation=restore_inputs(inputs,saved,cutoff)
    issued={name:torch.as_tensor(saved["action_"+name][j:j+1],device=env.device) for name in ("mapped_target","position_target","applied_target")}
    env.previous_target=issued["applied_target"].clone()
    observer=restore_prefix(env,receipt,slot=15,through_tick=cutoff)
    if env.trackers[0].outcome is not None or env.trackers[0].tick!=cutoff:
        raise ValueError(f"Historical prefix is terminal or incomplete in the branch detector: {n}")
    record=PhysicalRecord([(meta,originals)],env)
    captures=[]
    def capture(world):
        _capture_policy_depth(world,inputs,None,captures)
    capture(env)
    working=record.rows[0]
    rejected=None
    if cutoff%10:
        step=env.advance_issued_targets(int(saved["action_episode_tick"][j]),saved["action_command"][j:j+1],issued,after_substep=capture,trace=record)
        rejected=step["rejected_candidates"][0]
    while env.active[0]:
        tick=env.tick
        if tick%10 or tick>=6000: raise ValueError("Nonterminal episode at an invalid action clock")
        signals=env.observe()
        body,depth=inputs.observe(tick,**signals)
        mean=actor(body,depth)
        if tick<=saved["action_episode_tick"][-1]:
            pos=tick//10
            # Exact archived action in the legacy restore test, rather than an inferred Gaussian draw.
            raw=torch.as_tensor(saved["action_raw_action"][pos:pos+1],device=env.device)
            action_source="original"
        else:
            k=int((tick-future_ticks[0])//10)
            if future_ticks[k]!=tick: raise ValueError("Missing verified CUDA innovation")
            raw=mean+future_noise[k:k+1]
            action_source="branch"
        for key,val in (("decision_tick",tick),("actor_mean",mean[0].cpu().numpy()),("raw_action",raw[0].cpu().numpy()),
                        ("command",signals["command"][0].cpu().numpy()),("action_source",action_source)):
            working[key].append(val)
        inputs.record_actions(raw)
        step=env.advance(raw,after_substep=capture,trace=record)
        if step["rejected_candidates"][0] is not None: rejected=step["rejected_candidates"][0]
    support=env.trackers[0].report()
    safe=strict_course_report_valid(support,expected_rule_id=env.courses[0].gait_rule_id)
    if (env.terminations[0]=="complete")!=safe:
        raise ValueError("Inconsistent complete verdict on restored clinical trajectory")
    raw_out=out/f"{n:04d}.npz"
    tmp=raw_out.with_suffix(".writing")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**{k:np.asarray(v) for k,v in working.items()},
                            overlap_accepted_q_torso_foot_errors=np.asarray(record.measure_error[0]))
    tmp.replace(raw_out)
    result=dict(rollout=n,historical_category=meta["category"],detector=arm,source_receipt=str(receipt),source_receipt_sha256=meta["receipt_sha256"],
                source_dataset_sha256=meta["dataset_sha256"],checkpoint_sha256=meta["checkpoint_sha256"],behavior_policy_sha256=meta["behavior_policy_sha256"],
                original_seed=meta["seed"],fixed_update_before_rollout=n-1,zero_optimizer_steps=True,original_slot=15,source_and_branch_world_y_m=float(env.lanes[0]),
                reset_delta=meta["reset_delta"],command_spec=meta["course"].get("command_experiment"),cutoff_tick=cutoff,old_endpoint_tick=old_end,
                held_target_until_tick=10*(j+1),remaining_2ms_ticks_in_issued_target=max(0,10*(j+1)-cutoff),
                previous_applied_target_sha256=hashlib.sha256(saved["action_applied_target"][j].tobytes()).hexdigest(),
                hidden_sim_state="PhysX internal persistent contact manifolds, solver warm-start impulses and solver ordering are unavailable in the archive and are not restored.",
                source_state_readback_max_abs=residual,guard_reconstruction=observer,restored_policy=observation,
                rng_proof=str(rng_info),continuation_rng_sha256=rng["continuation_rng_sha256"],
                outcome=env.terminations[0],end_tick=int(env.accepted_ticks[0]),continued_ticks=int(env.accepted_ticks[0]-cutoff),
                reached_old_end=int(env.accepted_ticks[0])>=old_end,first_stable_support=support["ascent_levels"]>=1,
                four_ordered=support["ascent_levels"]==4,safe_complete=safe,support=support,
                rejected_candidate=rejected,raw=str(raw_out),raw_sha256=digest(raw_out),
                surface_ids=record.surface_ids,sensor_names=env.terrain_sensor_links)
    replace_json(out/f"{n:04d}.json",result)
    print(n,arm,cutoff,env.accepted_ticks[0],env.terminations[0],support["ascent_levels"],residual,flush=True)


def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--cases",type=int,nargs="*")
    p.add_argument("--start",choices=("endpoint","preceding-boundary"),required=True)
    AppLauncher.add_app_launcher_args(p)
    args=p.parse_args()
    if args.device!="cuda:0" or not args.headless or not args.enable_cameras: p.error("Use headless Isaac cameras on the training GPU")
    from simulation.isaaclab.stair_contact_motion import configured_estimator
    arm=configured_estimator()
    out=args.study/f"restored-{args.start}-{arm}"
    out.mkdir(exist_ok=True)
    sources=json.loads((args.study/"cases-index.json").read_text())
    selected=[r for r in sources if (r["rollout"] in args.cases if args.cases is not None else r["category"] in ("neither","post_only"))]
    if args.cases is None and len(selected)!=33: raise ValueError("Expected material to admit exactly 33 archived endpoints")
    app=AppLauncher(args).app
    try:
        import torch
        from omni.usd import get_context
        from simulation.isaaclab import stair_env
        from simulation.isaaclab.stair_course import Course
        from simulation.isaaclab.stair_policy import StairInputs
        from simulation.isaaclab.stair_slip_history_replay import _case
        from simulation.isaaclab.stair_smoke import USD
        from simulation.isaaclab.stair_vector_depth import VectorStairDepth,VectorStairInputs
        from simulation.isaaclab.stair_vector_env import StairVectorEnv
        from simulation.policy.training_prep.stair_network import StairMeanPolicy
        torch.set_num_threads(1)
        torch.manual_seed(31001)
        model=Path("/workspace/stair-model")
        actor=StairMeanPolicy().cuda().eval()
        cfg=StairInputs(model,args.device,net=actor).cfg
        stair_env.lane_center_y=lambda index,layout:120.
        env=StairVectorEnv([Course("up",.05,going_m=.26)],cfg,USD,args.device,
                           camera_factory=lambda c,n,d:VectorStairDepth(n,c,d))
        env.joints.verify_axes(env.robot,env.sim,get_context().get_stage(),env.robot_prim_path)
        policy=VectorStairInputs(model,1,args.device)
        with torch.no_grad():
            for source in sorted(selected,key=lambda r:r["rollout"],reverse=True):
                if (out/f"{source['rollout']:04d}.json").exists(): continue
                meta,raw=_case(args.study/"replay-inputs",source["rollout"])
                meta["category"]=source["category"]
                run_case(env,actor,policy,meta,raw,arm,args,out)
    finally:
        app.close(wait_for_replicator=False,skip_cleanup=True)


if __name__=="__main__":
    main()
