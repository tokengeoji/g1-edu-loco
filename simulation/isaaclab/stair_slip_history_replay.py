# Author: Codex (IIC)
"""Re-drive sampled 5 cm ascent histories in Isaac and continue with the original frozen actors."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def digest(data):
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def _case(root, rollout):
    from simulation.isaaclab.stair_slip_history_inputs import digest as file_digest
    path = root / f"{rollout:04d}.npz"
    meta = json.loads(path.with_suffix(".json").read_text())
    if file_digest(path) != meta["cache_sha256"] or file_digest(Path(meta["checkpoint"])) != meta["checkpoint_sha256"]:
        raise ValueError(f"Changed historical inputs for {rollout}")
    with np.load(path, allow_pickle=False) as source:
        return meta, dict(source)


def center(array, y):
    result = array.copy()
    result[..., 1] -= y
    return result


class PhysicalRecord:
    def __init__(self, cases, env):
        self.cases = cases
        self.rows = [defaultdict(list) for _ in cases]
        self.surface_ids = {name:i for i,name in enumerate(env.courses[0].surface_names)}
        self.measure_error = [[] for _ in cases]

    def targets(self, values):
        pass

    def reject(self, slot, rejected):
        pass

    def substep(self, world, admitted, action_tick, requested, applied, contacts, nonfoot, headings, point_contacts):
        import torch
        keys = ("q", "torso_pose", "foot_pose", "foot_vel")
        batch = torch.cat([world.state[k].flatten(1) for k in keys], dim=1).cpu().numpy()
        for i in np.flatnonzero(admitted):
            meta, original = self.cases[i]
            r = self.rows[i]
            tick = int(world.accepted_ticks[i])
            q, torso, fp, fv = np.split(batch[i], [29, 36, 50])
            foot = fp.reshape(2, 7)
            for k,v in (("tick",tick),("q",q),("torso_pose",torso),("foot_pose",foot),("foot_vel",fv.reshape(2,6)),
                        ("ascent_levels",world.trackers[i].up.levels)):
                r[k].append(v)
            if tick <= meta["endpoint_tick"]:
                ref_torso = center(original["physics_torso_pose"][tick-1],meta["original_lane_y_m"])
                ref_foot = center(original["physics_foot_pose"][tick-1],meta["original_lane_y_m"])
                values = (np.max(np.abs(q-original["physics_q"][tick-1])),
                          np.max(np.abs(center(torso,world.lanes[i])[:3]-ref_torso[:3])),
                          np.max(np.abs(center(foot,world.lanes[i])[:,:3]-ref_foot[:,:3])))
                self.measure_error[i].append(values)
        for i,body,surface,points in point_contacts:
            if not admitted[i]:
                continue
            r = self.rows[i]
            r["point_tick"].extend([int(world.accepted_ticks[i])]*len(points))
            r["point_sensor_surface"].extend([(int(body), self.surface_ids[surface])]*len(points))
            r["point_rows"].extend(points)


def run_group(env, inputs, actors, selected, out):
    import torch
    from simulation.isaaclab.stair_random_command import EpisodeCommands
    from simulation.isaaclab.stair_vector_collect import _capture_policy_depth
    from simulation.isaaclab.stair_vector_trace import _policy_sha
    from simulation.isaaclab.stair_train import replace_json
    from simulation.isaaclab.stair_smoke import json_value
    from simulation.isaaclab.stair_course import strict_course_report_valid

    width = env.count
    cases = selected + [selected[-1]] * (width-len(selected))
    metas = [m for m,_ in cases]
    mode = (metas[0]["course"].get("command_experiment") or {}).get("mode")
    for m in metas:
        if (m["course"].get("command_experiment") or {}).get("mode") != mode:
            raise ValueError("Mixed command supervisors in replay group")
    reset = [m["reset_delta"] for m in metas]
    if all(delta is None for delta in reset):
        reset = None
    elif any(delta is None for delta in reset):
        raise ValueError("Mixed reset forms")
    env.reset(reset_deltas=reset)
    env.camera.reset()
    inputs.reset()
    if len(selected) != width:
        ids = env.indices[len(selected):]
        env.active[len(selected):] = False
        env.active_t = torch.as_tensor(env.active.copy(), device=env.device)
        env._park(ids)
    if mode:
        source = EpisodeCommands(width, env.cfg["scene"]["camera"], metas[0]["course"]["command_experiment"])
        source.schedule.targets[:] = np.asarray([m["course"]["speed_targets_m_s"] for m in metas])
        env.command_source = source

    generators, scales = [], []
    for i,m in enumerate(metas):
        weights = torch.load(m["checkpoint"], map_location="cpu", weights_only=True)
        actors[i].load_state_dict(weights["mean_policy"])
        if _policy_sha(actors[i], weights["log_std"]) != m["behavior_policy_sha256"]:
            raise ValueError(f"Historical network/exploration fingerprint changed in {m['rollout']}")
        scales.append(weights["log_std"].exp().to(env.device))
        base_seed = int.from_bytes(hashlib.sha256(
            f"g1-slip-continuation-v1|{m['dataset_sha256']}|{m['seed']}|{m['original_slot']}".encode()
        ).digest()[:8], "big") % (2**63-1)
        generators.append(torch.Generator(device="cpu").manual_seed(base_seed))

    record = PhysicalRecord(cases, env)
    measured = []
    def capture(w):
        _capture_policy_depth(w, inputs, None, measured)
    capture(env)
    initial = [{k:v[i].detach().cpu().numpy().copy() for k,v in env.state.items()} for i in range(len(selected))]
    for _ in range(600):
        tick = env.tick
        signals = env.observe()
        body, depth = inputs.observe(tick, **signals)
        active = np.flatnonzero(env.active)
        raw = body.new_zeros((width,29))
        for i in active:
            m, orig = cases[i]
            decision = actors[i](body[i:i+1],depth[i:i+1])[0]
            step = tick//10
            original_prefix = step < len(orig["action_episode_tick"])
            if original_prefix:
                # Preserve the originally applied stochastic exploration, adjusting the
                # realization to the live mean if the rendered/physical trajectory differs.
                recorded = torch.as_tensor(orig["action_raw_action"][step],device=env.device)
                prior_mean = torch.as_tensor(orig["action_behavior_mean"][step],device=env.device)
                raw[i] = recorded + (decision - prior_mean)
            else:
                noise = torch.randn((29,), generator=generators[i], device="cpu").to(env.device)
                raw[i] = decision + scales[i]*noise
            r = record.rows[i]
            for key,val in (("decision_tick",tick),("prefix",original_prefix),("command",signals["command"][i].cpu().numpy()),
                            ("actor_mean",decision.cpu().numpy()),("raw_action",raw[i].cpu().numpy().copy()),
                            ("depth_hash",np.frombuffer(bytes.fromhex(digest(depth[i].cpu().numpy())),dtype=np.uint8)),
                            ("body_hash",np.frombuffer(bytes.fromhex(digest(body[i].cpu().numpy())),dtype=np.uint8))):
                r[key].append(val)
        inputs.record_actions(raw)
        env.advance(raw, after_substep=capture, trace=record)
        if not env.active.any():
            break
    for i,(m,orig) in enumerate(selected):
        if env.active[i] or env.terminations[i] is None:
            raise RuntimeError("Full physical replay failed to reach a task terminal")
        r = {k:np.asarray(v) for k,v in record.rows[i].items()}
        r["prefix_state_error"] = np.asarray(record.measure_error[i])
        count = min(len(r["decision_tick"]),len(orig["action_episode_tick"]))
        matching = (r["raw_action"][:count] == orig["action_raw_action"][:count]).all(axis=1)
        cmds = (r["command"][:count] == orig["action_command"][:count]).all(axis=1)
        depth = (r["depth_hash"][:count] == orig["action_depth_history_sha256"][:count]).all(axis=1)
        errors = r["prefix_state_error"]
        within = (errors[:,0]<=1e-4) & (errors[:,1]<=1e-4) & (errors[:,2]<=1e-4)
        native = m["initial"]
        first_errors={}
        for field, observed in initial[i].items():
            ref = np.asarray(native[field],dtype=observed.dtype)
            if field in ("root","foot_pose","torso_pose"):
                observed = center(observed,env.lanes[i])
                ref = center(ref,m["original_lane_y_m"])
            first_errors[field] = float(np.max(np.abs(observed-ref)))
        receipt = out / f"{m['rollout']:04d}.json"
        archive = receipt.with_suffix(".npz")
        tmp = archive.with_suffix(".partial")
        with tmp.open("wb") as f: np.savez_compressed(f,**r)
        tmp.replace(archive)
        from simulation.isaaclab.stair_slip_history_inputs import digest as file_digest
        report = env.trackers[i].report()
        safe = strict_course_report_valid(report, expected_rule_id=env.courses[i].gait_rule_id)
        if (env.terminations[i] == "complete") != safe:
            raise ValueError("Physical course complete and strict safety validator disagree")
        first_bad = np.flatnonzero(~within)
        record_out = dict(rollout=m["rollout"], original_update=m["rollout"]-1, original_slot=15,
                          archive=str(archive), archive_sha256=file_digest(archive), dataset_sha256=m["dataset_sha256"],
                          checkpoint_sha256=m["checkpoint_sha256"], behavior_policy_sha256=m["behavior_policy_sha256"],
                          original_seed=m["seed"], continuation_rng_seed=generators[i].initial_seed(), original_lane_y_m=m["original_lane_y_m"],
                          sim_lane_y_m=float(env.lanes[i]), sim_group=[v["rollout"] for v,_ in selected], sim_slot=i,
                          detector=env.slip_estimator, seed_protocol="recorded Gaussian innovations then per-case CPU generator",
                          command_spec=m["course"].get("command_experiment"), reset_delta=m["reset_delta"],
                          safe_complete=safe, original_endpoint_tick=m["endpoint_tick"], outcome=env.terminations[i],
                          endpoint_tick=int(env.accepted_ticks[i]), first_stable_support=int(report["ascent_levels"])>=1,
                          all_four_ordered=int(report["ascent_levels"])==4, first_stable_tick=next((int(t) for t,k in zip(r["tick"],r["ascent_levels"]) if k>=1),None),
                          source_prefix_rows=count, exact_action_rows=int(matching.sum()), exact_depth_rows=int(depth.sum()),
                          equal_command_rows=int(cmds.sum()), max_raw_action_error=float(np.abs(r["raw_action"][:count]-orig["action_raw_action"][:count]).max()),
                          initial_max_abs_error_by_field=first_errors, common_accepted_ticks=len(errors), max_prefix_error_q_rad_xyz_m=errors.max(axis=0).tolist(),
                          first_prefix_tick_over_1e_4=None if not first_bad.size else int(first_bad[0]+1),
                          prefix_to_historical_endpoint_within_1e_4=not first_bad.size and len(errors)==m["endpoint_tick"],
                          continued_physics_ticks_after_original=max(0,int(env.accepted_ticks[i])-m["endpoint_tick"]),
                          support=report, surface_ids=record.surface_ids, sensor_names=env.terrain_sensor_links)
        replace_json(receipt,json_value(record_out))
        print(m["rollout"],env.terminations[i],env.accepted_ticks[i],m["endpoint_tick"],"prefix_q_xyz",errors.max(axis=0).tolist(),flush=True)


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--width",type=int,default=7,choices=range(1,8))
    p.add_argument("--cases",type=int,nargs="*")
    p.add_argument("--tag",default="historical")
    AppLauncher.add_app_launcher_args(p)
    args=p.parse_args()
    if not args.headless or not args.enable_cameras or args.device!="cuda:0":
        p.error("Expected headless Isaac training GPU with cameras")
    from simulation.isaaclab.stair_contact_motion import configured_estimator
    arm=configured_estimator()
    out=args.study / f"{args.tag}-{arm}"
    out.mkdir(exist_ok=True)
    inputs=args.study/"replay-inputs"
    cases=sorted(args.cases or [int(f.stem) for f in inputs.glob("*.json")],reverse=True)
    if args.cases is None and len(cases)!=94:
        raise ValueError("Historical replay input list is incomplete")
    partitions=defaultdict(list)
    # Schedule all cases identically in both processes, even on a resume.
    for case in cases:
        meta=json.loads((inputs/f"{case:04d}.json").read_text())
        partitions[((meta["course"].get("command_experiment") or {}).get("mode","fixed"), meta["reset_delta"] is None)].append(case)
    app=AppLauncher(args).app
    try:
        import torch
        from omni.usd import get_context
        from simulation.isaaclab.stair_course import Course
        from simulation.isaaclab import stair_env
        from simulation.isaaclab.stair_policy import StairInputs
        from simulation.isaaclab.stair_smoke import USD
        from simulation.isaaclab.stair_vector_depth import VectorStairDepth, VectorStairInputs
        from simulation.isaaclab.stair_vector_env import StairVectorEnv
        from simulation.policy.training_prep.stair_network import StairMeanPolicy

        torch.set_num_threads(1)
        torch.manual_seed(31001)
        model=Path("/workspace/stair-model")
        actors=[StairMeanPolicy().cuda().eval() for _ in range(args.width)]
        # All histories originally used lane 15 at y=120 m. Preserve its float32
        # coordinate resolution and isolation spacing at all diagnostic centers.
        stair_env.lane_center_y = lambda index,layout: 120.-8*index
        courses=[Course("up",.05,going_m=.26) for _ in actors]
        cfg=StairInputs(model,args.device,net=actors[0]).cfg
        env=StairVectorEnv(courses,cfg,USD,args.device,camera_factory=lambda c,n,d:VectorStairDepth(n,c,d))
        env.joints.verify_axes(env.robot,env.sim,get_context().get_stage(),env.robot_prim_path)
        policy=VectorStairInputs(model,len(actors),args.device)
        with torch.no_grad():
            for numbers in partitions.values():
                for j in range(0,len(numbers),args.width):
                    ids=numbers[j:j+args.width]
                    if all((out/f"{n:04d}.json").exists() for n in ids):
                        continue
                    run_group(env,policy,actors,[_case(inputs,i) for i in ids],out)
    finally:
        app.close(wait_for_replicator=False,skip_cleanup=True)


if __name__=="__main__":
    main()
