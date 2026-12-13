"""Read-only scoring of sealed main/twin updates, physical ankle cost and frozen gait evaluations."""
import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

# The native guard selects its material slip rule at import time. This process
# exclusively grades signed material runs, including the sampled rollouts.
os.environ.update(G1_STAIR_SAFE_FINISH="1", G1_STAIR_SLIP_ESTIMATOR="material-displacement-v2",
                  G1_STAIR_MATERIAL_PHASE="1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parent/"2026-12-13-isaac-round1"))
from score_panel import score as frozen_score
from simulation.isaaclab.stair_command_successor import verify
from simulation.isaaclab.stair_course import strict_course_report_valid
from simulation.isaaclab.stair_first_contact import analyze
from simulation.isaaclab.stair_round2_launch import ROUND2, ANKLE, PARENT_SHA256, training_environment
from simulation.isaaclab.stair_slip import MATERIAL_GAIT_RULE_ID

TERM = "support_ankle_risk_s"
STAGES = (321, 322, 323)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def identity(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",",":")).encode()).hexdigest()


def archive_score(receipt, manifest):
    rec = read(receipt)
    assert digest(receipt) == receipt.parent.name
    raw = receipt.parent / rec["dataset"]["path"]
    assert digest(raw) == rec["dataset"]["sha256"] and rec["physics_dt_s"] == .002
    assert len(rec["lanes"]) == 75 and rec["status"] == "recorded" and rec["gait_rule_id"] == MATERIAL_GAIT_RULE_ID
    joints = manifest["joints"]
    names = rec["physics_joint_order"]
    assert names == joints["order_physx"]
    ankle = [[names.index(f"{side}_ankle_{axis}_joint") for axis in ("pitch","roll")] for side in ("left","right")]
    lower,upper,speed = [np.array(joints[x], dtype=np.float32)[ankle] for x in ("position_lower_rad","position_upper_rad","max_speed_rad_s")]
    surfaces = rec["surface_names"]
    with np.load(raw, allow_pickle=False) as z:
        q,dq = z["physics_q"][:,ankle],z["physics_dq"][:,ankle]
        risk=np.maximum(1.-np.minimum(q-lower,upper-q)/(.05*(upper-lower)),1.-(speed-np.abs(dq))/(.20*speed)).clip(0,1).max(axis=2)
        forces=z["physics_foot_surface_load"][:,:,:,1]
        frame=z["physics_slot"]
        ticks,source_tick=z["physics_accepted_tick"],z["physics_action_tick"]
        action_slot,action_tick=z["action_slot"],z["action_episode_tick"]
        weights = z["action_reward_terms"][:,rec["reward_names"].index(TERM)]
        zero = action_tick == 0
        assert np.array_equal(action_slot[zero], np.arange(75))
        starts = {k:z[k][zero] for k in ("action_body_history","action_depth_history_sha256",
                                        "action_raw_action","action_behavior_mean","action_command")}
        direct = "action_requested_command" not in z.files
        if direct and not all(l["course_geometry"]["command_protocol"]=="operator-clock-v1" for l in rec["lanes"]):
            raise ValueError("Missing requested commands for a mediated course")
        starts["action_requested_command"] = starts["action_command"] if direct else z["action_requested_command"][zero]
    contacts = analyze(receipt)
    results = []
    outcomes = Counter()
    violations = Counter()
    tol=1e-8
    for lane,contact in zip(rec["lanes"],contacts,strict=True):
        slot=lane["slot"]
        assert slot == contact["slot"]
        mask = frame==slot
        action = action_slot==slot
        tt = ticks[mask]
        np.testing.assert_array_equal(tt, np.arange(1,len(tt)+1))
        conf=lane["course_geometry"]
        profile=conf.get("reward_profile","legacy")
        factor=conf["reward_weights"][TERM]*rec["physics_dt_s"]
        assert factor == -.0004
        all_force=forces[mask].sum(axis=2)
        old_force=all_force
        if lane["course"]!="continuous":
            name="iic_tread_1" if lane["course"]=="up" else "iic_upper_approach"
            old_force=forces[mask,:,surfaces.index(name)]
            if lane["course"]=="up" and conf["geometry"]["step_count"]==1:
                old_force=old_force+forces[mask,:,surfaces.index("iic_landing")]
        threshold=lane["support"]["support_threshold_n"]
        legacy=np.where(old_force>=threshold,risk[mask],0.).max(axis=1).astype(float)*factor
        full=np.where(all_force>=threshold,risk[mask],0.).max(axis=1).astype(float)*factor
        paid=full if "all-support-ankle-v1" in profile.split(",") else legacy
        delta=full-legacy
        order=action_tick[action]
        loc=np.searchsorted(order,source_tick[mask])
        np.testing.assert_array_equal(order[loc],source_tick[mask])
        per_action=np.bincount(loc,weights=paid,minlength=len(order))
        np.testing.assert_allclose(per_action,weights[action],rtol=1e-5,atol=tol)
        if "reward_terms" in lane:
            assert np.isclose(paid.sum(),lane["reward_terms"].get(TERM,0),atol=tol,rtol=1e-5)
        safe=strict_course_report_valid(lane["support"],expected_rule_id=MATERIAL_GAIT_RULE_ID)
        assert safe==(lane["outcome"]=="complete")
        if "success" in lane:
            assert safe==lane["success"]
        issue=lane.get("rejected_candidate") or {}
        ankle_violations=[dict(joint=v["joint"],kind=v["kind"],excess=v.get("excess"))
                          for v in issue.get("violations",[]) if "ankle" in v.get("joint","")]
        outcomes[lane["outcome"]]+=1
        violations.update(v["joint"]+"/"+v["kind"] for v in ankle_violations)
        conf_physical={k:v for k,v in conf.items() if k!="reward_profile"}
        start={k:sha256(value[slot].tobytes()).hexdigest() for k,value in starts.items()}
        start.update(physical_reset=identity(lane["initial_state"]), geometry=identity(conf["geometry"]), course=identity(conf_physical))
        ids=np.flatnonzero(delta)
        example=None
        if len(ids):
            i=ids[0]
            foot=int(np.argmax(np.where(all_force[i]>=threshold,risk[mask][i],0)))
            example=dict(accepted_tick=int(tt[i]),foot=("left","right")[foot],risk=float(risk[mask][i,foot]),
                         threshold_n=threshold,legacy_load_n=float(old_force[i,foot]),all_load_n=float(all_force[i,foot]),
                         dominant_surface=surfaces[int(np.argmax(forces[mask][i,foot]))],actual_cost=float(paid[i]),extra_cost=float(delta[i]))
        results.append(dict(slot=slot,kind=lane["course"],rise=lane["rise_m"],going=lane["going_m"],
                            attempts=1,safe=int(safe),reach=int(contact["first_stair_contact_observed"]),
                            first_collision=int(contact["collision_on_first_stair_contact"]),outcome=lane["outcome"],reward=lane["reward"],
                            first_stable=int(not contact["first_stair_contact_later_treads_only"] and
                                             ((lane["support"]["descent_levels"] if lane["course"]=="down" else lane["support"]["ascent_levels"])>=1)),
                            second_stable=int(not contact["first_stair_contact_later_treads_only"] and
                                              ((lane["support"]["descent_levels"] if lane["course"]=="down" else lane["support"]["ascent_levels"])>=2)),
                            up=lane["support"]["ascent_levels"],down=lane["support"]["descent_levels"],
                            ankle_violations=ankle_violations, accepted_ticks=len(tt),legacy_cost=float(legacy.sum()),
                            all_support_cost=float(full.sum()),paid_cost=float(paid.sum()),additional_cost=float(delta.sum()),
                            additional_ticks=len(ids),extra_cost_actions=int(np.count_nonzero(np.bincount(loc,weights=delta,minlength=len(order)))),
                            total_actions=len(order),charged_ticks=int(np.count_nonzero(paid)),first_extra_tick=example,
                            max_action_cost_reconstruction_error=float(np.max(abs(per_action-weights[action]))),
                            start=start,profile=profile))
    by_kind={}
    for kind in ("all","up","down","continuous"):
        lanes=[x for x in results if kind in ("all",x["kind"])]
        by_kind[kind]={k:sum(x[k] for x in lanes) for k in ("attempts","safe","reach","first_collision","first_stable","second_stable","accepted_ticks","legacy_cost",
            "all_support_cost","paid_cost","additional_cost","additional_ticks","extra_cost_actions","total_actions","charged_ticks")}
        by_kind[kind].update(outcomes=dict(Counter(l["outcome"] for l in lanes)),
                             ankle_limit_episodes=sum(bool(l["ankle_violations"]) for l in lanes),
                             changed_cost_episodes=sum(l["additional_ticks"]>0 for l in lanes),
                             mean_return=sum(l["reward"] for l in lanes)/len(lanes))
    return dict(receipt=str(receipt),receipt_sha256=digest(receipt),raw=str(raw),raw_sha256=rec["dataset"]["sha256"],
                behavior=rec["behavior_policy_sha256"],parent=rec["checkpoint_sha256"],seed=rec["seed"],
                request_storage="operator-clock direct command" if direct else "separate requested and applied commands",
                mode=rec["policy_mode"],run_id=rec["run_id"],profiles=sorted({l["profile"] for l in results}),
                by_kind=by_kind,ankle_violations=dict(violations),lanes=results)


def paired_counts(left,right):
    result={}
    for kind in ("all","up","down","continuous"):
        pairs=[(a,b) for a,b in zip(left,right,strict=True) if kind in ("all",a["kind"])]
        group={}
        for field in ("reach","first_collision","first_stable","second_stable","safe","ankle_violations"):
            counts=Counter((bool(a[field]),bool(b[field])) for a,b in pairs)
            group[field]=dict(both=counts[True,True],main_only=counts[True,False],
                              twin_only=counts[False,True],neither=counts[False,False])
        result[kind]=group
    return result


def snapshots(a,b):
    counts={k:sum(x["start"][k]==y["start"][k] for x,y in zip(a["lanes"],b["lanes"],strict=True)) for k in a["lanes"][0]["start"]}
    fields=("action_requested_command","action_command","action_behavior_mean","action_raw_action","action_depth_history_sha256",
            "physics_torso_pose","physics_q","physics_foot_pose")
    with np.load(a["raw"],allow_pickle=False) as za,np.load(b["raw"],allow_pickle=False) as zb:
        comps={}
        for field in fields:
            rowname="action_slot" if field.startswith("action") else "physics_slot"
            tickname="action_episode_tick" if field.startswith("action") else "physics_accepted_tick"
            def sample(z):
                key="action_command" if field=="action_requested_command" and field not in z.files else field
                return z[key]
            x,y=sample(za),sample(zb)
            sx,sy,tx,ty=za[rowname],zb[rowname],za[tickname],zb[tickname]
            eligible=equal=identical=0
            first=[]
            displacement = field in ("physics_torso_pose","physics_q","action_behavior_mean")
            first_observable=[]
            peak=0.
            sq=0.
            components=0
            for i in range(75):
                u,v=x[sx==i],y[sy==i]
                n=min(len(u),len(v))
                np.testing.assert_array_equal(tx[sx==i][:n],ty[sy==i][:n])
                same=np.all(u[:n]==v[:n],axis=tuple(range(1,u.ndim)))
                eligible+=n;equal+=int(same.sum());identical+=int(len(u)==len(v) and same.all())
                if not same.all(): first.append(int(tx[sx==i][np.flatnonzero(~same)[0]]))
                if displacement and n:
                    # Torso translation in metres, joints in radians, policy means in raw action units.
                    d=(u[:n,:3] if field=="physics_torso_pose" else u[:n]).astype(np.float64)
                    d-=v[:n,:3] if field=="physics_torso_pose" else v[:n]
                    maxima=np.max(np.abs(d),axis=1)
                    peak=max(peak,float(maxima.max()))
                    sq+=float(np.square(d).sum()); components+=d.size
                    threshold=.005 if field=="physics_torso_pose" else .01
                    crossed=np.flatnonzero(maxima>threshold)
                    if len(crossed):first_observable.append(int(tx[sx==i][crossed[0]]))
            comps[field]=dict(common_rows=eligible,exact_common_rows=equal,entire_lane_matches=identical,
                              first_changed_physics_tick=min(first,default=None))
            if displacement and components:
                comps[field]["common_prefix_magnitude"]=dict(max_absolute=peak,rms=(sq/components)**.5,
                    unit={"physics_torso_pose":"m for xyz only","physics_q":"rad","action_behavior_mean":"raw action"}[field],
                    descriptive_threshold=threshold,lanes_above_threshold=len(first_observable),
                    first_physics_tick_above_threshold=min(first_observable,default=None))
    result=dict(initial_matches=counts,attempts=75,trajectories=comps,
                condition_pairs=paired_counts(a["lanes"],b["lanes"]),
                changed_outcomes=sum(x["outcome"]!=y["outcome"] for x,y in zip(a["lanes"],b["lanes"],strict=True)))
    if a["mode"]==b["mode"]=="ppo_sample":
        result["sampled_noise"]=exploration_pair(a,b)
    return result


def exploration_pair(left,right):
    """Decompose differences in sampled actions into policy means and exploration draws."""
    def read_noise(info):
        rec=read(Path(info["receipt"]))
        sigma=np.exp(np.asarray(rec["behavior_log_std"],dtype=np.float64))
        assert sigma.shape==(29,) and np.all(sigma>0) and np.isfinite(sigma).all()
        with np.load(info["raw"],allow_pickle=False) as z:
            x=z["action_raw_action"].astype(np.float64)
            mu=z["action_behavior_mean"].astype(np.float64)
            return z["action_episode_tick"],z["action_slot"],(x-mu)/sigma
    tick_a,slot_a,na=read_noise(left)
    tick_b,slot_b,nb=read_noise(right)
    common_rows=near=0
    first_changed=first_active_set_change=None
    comparison_tolerance=1e-5  # reconstructing epsilon from rounded float32 actions/means
    for tick in np.union1d(tick_a,tick_b):
        xa,xb=tick_a==tick,tick_b==tick
        ia,ib=slot_a[xa],slot_b[xb]
        if first_active_set_change is None and not np.array_equal(ia,ib):
            first_active_set_change=int(tick)
        _,ma,mb=np.intersect1d(ia,ib,assume_unique=True,return_indices=True)
        if not len(ma):
            continue
        err=np.max(np.abs(na[xa][ma]-nb[xb][mb]),axis=1)
        matched=err<=comparison_tolerance
        common_rows+=len(ma)
        near+=int(matched.sum())
        if first_changed is None and not np.all(matched):
            first_changed=int(tick)
    return dict(common_actions=common_rows,noise_vectors_matching=near,
                max_axis_difference_tolerance_in_std=comparison_tolerance,
                first_noise_divergence_physics_tick=first_changed,
                first_active_lane_set_difference_physics_tick=first_active_set_change)


def compare_learner_batches(index,cache):
    """Compare pinned optimizer rows at identical physical lane and episode tick."""
    paths=[cache/("sealed-"+arm)/f"samples-{index}.npz" for arm in ("main","twin")]
    if not all(p.is_file() for p in paths):
        return None
    hashes=[digest(p) for p in paths]
    key=cache/("samples-pair-"+"-".join(hashes)+".json")
    if key.exists():
        return read(key)
    with np.load(paths[0],allow_pickle=False) as a,np.load(paths[1],allow_pickle=False) as b:
        if set(a.files)!=set(b.files) or not int(a["rollout_index"])==int(b["rollout_index"])==index:
            raise ValueError("Sample inventory or parent sequence disagrees")
        keys=[z["episode_tick"]*75+z["slot"] for z in (a,b)]
        if any(np.unique(idx).size!=idx.size for idx in keys):
            raise ValueError("Repeated physical lane/tick in optimizer batch")
        _,ii,jj=np.intersect1d(*keys,assume_unique=True,return_indices=True)
        changed_rows={}
        maximum={}
        for name in sorted(set(a.files)-{"rollout_index"}):
            x,y=a[name],b[name]
            changed_rows[name]=0
            max_abs=0.
            # Restrict temporary storage for depth histories (8 x 18 x 32).
            for start in range(0,len(ii),128):
                left=x[ii[start:start+128]]
                right=y[jj[start:start+128]]
                different=(left!=right).reshape(len(left),-1).any(axis=1)
                changed_rows[name]+=int(np.count_nonzero(different))
                if name in ("reward","advantage","returns") and different.any():
                    max_abs=max(max_abs,float(np.max(np.abs(left.astype(float)-right))))
            if name in ("reward","advantage","returns"):
                maximum[name]=max_abs
        result=dict(paths=list(map(str,paths)),sha256=hashes,rollout_index=index,
                    main_rows=len(keys[0]),twin_rows=len(keys[1]),common_lane_ticks=len(ii),
                    same_lane_tick_order=bool(np.array_equal(*keys)),
                    changed_rows_on_common_lane_ticks=changed_rows,max_abs_scalar_differences=maximum)
    key.write_text(json.dumps(result,allow_nan=False))
    return result


def weight_delta(a,b):
    left=torch.load(a,map_location="cpu",weights_only=True);right=torch.load(b,map_location="cpu",weights_only=True)
    result={}
    for group in ("actor","encoder","critic","log_std"):
        def tensors(c):
            if group=="log_std": return [c[group]]
            state=c["critic"] if group=="critic" else {k:v for k,v in c["mean_policy"].items() if k.startswith(group+".")}
            return [v for _,v in sorted(state.items())]
        chunks=[]
        for x,y in zip(tensors(left),tensors(right),strict=True):
            if y.shape != x.shape:
                if group!="critic" or x.shape!=(256,776) or y.shape!=(256,778): raise ValueError("Unexpected parameter expansion")
                x=torch.nn.functional.pad(x,(0,2))
            chunks.append((y-x).double().flatten())
        d=torch.cat(chunks)
        result[group]=dict(max_abs=float(d.abs().max()),rms=float(d.square().mean().sqrt()),changed_elements=int(torch.count_nonzero(d)))
    return result


def weight_for(root,index):
    for f in sorted((root/"drive-verified").glob(f"{index}-*.json")):
        rec=read(f)
        checkpoint=Path(rec["source"])
        if not checkpoint.is_file() or digest(checkpoint)!=rec["sha256"]:
            checkpoint=root/"training/trace-checkpoints"/(rec["sha256"]+".pt")
        if checkpoint.is_file() and digest(checkpoint)==rec["sha256"]==rec["remote_sha256"]:
            return checkpoint,rec["sha256"]
    # An intermediate checkpoint can rotate out before its twin finishes.
    # Its subsequent rollout receipt pins its exact bytes as the behavior parent.
    progress=root/"training/progress.jsonl"
    if progress.is_file():
        for line in progress.read_text().splitlines():
            if not line.endswith("}"):
                continue
            row=json.loads(line)
            if row.get("event")!="ppo_update" or row.get("ppo_updates")!=index+1:
                continue
            archive=row["episode_archive"]
            receipt=root/"training/partial-traces"/archive["receipt_path"]
            assert digest(receipt)==archive["receipt_sha256"]
            checksum=read(receipt)["checkpoint_sha256"]
            assert checksum==archive["checkpoint_sha256"]
            checkpoint=root/"training/trace-checkpoints"/(checksum+".pt")
            if checkpoint.is_file() and digest(checkpoint)==checksum:
                return checkpoint,checksum
    for f in (root/"training/rolling").glob("checkpoint-?.pt"):
        payload=torch.load(f,map_location="cpu",weights_only=True)
        if (payload["progress"]["ppo_updates"],payload["progress"]["checkpoint_sequence"])==(index,index):
            return f,digest(f)
    return None


def update_proof(root,index,event):
    parent=root/"training/trace-checkpoints"/(event["episode_archive"]["checkpoint_sha256"]+".pt")
    child=weight_for(root,index)
    if child is None or not parent.is_file():return None
    path,checksum=child
    assert digest(parent)==event["episode_archive"]["checkpoint_sha256"] and digest(path)==checksum
    after=torch.load(path,map_location="cpu",weights_only=True)
    before=torch.load(parent,map_location="cpu",weights_only=True)
    saved=after["progress"]
    original=before["progress"]
    step=saved["optimizer_steps"]-original["optimizer_steps"]
    assert saved["ppo_updates"]==index and original["ppo_updates"]==index-1 and step==event["optimizer_steps_this_update"]
    assert saved["optimizer_parent_sha256"]==PARENT_SHA256 and saved["optimizer_schedule"]=="official-split-adaptive-v4"
    adam_steps={}
    left,right=before["optimizer"],after["optimizer"]
    for previous,new in zip(left["param_groups"],right["param_groups"],strict=True):
        assert previous["role"]==new["role"]
        ds=[int(right["state"][j]["step"])-int(left["state"][i]["step"]) for i,j in zip(previous["params"],new["params"],strict=True)]
        assert ds and set(ds)=={step}
        adam_steps[new["role"]]=dict(tensors=len(ds),increment=step)
    result=dict(parent_sha256=digest(parent),checkpoint_sha256=checksum,optimizer_steps=step,adam_steps=adam_steps,
                transitions=saved["transitions"]-original["transitions"],actor_lr=event["learning_rate"],
                scale_lr=event["accepted_log_std_lr"],next_actor_lr=event["next_learning_rate"],next_scale_lr=event["next_log_std_lr"],
                exact_kl=event["post_update_exact_kl"],rejected_candidates=len(event["rejected_ppo_candidates"]),
                accepted_losses={k:event[k] for k in ("policy_loss","value_loss","entropy","symmetry_raw_mse",
                                  "symmetry_normalized_mse","symmetry_coefficient","grad_norm","ratio_clip_fraction")},
                seed=read(root/"training/manifest.json")["seed"],weight_delta=weight_delta(parent,path))
    result["rng_state_sha256"]={label:{k:sha256(payload[k].contiguous().numpy().tobytes()).hexdigest()
                               for k in ("torch_rng","cuda_rng")} for label,payload in (("parent",before),("child",after))}
    remote_path=root/"drive-verified"/f"{index}-{checksum}.json"
    if remote_path.is_file():
        rec=read(remote_path)
        acl=[(p.get("type"),p.get("role")) for p in rec["permissions"]]
        if (rec["remote_bytes"]!=rec["bytes"] or rec["bytes"]!=path.stat().st_size or
            rec["remote_sha256"]!=checksum or rec["sha256"]!=checksum or rec["shared"] is not False or
            rec["parent_ids"]!=["1hHCY_NFvawBSroW83tghn1i3vfk2iK7v"] or acl!=[("user","owner")]):
            raise ValueError("Drive receipt differs from pinned child or expected private folder")
        result["drive"]=dict(receipt=str(remote_path),receipt_sha256=digest(remote_path),
            bytes=rec["remote_bytes"],sha256=rec["remote_sha256"],verified_utc=rec["sha256_verified_utc"],
            parent_ids=rec["parent_ids"],shared=rec["shared"],permissions=acl)
    return result


def trainer_pids(root):
    active=[]
    for f in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv=[arg.decode(errors="replace") for arg in f.read_bytes().split(b"\0")]
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if "--output" in argv and any(a.endswith("stair_train.py") for a in argv):
            if argv[argv.index("--output")+1] == str(root/"training"):
                active.append(int(f.parent.name))
    return sorted(active)


def training_totals(training):
    """Pool raw event counts across sampled rollouts only, keeping frozen panels separate."""
    totals={}
    fields=("attempts","accepted_ticks","total_actions","reach","first_collision","first_stable",
            "second_stable","safe","ankle_limit_episodes","charged_ticks","additional_ticks",
            "extra_cost_actions","changed_cost_episodes","paid_cost","additional_cost")
    for arm in ("main","twin"):
        updates=[int(k) for k,v in training.items() if arm in v]
        if not updates:
            continue
        rows=[training[str(i)][arm] for i in sorted(updates)]
        summary={"updates":sorted(updates),"by_kind":{}}
        for kind in ("all","up","down","continuous"):
            data=[r["by_kind"][kind] for r in rows]
            group={k:sum(x[k] for x in data) for k in fields}
            group["outcomes"]=dict(sum((Counter(x["outcomes"]) for x in data),Counter()))
            group["mean_return"]=sum(x["mean_return"]*x["attempts"] for x in data)/group["attempts"]
            summary["by_kind"][kind]=group
        totals[arm]=summary
    return totals


def source_at_end_of_experiment(root,current_seal):
    """Follow signed predecessor hashes past principal upgrades made after both 323 panels."""
    seal=current_seal
    while seal.get("runtime_repair",{}).get("active_ppo_update",0)>max(STAGES):
        repair=seal["runtime_repair"]
        old=root/"runtime-revisions"/repair["previous_commit"]/"successor-attestation.json"
        if digest(old)!=repair["previous_attestation_sha256"]:
            raise ValueError("Archived pre-upgrade training program differs from its signed predecessor")
        seal=read(old)
        if seal["source_commit"]!=repair["previous_commit"]:
            raise ValueError("Archived training source revision disagrees with signed predecessor")
    return seal["source_commit"]


def report(main,twin,cache):
    cache.mkdir(parents=True,exist_ok=True)
    result=dict(training={},frozen={},end_state={},only_config_difference="Training reward includes all supported surfaces at risk for the ankle twin")
    historical=HERE.parent/"2026-12-13-isaac-optimizer-migration/ankle-ppo-pair.json"
    prior=read(historical)
    assert digest(historical)=="caea930f8f846c7a34223a76f733522890ea431bf10c971a142039439e810b86"
    result["previous_single_update"]=dict(report=str(historical),sha256=digest(historical),parent=prior["parent_sha256"],
          actor_lr=prior["shared_accepted_lr"],changed_ticks=prior["changed_physics_ticks"],
          changed_reward_rows=prior["changed_reward_rows"],cost_difference=prior["total_ankle_delta"],
          frozen_nominal={arm:{k:v[k] for k in ("attempts","reached","first_collision","safe","outcomes")}
                          for arm,v in prior["frozen_nominal"].items()})
    for label,r in (("main",main),("twin",twin)):
        if not (r/"successor-attestation.json").is_file():continue
        seal=verify(r)
        manifest=read(r/"training/manifest.json")
        assert seal["phase"]["parent_sha256"]==PARENT_SHA256 and manifest["seed"]==31001
        cfg=read(r/"adaptive-ppo-launch.json")
        assert cfg["run"]==r.name and cfg["parent_sha256"]==PARENT_SHA256
        expected="all-support-ankle-v1" if label=="twin" else "legacy"
        start=training_environment(r.name)
        assert start.get("G1_STAIR_REWARD_PROFILE","legacy")==expected
        if label=="twin":assert cfg["comparison_stop_update"]==323
        result["end_state"][label]=dict(launch_sha256=digest(r/"adaptive-ppo-launch.json"),attestation_sha256=digest(r/"successor-attestation.json"),
              source_commit=seal["source_commit"],phase=seal["phase"],active_trainers=trainer_pids(r),
              session={k:v for k,v in read(r/"training/session.json").items() if k in ("status","ppo_updates","checkpoint_sequence","optimizer_steps","transitions")}
              if (r/"training/session.json").exists() else None)
        if seal.get("runtime_repair"):
            result["end_state"][label]["signed_runtime_repair"]=seal["runtime_repair"]
        result["end_state"][label]["source_through_323"]=source_at_end_of_experiment(r,seal)
        for pid in result["end_state"][label]["active_trainers"]:
            try:
                items=Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
            except FileNotFoundError:
                continue
            # Do not read or emit unrelated environment values.
            keys=set(start)|{"G1_STAIR_REWARD_PROFILE"}
            observed={key:item.partition(b"=")[2].decode() for item in items
                      if (key:=item.partition(b"=")[0].decode(errors="ignore")) in keys}
            if any(observed.get(k)!=v for k,v in start.items()) or observed.get("G1_STAIR_REWARD_PROFILE","legacy")!=expected:
                raise ValueError("Live trainer environment disagrees with the signed program")
            result["end_state"][label]["observed_training_factors"]=observed

        events=[json.loads(line) for line in (r/"training/progress.jsonl").read_text().splitlines() if line.endswith("}")] if (r/"training/progress.jsonl").exists() else []
        for index in STAGES:
            rows=[e for e in events if e.get("event")=="ppo_update" and e["ppo_updates"]==index]
            if not rows:continue
            row,=rows
            if row["optimizer_steps_this_update"]!=20:raise ValueError("Mismatch in training budget")
            ar=row["episode_archive"];receipt=r/"training/partial-traces"/ar["receipt_path"]
            proof=cache/(ar["receipt_sha256"]+".json")
            if not proof.exists():
                data=archive_score(receipt,manifest)
                if data["profiles"]!=[expected]:raise ValueError("Incorrect ankle reward profile in gathered training data")
                proof.write_text(json.dumps(data,allow_nan=False))
            data=read(proof)
            assert data["receipt_sha256"]==ar["receipt_sha256"] and data["raw_sha256"]==ar["dataset_sha256"]
            summary={k:v for k,v in data.items() if k!="lanes"}
            summary["reset_roundoff_correction"]=read(receipt).get("reset_metadata",{}).get("reset_roundoff_correction")
            before_update=events[:events.index(row)]
            preceding_update=max((j for j,e in enumerate(before_update) if e.get("event")=="ppo_update"),default=-1)
            resumes=[e for e in before_update[preceding_update+1:] if e.get("event")=="resume"]
            if any(e["ppo_updates"]!=index-1 or e["checkpoint_sha256"]!=ar["checkpoint_sha256"] for e in resumes):
                raise ValueError("Collector resumed from a different behavior checkpoint")
            summary["process_resume_at_behavior_parent"]=dict(count=len(resumes),
                checkpoint_sha256=[e["checkpoint_sha256"] for e in resumes])
            summary["changed_lanes"]=[{k:l[k] for k in ("slot","kind","rise","going","additional_cost","additional_ticks","first_extra_tick") if k in l} for l in data["lanes"] if l["additional_ticks"]]
            summary["max_action_cost_reconstruction_error"]=max(l["max_action_cost_reconstruction_error"] for l in data["lanes"])
            summary["optimizer"]=update_proof(r,index,row)
            result["training"].setdefault(str(index),{})[label]=summary
        for index in (320,321,323):
            for mode,root in (("nominal",r/"fixed-evaluation-metrics/checkpoints"),("v5",r/"training/curriculum-evaluations/random-speed-entry-v5")):
                matches=list(root.glob(f"{index:08d}-*.json"))
                if not matches:continue
                path,=matches
                p=read(path)
                ar=p["summary"] if mode=="nominal" else p["raw"]
                receipt=r/p["receipt_path"] if mode=="nominal" else r/"training/partial-traces"/ar["receipt_path"]
                key=cache/("frozen-"+ar["receipt_sha256"]+".json")
                if not key.exists():key.write_text(json.dumps(frozen_score(receipt),allow_nan=False))
                data=read(key)
                assert data["receipt_sha256"]==ar["receipt_sha256"] and data["dataset_sha256"]==ar["dataset_sha256"]
                extra=cache/(ar["receipt_sha256"]+".json")
                if not extra.exists():
                    extra.write_text(json.dumps(archive_score(receipt,manifest),allow_nan=False))
                metrics=read(extra)
                assert metrics["mode"]=="student_mean" and metrics["seed"]==31001
                result["frozen"].setdefault(f"{index}-{mode}",{})[label]=dict(
                    panel={k:v for k,v in data.items() if k!="cells"},by_kind=metrics["by_kind"],
                    safe_cells=[{"slot":l["slot"],"course":l["course"],"rise_m":l["rise_m"],"going_m":l["going_m"]}
                                for l in data["cells"] if l["safe"]],
                    ankle_violations=metrics["ankle_violations"],profiles=metrics["profiles"])
    for idx,arms in result["training"].items():
        if set(arms)!={"main","twin"}: continue
        key=cache/("pair-v3-"+arms["main"]["receipt_sha256"]+"-"+arms["twin"]["receipt_sha256"]+".json")
        if not key.exists():key.write_text(json.dumps(snapshots(*(read(cache/(arms[l]["receipt_sha256"]+".json")) for l in ("main","twin"))),allow_nan=False))
        arms["comparison"]=read(key)
        batch_pair=compare_learner_batches(int(idx),cache)
        if batch_pair is not None:
            arms["comparison"]["optimizer_sample_batch"]=batch_pair
        x,y=weight_for(main,int(idx)),weight_for(twin,int(idx))
        if x is not None and y is not None:arms["comparison"]["weight_delta_between_children"]=weight_delta(x[0],y[0])
    for key,arms in result["frozen"].items():
        if set(arms)!={"main","twin"}:continue
        reports=[read(cache/(arms[l]["panel"]["receipt_sha256"]+".json")) for l in ("main","twin")]
        first,second=(r["lanes"] for r in reports)
        arms["comparison"]=dict(initial_matches={k:sum(x["start"][k]==y["start"][k] for x,y in zip(first,second,strict=True))
                                  for k in first[0]["start"]}, changed_termination=sum(x["outcome"]!=y["outcome"] for x,y in zip(first,second,strict=True)),
                                  changed_safe=sum(x["safe"]!=y["safe"] for x,y in zip(first,second,strict=True)),
                                  condition_pairs=paired_counts(first,second))
    same_weight={}
    reference=main.parent/"isaac-g1-official-stair-material-round1-v5"
    for mode in ("nominal","v5"):
        pair=result["frozen"].get("320-"+mode,{})
        if not pair:continue
        directory=(reference/"fixed-evaluation-metrics/checkpoints" if mode=="nominal"
                   else reference/"training/curriculum-evaluations/random-speed-entry-v5")
        index,=directory.glob("00000320-*.json")
        old=read(index)
        raw=old["summary"] if mode=="nominal" else old["raw"]
        receipt=(reference/old["receipt_path"] if mode=="nominal" else reference/"training/partial-traces"/raw["receipt_path"])
        record=cache/(raw["receipt_sha256"]+".json")
        if not record.exists():
            record.write_text(json.dumps(archive_score(receipt,read(reference/"training/manifest.json")),allow_nan=False))
        baseline=read(record)
        assert baseline["parent"]==PARENT_SHA256 and baseline["receipt_sha256"]==raw["receipt_sha256"] and baseline["raw_sha256"]==raw["dataset_sha256"]
        reps={"prior_round1":baseline}
        reps.update({a:read(cache/(pair[a]["panel"]["receipt_sha256"]+".json")) for a in ("main","twin") if a in pair})
        same_weight[mode]={"replicates": {a:dict(receipt=v["receipt"],receipt_sha256=v["receipt_sha256"],raw_sha256=v["raw_sha256"],by_kind=v["by_kind"]) for a,v in reps.items()}, "pairs":{}}
        for left,right in (("prior_round1","main"),("prior_round1","twin"),("main","twin")):
            if left not in reps or right not in reps:continue
            x,y=reps[left],reps[right]
            assert x["parent"]==y["parent"]==PARENT_SHA256 and x["behavior"]==y["behavior"]
            key=cache/("same-weight-v2-"+x["receipt_sha256"]+"-"+y["receipt_sha256"]+".json")
            if not key.exists():key.write_text(json.dumps(snapshots(x,y),allow_nan=False))
            same_weight[mode]["pairs"][left+"_to_"+right]=read(key)
    result["same_weight_320_repeats"]=same_weight
    result["sampled_rollout_totals"]=training_totals(result["training"])
    staging=main.parent/"g1-round2-successor-preparation"
    boundary_file=staging/"ankle-321-cold-boundary.json"
    resume_file=staging/"ankle-321-cold-resume.json"
    if boundary_file.is_file() and resume_file.is_file():
        boundary,resume=map(read,(boundary_file,resume_file))
        source_hash=boundary["source"]
        assert source_hash==resume["source"] and boundary["checkpoint"]==321
        assert resume["accepted_updates_322_before_restart"]==resume["completed_322_slots_before_restart"]==0
        assert boundary["old_worker"]==resume["previous_pid"]
        assert boundary["digest"]==resume["checkpoint_sha256"]==result["training"]["321"]["twin"]["optimizer"]["checkpoint_sha256"]
        for protocol in ("v5","nominal"):
            assert boundary[protocol]["receipt_sha256"]==result["frozen"]["321-"+protocol]["twin"]["panel"]["receipt_sha256"]
        result["matched_cold_collection_322"]=dict(boundary=str(boundary_file),boundary_sha256=digest(boundary_file),
            resume=str(resume_file),resume_sha256=digest(resume_file),source_commit=source_hash,
            twin_checkpoint_sha256=boundary["digest"],twin_completed_322_slots_before_restart=0,
            twin_accepted_322_updates_before_restart=0)
    if set(result["end_state"])=={"main","twin"}:
        configs=[read(r/"training/manifest.json") for r in (main,twin)]
        assert configs[0]["hyperparameters"]==configs[1]["hyperparameters"]
        assert result["end_state"]["main"]["source_through_323"]==result["end_state"]["twin"]["source_through_323"]
        def normalized(c):
            c=json.loads(json.dumps(c["continual"]))
            c.get("signal_factors",{}).pop("reward_profile",None)
            return c
        assert normalized(configs[0])==normalized(configs[1])
        twin_state=result["end_state"]["twin"]
        finished=(twin_state["session"] or {}).get("status")=="comparison_budget_reached"
        result["twin_budget_verified"]=bool(finished and twin_state["session"]["ppo_updates"]==323 and not twin_state["active_trainers"]
                and all(set(result["training"].get(str(i),{}))=={"main","twin","comparison"} for i in STAGES)
                and all(result["training"][str(i)][arm]["optimizer"] for i in STAGES for arm in ("main","twin"))
                and all(set(result["frozen"].get(f"323-{p}",{}))=={"main","twin","comparison"} for p in ("nominal","v5")))
    return result


def compact_report(evidence):
    """Keep denominators, raw provenance and all endpoint counts; full recomputation is available without --compact."""
    if not evidence.get("twin_budget_verified"):
        raise ValueError("The three-update experiment is still in progress")
    fields=("attempts","reach","first_collision","first_stable","second_stable","safe","ankle_limit_episodes","mean_return")
    def panel(v):
        native=v["panel"]
        return dict(sha256=native["checkpoint_sha256"],receipt=native["receipt"],raw_sha256=native["dataset_sha256"],
            by_course={k:[x[f] for f in fields] for k,x in v["by_kind"].items()},
            safe_cells=v["safe_cells"],terminal_reasons={k:x["outcomes"] for k,x in v["by_kind"].items()},
            ankle_joint_violations=v["ankle_violations"])
    result=dict(schema=1,seed=31001,parent=PARENT_SHA256,course_columns=fields,
        first_collision_denominator="both total attempts and reached first contacts are provided",
        additional_cost_definition="full support mask minus legacy, both reconstructed on the same accepted physics ticks",
        ankle_term=dict(physics_dt_s=.002,coefficient_per_s=-.2,support_min_bodyweight=.10,
            ankle_axes=["pitch","roll"],position_margin_fraction=.05,speed_margin_fraction=.20,
            aggregation="maximum clipped position or speed risk across eligible ankles per tick",
            main={"down":"approach platform","up":"first tread","continuous":"all supported surfaces"},
            twin="all supported surfaces"),
        study_change=evidence["only_config_difference"],historical_single_low_rate=evidence["previous_single_update"],
        cold_start=evidence["matched_cold_collection_322"],training_totals=evidence["sampled_rollout_totals"],
        end_state=evidence["end_state"],sidecar_finished_at_323=evidence["twin_budget_verified"],training={},frozen={},
        same_weight_320={})
    for mode,p in evidence["same_weight_320_repeats"].items():
        result["same_weight_320"][mode]=dict(
            replicates={arm:dict(receipt=v["receipt"],sha256=v["raw_sha256"],counts=[v["by_kind"]["all"][f] for f in fields])
                        for arm,v in p["replicates"].items()},
            pairs={k:dict(initial_matches=v["initial_matches"],changed_outcomes=v["changed_outcomes"],
                          entire_equal_lanes={f:x["entire_lane_matches"] for f,x in v["trajectories"].items()},
                          first_changed_physics_tick={f:x["first_changed_physics_tick"] for f,x in v["trajectories"].items()})
                   for k,v in p["pairs"].items()})
    for index,arms in evidence["training"].items():
        t={}
        for arm in ("main","twin"):
            v=arms[arm]
            t[arm]={k:v[k] for k in ("receipt","raw_sha256","parent","profiles","changed_lanes","optimizer",
                         "reset_roundoff_correction","process_resume_at_behavior_parent","max_action_cost_reconstruction_error")}
            t[arm]["by_course"]={k:[x[f] for f in fields] for k,x in v["by_kind"].items()}
            t[arm]["ankle_violations"]=v["ankle_violations"]
            t[arm]["actual_ankle_term"]={k:v["by_kind"]["all"][k] for k in ("accepted_ticks","total_actions","paid_cost",
                "charged_ticks","legacy_cost","all_support_cost","additional_ticks","extra_cost_actions","changed_cost_episodes")}
        p=arms["comparison"]
        t["matched_physics"]={k:p[k] for k in ("initial_matches","trajectories","changed_outcomes","sampled_noise",
                                             "weight_delta_between_children","optimizer_sample_batch")}
        result["training"][index]=t
    for key,arms in evidence["frozen"].items():
        pair=arms["comparison"]
        result["frozen"][key]=dict(main=panel(arms["main"]),twin=panel(arms["twin"]),
            matched_inputs=pair["initial_matches"],changed_termination=pair["changed_termination"],
            matched_counts=pair["condition_pairs"]["all"])
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main",type=Path,default=Path("/workspace/runs")/ROUND2)
    p.add_argument("--twin",type=Path,default=Path("/workspace/runs")/ANKLE)
    p.add_argument("--cache",type=Path,default=Path("/workspace/runs/g1-round2-ankle-comparison-cache"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--compact",action="store_true",help="Emit publication evidence after both 323 panels and the sidecar stop.")
    args=p.parse_args()
    torch.set_num_threads(2)
    data=report(args.main,args.twin,args.cache)
    if args.compact:
        data=compact_report(data)
    args.output.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
