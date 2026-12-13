"""Compare policy and exploration LR backtracking on sealed material PPO updates, CPU only."""
import argparse
import json
from pathlib import Path
import struct
from unittest.mock import patch
import numpy as np
import torch
from torch.distributions import Independent, Normal
from matched_fit import ROOT, DIR, FILE, DIGEST, PARENT, CHILD, RECEIPT, array_hash, file_hash, outputs, restore
from replay_order import epoch_orders
from simulation.isaaclab import stair_train as train


def read(path):
    return json.loads(path.read_bytes())


def checkpoint(path):
    return torch.load(path,weights_only=True,map_location="cpu")


def native_history(root):
    by_update={}
    fields=("proposed_policy_lr","learning_rate","accepted_log_std_lr","next_learning_rate","next_log_std_lr",
            "post_update_exact_kl","rejected_ppo_candidates","optimizer_steps_this_update")
    files=sorted((root/"training").glob("progress*.jsonl"),key=lambda x:x.stat().st_mtime)
    for p in files:
        for line in p.open():
            row=json.loads(line)
            if row.get("optimizer_schedule")=="official-split-adaptive-v2" and not row.get("critic_only",True) and "proposed_policy_lr" in row:
                by_update[row["ppo_updates"]]={k:row[k] for k in fields}
    return by_update


def experiment(index, parent_file, child_file, samples, receipt, hashes, extra):
    assert [file_hash(x) for x in (parent_file,child_file,samples,receipt)] == hashes
    info=read(receipt)
    assert info["checkpoint_sha256"]==hashes[0] and info["policy_mode"]=="ppo_sample" and len(info["lanes"])==75
    raw=receipt.parent/info["dataset"]["path"]
    assert file_hash(raw)==info["dataset"]["sha256"]
    parent,child=checkpoint(parent_file),checkpoint(child_file)
    assert [x["progress"]["ppo_updates"] for x in (parent,child)]==[index-1,index]
    accepted=child["progress"]["optimizer_last_update"]
    history=native_history(ROOT)
    assert accepted["rejected_ppo_candidates"]==history[index]["rejected_ppo_candidates"]
    assert child["progress"]["optimizer_steps"]-parent["progress"]["optimizer_steps"]==20
    names=("body_history","depth_history","critic_input","raw_action","old_log_prob","value","advantage","returns","slot","episode_tick","terminal")
    with np.load(samples,allow_pickle=False) as z:
        assert int(z["rollout_index"])==index
        batch={k:torch.from_numpy(z[k]) for k in names}
    n=len(batch["returns"])
    assert n==child["progress"]["transitions"]-parent["progress"]["transitions"]
    ids=np.stack((batch["episode_tick"].numpy(),batch["slot"].numpy()),axis=1).astype("<i8")
    with np.load(raw,allow_pickle=False) as z:
        ix=np.lexsort((z["action_slot"],z["action_episode_tick"]))
        assert np.array_equal(np.stack((z["action_episode_tick"][ix],z["action_slot"][ix]),axis=1),ids)
        assert np.array_equal(z["action_raw_action"][ix],batch["raw_action"].numpy())
    seed,begin=struct.unpack("<QQ",parent["cuda_rng"].numpy().tobytes())
    seed2,end=struct.unpack("<QQ",child["cuda_rng"].numpy().tobytes())
    assert seed==seed2==31001
    decisions=len(train.collected_decisions(batch))
    orders,ties,predicted_end=epoch_orders(seed,begin+4*decisions,n,5)
    assert predicted_end==end
    base=restore(parent)
    nominal=base[-1].param_groups[0]["lr"]
    scale=base[-1].param_groups[2]["lr"]
    assert scale==.001 and base[-1].param_groups[0]["warmup_remaining"]==0
    start_m,_,start_s=outputs(base,batch)
    rows=torch.arange(n)
    advantage=batch["advantage"]
    advantage=(advantage-advantage.mean())/(advantage.std(unbiased=False)+1e-8)
    # Evaluate the same Gaussian and the projected mean-only / scale-only distributions.
    def measure(model,part):
        m0,s0=start_m[part],start_s
        with torch.no_grad():
            m1=torch.cat([train.distribution(model[0],model[2],batch,p).mean for p in part.split(512)])
            s1=model[2].exp()
            a=batch["raw_action"][part]; old_lp=batch["old_log_prob"][part]
            def empirical(mu,sigma):
                lp=Independent(Normal(mu,sigma),1).log_prob(a)-old_lp
                return float(torch.expm1(lp).sub(lp).mean())
            analytic_mean=float(((m1.double()-m0.double()).square()/(2*s1.double().square())).sum(1).mean())
            log_ratio=(s0.double()/s1.double()).log()
            analytic_scale=float(.5*(torch.expm1(2*log_ratio)-2*log_ratio).sum())
            return dict(rows=len(part), exact_full=analytic_mean+analytic_scale,exact_mean_addend=analytic_mean,exact_scale_addend=analytic_scale,
                        exact_projected_mean_only=float(((m1.double()-m0.double()).square()/(2*s0.double().square())).sum(1).mean()),
                        exact_projected_scale_only=analytic_scale, empirical_full=empirical(m1,s1),
                        empirical_projected_mean_only=empirical(m1,s0),empirical_projected_scale_only=empirical(m0,s1))
    results=[]
    factors = [(1.,1.),(.5,.5),(.25,.25),(1.,.5),(1.,.25),(.5,1.),(.25,1.),(.5,.25),(.25,.5)]
    if extra:
        factors = [(1.,.125),(1.,.0625),(1.,0.),(0.,1.)]
    for pf,sf in factors:
        m=restore(parent); opt=m[-1]
        opt.param_groups[0]["lr"]=nominal*pf
        opt.param_groups[2]["lr"]=scale*sf
        order=iter(orders);seen=[]
        def draw(count,device):
            assert count==n and device.type=="cpu"
            permutation=next(order);seen.append(array_hash(ids[permutation]))
            return torch.from_numpy(permutation)
        rejected=None
        with patch.object(torch,"randperm",draw):
            try:
                stats=train.fit_ppo(*m,batch,rows,advantage)
                steps=stats["optimizer_steps"]
                assert steps==20
            except train.MinibatchKLRejected as e:
                steps=e.completed_steps
                part=torch.from_numpy(orders[steps//4]).tensor_split(4)[steps%4]
                rejected=measure(m,part)
                assert abs(rejected["empirical_full"]-e.kl)<1e-5
                rejected["native_batch_shape_empirical_kl"]=e.kl
        full=measure(m,rows)
        reason="minibatch_kl" if rejected is not None else ("full_rollout_kl" if full["exact_full"]>train.TARGET_KL else "accepted")
        trials=dict(policy_factor=pf,scale_factor=sf,policy_lr=nominal*pf,scale_lr=scale*sf,critic_lr=opt.param_groups[1]["lr"],completed_steps=steps,
                    outcome=reason,semantic="Full-batch KL and projected terms scored on tentative weights at the gate.",
                    full_panel=full,rejected_minibatch=rejected)
        results.append(trials)
        print(index,pf,sf,reason,steps,full["exact_mean_addend"],full["exact_scale_addend"],flush=True)
    live=measure(restore(child),rows)
    assert abs(live["exact_full"]-accepted["post_update_exact_kl"])<1e-5
    return dict(update=index,source_files={k:dict(path=str(p),sha256=h) for k,p,h in zip(("parent","child","samples","receipt"),(parent_file,child_file,samples,receipt),hashes)},raw_sha256=info["dataset"]["sha256"],
                rows=n,lanes=75,epoch_transition_id_sha256=[array_hash(ids[x]) for x in orders],normalized_advantage_sha256=array_hash(advantage),seed=seed,decisions=decisions,predicted_child_offset=predicted_end,actual_child_offset=end,duplicate_key_islands=ties,
                existing_rates=[nominal,.0003,scale], native_outcome=accepted,native_accepted_exact_decomposition=live,grid=results)


def main(work,extra=False):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    rp=ROOT/"training/partial-traces/all-rollouts"
    runs=[(315,DIR/"child-sequence-314.pt",DIR/"child-sequence-315.pt",DIR/FILE,rp/RECEIPT/"receipt.json",[PARENT,CHILD,DIGEST,RECEIPT])]
    d=work/"native317"
    h=["f184c4000be5a0425f712c0b033e9bac34a2a0bdfa69b8989b25b05cf2da1820","3d8137ed622c282763f9aca61e341a0e2c51a620fb218bd36f4f58069c329c60","1af5eed48e6930d52676e14c51b4cf778bc9fb6ea18a3c25cfd812b94f1a929f","bf0d0acedff4fdb95c6519ae4d70caed0ac11d144273e69405238300a27ec7e4"]
    runs.append((317,d/"checkpoint-0.pt",d/"checkpoint-1.pt",d/"samples.npz",rp/h[-1]/"receipt.json",h))
    results={}
    for args in runs:
        result=experiment(*args,extra)
        results[str(args[0])]=result
        suffix="-extra" if extra else ""
        (work/f"result-{args[0]}{suffix}.json").write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    history={p.name:native_history(p) for p in (ROOT.with_name("isaac-g1-official-stair-ft-v1"),ROOT)}
    assert not torch.cuda.is_initialized()
    (work/("results-extra.json" if extra else "results.json")).write_text(json.dumps(dict(full_kl_limit=.01,minibatch_empirical_limit=.025,run_history=history,experiments=results),indent=2,allow_nan=False)+'\n')


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("work",type=Path);p.add_argument("--extra",action="store_true")
    args=p.parse_args()
    main(args.work,args.extra)
