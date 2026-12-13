"""CPU-only, one joint PPO update from the shared warmed material PPO314 state."""
from collections import Counter
from copy import deepcopy
from hashlib import file_digest, sha256
import json
from pathlib import Path
import struct
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

from replay_order import epoch_orders
from simulation.isaaclab import stair_train as tr
from simulation.isaaclab.stair_ppo_optimizer import restore_ppo_optimizer

ROOT = Path("/workspace/runs/isaac-g1-official-stair-ft-v1-material-v2")
DIR = ROOT/"optimizer-migration-v2"
FILE = "first-joint-sequence-315-samples.npz"
DIGEST = "2c90ca7829088f27fe0cf257a82aa08d4f32c9c172ee007b17debe65075596a1"
PARENT = "47525e64db27f99a213ceea5f26f201dc9c9b3c492bc13e3df9dedd6fe7af8bf"
CHILD = "5c5b0a832d488e45ffcb8a572df7501cb88c97d3dd15d301f69cbf1a76c037c6"
RECEIPT = "533f83dcccfbe430e89e5a0d80af78baf094768524c4c6898ab2133844d6cdfa"


def file_hash(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def array_hash(data):
    if isinstance(data, torch.Tensor):
        data = data.detach().numpy()
    return sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def restore(saved):
    net, critic = tr.StairMeanPolicy(), tr.make_critic("cpu")
    net.load_state_dict(saved["mean_policy"])
    critic.load_state_dict(saved["critic"])
    scale = torch.nn.Parameter(saved["log_std"].clone())
    opt = torch.optim.Adam([*net.parameters(), *critic.parameters(), scale])
    restore_ppo_optimizer(opt, deepcopy(saved["optimizer"]), net, critic, scale)
    return net, critic, scale, opt


def parameters(model):
    actor, critic, scale, _ = model
    return dict(list(actor.named_parameters()) + [("critic."+k,v) for k,v in critic.named_parameters()] + [("log_std",scale)])


def moment_proof(model):
    opt = model[-1]
    return {name:{k:array_hash(x) for k,x in opt.state[p].items()} for name,p in parameters(model).items()}


def old_layout(model, original):
    # Match native historical options. Reuse live parameter objects and their warmed, name-mapped moments.
    target = model[-1]
    old, = original["optimizer"]["param_groups"]
    assert "schedule" not in old and old["lr"] == 4.6875e-7
    params = list(parameters(model).values())
    assert len(params) == len(old["params"]) == len(target.state) == 23
    options = {k:v for k,v in old.items() if k != "params"}
    target.param_groups[:] = [dict(options, params=params)]


def delta(x,y):
    d=(x-y).detach().double()
    return dict(max_abs=float(d.abs().max()),rms=float(d.square().mean().sqrt()))


def groups(x,y):
    a,b=parameters(x),parameters(y)
    return {g:delta(torch.cat([t.detach().flatten() for k,t in a.items() if k.split(".")[0]==g]),
                    torch.cat([t.detach().flatten() for k,t in b.items() if k.split(".")[0]==g]))
            for g in ("actor","encoder","critic","log_std")}


@torch.no_grad()
def outputs(model,batch):
    net,critic,scale,_=model
    policy,values=[],[]
    for part in torch.arange(len(batch["returns"])).split(512):
        policy.append(tr.distribution(net,scale,batch,part).mean)
        values.append(critic(batch["critic_input"][part]).flatten())
    return torch.cat(policy),torch.cat(values),scale.exp().detach().clone()


def metrics(parent, child, ret):
    m0,v0,s0=parent;m1,v1,s1=child
    mu,s0,s1=(x.double() for x in (m1-m0,s0,s1))
    mean=(mu.square()/(2*s1.square())).sum(1).mean()
    ratio=(s0/s1).log()
    variance=.5*(torch.expm1(2*ratio)-2*ratio).sum()
    expvar=lambda p:float(1-(ret-p).var(unbiased=False)/ret.var(unbiased=False))
    return dict(gaussian_kl=dict(total=float(mean+variance),mean_shift=float(mean),scale=float(variance)),
                action_mean_delta=delta(m1,m0),critic_prediction_delta=delta(v1,v0),
                scale_delta=delta(s1,s0),critic_target_mse=float((v1-ret).square().mean()),
                critic_explained_variance=expvar(v1),std_mean=float(s1.mean()),std_min=float(s1.min()),std_max=float(s1.max()))


def fit(model,batch,orders,identities):
    original_fit=tr.fit_ppo
    attempts=[]
    def candidate(net,critic,scale,opt,b,order,adv,*rest):
        assert b is batch and torch.equal(order,torch.arange(len(order)))
        ix=[]
        def draw(n,device):
            assert n==len(order) and device.type=="cpu"
            perm=orders[len(ix)]
            ix.append(array_hash(identities[perm]))
            return torch.from_numpy(perm)
        attempts.append(ix)
        with patch.object(torch,"randperm",draw):
            return original_fit(net,critic,scale,opt,b,order,adv,*rest)
    with patch.object(tr,"fit_ppo",candidate):
        result=tr.ppo_update(*model,batch)
    assert result["optimizer_steps"]==20 and len(attempts[-1])==5
    return result,attempts


def main(out):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tr.ROOT, text=True).strip()
    if revision != "de4d014e502048f32251be392e0a823913a1fde6" or torch.version.git_version != "134179474539648ba7dee1317959529fbd0e7f89":
        raise ValueError("Native PPO or PyTorch revision differs from the measured deployment.")
    names=[DIR/FILE,DIR/"child-sequence-314.pt",DIR/"child-sequence-315.pt"]
    assert [file_hash(p) for p in names]==[DIGEST,PARENT,CHILD]
    saved,native=[torch.load(p,map_location="cpu",weights_only=True) for p in names[1:]]
    original_path=DIR/"checkpoint-311.pt"
    assert file_hash(original_path)=="4be5dd4497146400c4e69d8a6cd3299f115b48344fe0825f089d2db045c4fc8f"
    original=torch.load(original_path,map_location="cpu",weights_only=True)
    fields=("body_history","depth_history","critic_input","raw_action","old_log_prob","value","advantage","returns","slot","episode_tick","terminal")
    with np.load(names[0],allow_pickle=False) as z:
        assert int(z["rollout_index"])==315
        batch={k:torch.from_numpy(z[k]) for k in fields}
    receipt=ROOT/"training/partial-traces/all-rollouts"/RECEIPT/"receipt.json"
    info=json.loads(receipt.read_bytes())
    raw=receipt.parent/info["dataset"]["path"]
    assert file_hash(receipt)==RECEIPT and info["checkpoint_sha256"]==PARENT and file_hash(raw)==info["dataset"]["sha256"]
    ids=np.stack((batch["episode_tick"].numpy(),batch["slot"].numpy()),axis=1).astype("<i8")
    assert len(ids)==16599==len(np.unique(ids,axis=0)) and len(np.unique(ids[:,1]))==75
    with np.load(raw,allow_pickle=False) as z:
        ix=np.lexsort((z["action_slot"],z["action_episode_tick"]))
        assert np.array_equal(np.stack((z["action_episode_tick"][ix],z["action_slot"][ix]),axis=1),ids)
        assert np.array_equal(z["action_raw_action"][ix],batch["raw_action"].numpy())
        stored_means=torch.from_numpy(z["action_behavior_mean"][ix])
    seed,offset=struct.unpack("<QQ",saved["cuda_rng"].numpy().tobytes())
    cseed,end=struct.unpack("<QQ",native["cuda_rng"].numpy().tobytes())
    decisions=len(tr.collected_decisions(batch))
    assert seed==cseed==31001 and decisions==1200
    # 29 normals per active lane; every decision fits one 4-word reservation per thread.
    start=offset+4*decisions
    orders,ties,predicted_end=epoch_orders(seed,start,len(ids),5)
    assert predicted_end==end
    base=restore(saved);a=restore(saved);b=restore(saved);observed=restore(native)
    assert a[-1].param_groups[0]["warmup_remaining"]==0
    old_layout(b,original)
    moments=moment_proof(base)
    assert len(moments)==23 and all(set(x)=={"step","exp_avg","exp_avg_sq"} for x in moments.values())
    assert moment_proof(a)==moment_proof(b)==moments
    base_out=outputs(base,batch)
    for model in (a,b):
        assert all(torch.equal(x,y) for x,y in zip(base_out,outputs(model,batch)))
        assert all(x["max_abs"]==0 for x in groups(base,model).values())
    ret=batch["returns"]
    metadata=dict(native_ppo_revision=revision,physics_updates=0,cpu_threads=torch.get_num_threads(),parent=str(names[1]),parent_sha256=PARENT,native_child=str(names[2]),native_sha256=CHILD,samples=str(names[0]),sample_sha256=DIGEST,rows=len(ids),lanes=75,epochs=5,minibatches_per_epoch=4,physical_receipt=str(receipt),receipt_sha256=RECEIPT,physical_dataset_sha256=info["dataset"]["sha256"],historical_optimizer_config_source=str(original_path),
        transition_id_order_sha256=array_hash(ids),advantage_sha256=array_hash(batch["advantage"]),value_targets_sha256=array_hash(ret),normalized_advantage_sha256=array_hash((batch["advantage"]-batch["advantage"].mean())/(batch["advantage"].std(unbiased=False)+1e-8)),
        parent_actor_output_sha256=array_hash(base_out[0]),parent_critic_output_sha256=array_hash(base_out[1]),parent_critic_delta_vs_archive=delta(base_out[1],batch["value"]),parent_actor_delta_vs_archive=delta(base_out[0],stored_means),
        parent_critic_target_mse=float((base_out[1]-ret).square().mean()),parent_explained_variance=metrics(base_out,base_out,ret)["critic_explained_variance"],
        all_23_parameter_moments_shared=True,moment_sha256=sha256(json.dumps(moments,sort_keys=True).encode()).hexdigest(),
        rng=dict(torch=torch.__version__,git=torch.version.git_version,seed=seed,pre_rollout_offset=offset,post_collection_offset=start,post_fit_offset=end,decision_samples=decisions,duplicate_key_islands=ties,epoch_transition_id_sha256=[array_hash(ids[p]) for p in orders]))
    (out/"source.json").write_text(json.dumps(metadata,indent=2)+'\n')
    print('archive and optimizer initialization verified',flush=True)
    results={}; ends={}
    for role,model in (("adaptive",a),("legacy",b)):
        initial_lrs=[g["lr"] for g in model[-1].param_groups]
        initial_steps={n:int(model[-1].state[p]["step"]) for n,p in parameters(model).items()}
        stats,attempts=fit(model,batch,orders,ids)
        final_steps={n:int(model[-1].state[p]["step"]) for n,p in parameters(model).items()}
        assert all(final_steps[n]-v==20 for n,v in initial_steps.items())
        assert attempts[-1]==metadata["rng"]["epoch_transition_id_sha256"]
        end_output=outputs(model,batch);ends[role]=end_output
        res=dict(initial_lrs=initial_lrs,initial_adam_steps=dict(Counter(initial_steps.values())),final_adam_steps=dict(Counter(final_steps.values())),ppo=stats,epoch_transition_id_sha256_by_candidate=attempts,
                 parameter_changes=groups(base,model),**metrics(base_out,end_output,ret))
        results[role]=res
        torch.save(dict(mean_policy=model[0].state_dict(),critic=model[1].state_dict(),log_std=model[2].detach(),optimizer=model[-1].state_dict(),parent_sha256=PARENT,sample_sha256=DIGEST),out/(role+".pt"))
        res["cpu_child_sha256"]=file_hash(out/(role+".pt"))
        (out/(role+".json")).write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
        print(role,stats["post_update_exact_kl"],stats["rejected_ppo_candidates"],flush=True)
    native_obs=outputs(observed,batch)
    observed_stats=json.loads((DIR/"live-optimizer-proof.json").read_bytes())["children"][-1]["ppo"]
    check=dict(parameters=groups(a,observed),action=delta(ends["adaptive"][0],native_obs[0]),critic=delta(ends["adaptive"][1],native_obs[1]),exploration=delta(ends["adaptive"][2],native_obs[2]),
               rejected_stored=observed_stats["rejected_ppo_candidates"],exact_kl_stored=observed_stats["post_update_exact_kl"],
               exact_kl_delta=results["adaptive"]["ppo"]["post_update_exact_kl"]-observed_stats["post_update_exact_kl"],native_metrics=metrics(base_out,native_obs,ret))
    check["action_update_rms_relative_error"] = (check["action"]["rms"] /
            delta(native_obs[0],base_out[0])["rms"])
    check["action_update_cosine"] = torch.nn.functional.cosine_similarity(
        (native_obs[0]-base_out[0]).flatten().double(),
        (ends["adaptive"][0]-base_out[0]).flatten().double(),dim=0).item()
    cpu_rejected=results["adaptive"]["ppo"]["rejected_ppo_candidates"]
    native_rejected=observed_stats["rejected_ppo_candidates"]
    assert [r["discarded_minibatches"] for r in cpu_rejected]==[r["discarded_minibatches"] for r in native_rejected]==[2,20]
    assert [r["reason"] for r in cpu_rejected]==[r["reason"] for r in native_rejected]
    assert results["adaptive"]["ppo"]["learning_rate"]==observed_stats["learning_rate"]
    assert results["adaptive"]["ppo"]["accepted_log_std_lr"]==observed_stats["accepted_log_std_lr"]
    assert torch.equal(base[2],torch.nn.Parameter(saved["log_std"]))
    assert not torch.cuda.is_initialized()
    (out/"result.json").write_text(json.dumps(dict(source=metadata,arms=results,cpu_adaptive_vs_native=check),indent=2,allow_nan=False)+'\n')
    print("native versus CPU",check["action"],check["critic"],check["parameters"],flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
