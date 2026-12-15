"""Isolate the all-support ankle reward on the actual recovered-rate Round2 321 main rollout."""
import argparse
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"2026-12-13-isaac-round1"))
sys.path.insert(0,str(HERE.parents[2]))
os.environ.update(G1_STAIR_CRITIC_CONTEXT="heading-v1",G1_STAIR_SYMMETRY_PROFILE="mirror-v1",
                  G1_STAIR_SAFE_FINISH="1",G1_STAIR_SLIP_ESTIMATOR="material-displacement-v2",G1_STAIR_MATERIAL_PHASE="1")
from check_optimizer import FIELDS, array_hash, epoch_orders, fit_in_order, load, restore, train
from matched_fit import delta,groups,outputs
from simulation.isaaclab.stair_ankle_reward_trial import all_support_batch
from simulation.isaaclab.stair_ppo_optimizer import split_official_optimizer,SYMMETRY_MODE
from simulation.isaaclab.stair_round2_launch import PARENT_SHA256,ROUND2
from simulation.isaaclab.stair_symmetry import MIRROR
from score_ankle_pair import digest, read, verify

ROOT=Path("/workspace/runs")/ROUND2
CACHE=Path("/workspace/runs/g1-round2-ankle-comparison-cache/sealed-main")
SAMPLE="ed6ee845660f7f6b4c945c944f1ae67472a811432c31739683e7fc291616e3e0"


def run():
    seal=verify(ROOT)
    event,=[r for line in (ROOT/"training/progress.jsonl").read_text().splitlines()
            if line.endswith("}") and (r:=json.loads(line)).get("event")=="ppo_update" and r["ppo_updates"]==321]
    files=[ROOT/"training/trace-checkpoints"/(PARENT_SHA256+".pt"),CACHE/"checkpoint-321.pt",CACHE/"samples-321.npz"]
    assert [digest(x) for x in files]==[PARENT_SHA256,"ea506e709d1ad968047dbf88585fe5c5dac876c3aabf28deb17b12a64a27c395",SAMPLE]
    parent,native=load(files[0]),load(files[1])
    ar=event["episode_archive"]
    receipt=ROOT/"training/partial-traces"/ar["receipt_path"]
    m=read(receipt);path=receipt.parent/m["dataset"]["path"]
    assert digest(receipt)==ar["receipt_sha256"] and digest(path)==ar["dataset_sha256"] and ar["checkpoint_sha256"]==PARENT_SHA256
    fields=(*FIELDS,"accepted_tick","next_value","reward")
    with np.load(files[2],allow_pickle=False) as z:
        assert int(z["rollout_index"])==321
        batch={k:torch.from_numpy(z[k]) for k in fields}
    updated,signal=all_support_batch(batch,receipt,read(ROOT/"training/manifest.json")["joints"])
    ids=np.stack((batch["episode_tick"].numpy(),batch["slot"].numpy()),axis=1).astype("<i8")
    with np.load(path,allow_pickle=False) as raw:
        ix=np.lexsort((raw["action_slot"],raw["action_episode_tick"]))
        assert np.array_equal(ids,np.stack((raw["action_episode_tick"][ix],raw["action_slot"][ix]),axis=1))
        assert np.array_equal(batch["raw_action"].numpy(),raw["action_raw_action"][ix])
    seed,begin=struct.unpack("<QQ",parent["cuda_rng"].numpy().tobytes())
    cseed,end=struct.unpack("<QQ",native["cuda_rng"].numpy().tobytes())
    start=begin+4*len(train.collected_decisions(batch))
    orders,ties,expected_end=epoch_orders(seed,start,len(ids),5)
    assert seed==cseed==31001 and expected_end==end
    def model():
        n,c,s,opt=restore(parent)
        split_official_optimizer(opt,n,c,s,fresh=False,mode=SYMMETRY_MODE,symmetry_profile=MIRROR)
        return n,c,s,opt
    models={}
    ppo={}
    gradient={}
    native_out=outputs(restore(native),batch)
    for label,used in (("main",batch),("counterfactual_ankle",updated)):
        models[label]=model()
        n,c,s,opt=models[label]
        first=torch.from_numpy(orders[0]).tensor_split(train.MINIBATCHES)[0]
        adv=used["advantage"]; adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
        policy=train.distribution(n,s,used,first)
        ratio=(policy.log_prob(used["raw_action"][first])-used["old_log_prob"][first]).exp()
        surrogate=-torch.minimum(ratio*adv[first],ratio.clamp(1-train.CLIP,1+train.CLIP)*adv[first]).mean()
        gradients=torch.autograd.grad(surrogate,[*n.parameters(),s])
        gradient[label]=torch.cat([x.detach().double().flatten() for x in gradients])
        fit,hashes=fit_in_order(models[label],used,ids,orders)
        assert hashes==[array_hash(ids[o]) for o in orders]
        ppo[label]={k:fit[k] for k in ("optimizer_steps","post_update_exact_kl","learning_rate","accepted_log_std_lr",
                       "policy_loss","value_loss","symmetry_normalized_mse","rejected_ppo_candidates")}
    d=gradient["main"]-gradient["counterfactual_ankle"]
    base=outputs(models["main"],batch)
    alternate=outputs(models["counterfactual_ankle"],batch)
    return dict(scope="Exact same Round2 main 321 batch, weights, v4 optimizer, 778-column critic, seed and reconstructed native minibatch order. Only reward/GAE/value targets change. This fitted comparison is CPU-only; the live twin has separate trajectories.",
                source_commit=seal["source_commit"],attestation_sha256=digest(ROOT/"successor-attestation.json"),
                seed=seed,transitions=len(ids),lanes=len(m["lanes"]),source_files={str(p):digest(p) for p in files},
                receipt=str(receipt),receipt_sha256=digest(receipt),raw_sha256=digest(path),terminal_outcomes=event["episode_outcomes"],
                identical_epoch_transition_hashes=[array_hash(ids[o]) for o in orders],tied_sort_keys=ties,signal=signal,
                gradient_first_minibatch=dict(rows=len(orders[0])//4+int(len(orders[0])%4>0),control_l2=gradient["main"].norm().item(),
                                              difference_l2=d.norm().item(),relative_difference=(d.norm()/gradient["main"].norm()).item()),
                ppo=ppo,between_child_weight_deltas=groups(models["main"],models["counterfactual_ankle"]),
                between_child_joint_mean_delta=delta(base[0],alternate[0]),between_child_critic_prediction_delta=delta(base[1],alternate[1]),
                native_kl=event["post_update_exact_kl"],cpu_main_vs_native_joint_mean_delta=delta(base[0],native_out[0]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    result=run()
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
