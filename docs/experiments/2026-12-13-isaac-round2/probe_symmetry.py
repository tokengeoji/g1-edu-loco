"""CPU matched 320-to-321 native PPO replay and model equivariance check on the sealed v5 parent data."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"2026-12-13-isaac-round1"))
from check_optimizer import FIELDS, array_hash, epoch_orders, file_hash, fit_in_order, load, restore, train
from check_collection_rng import verify as verify_actions
from matched_fit import delta, groups, outputs
from simulation.isaaclab.stair_policy import CONTRACT, _contract_rows
from simulation.isaaclab.stair_ppo_optimizer import MODE, SYMMETRY_MODE, split_official_optimizer
from simulation.isaaclab.stair_symmetry import MIRROR, mirror_settings, stair_mirror

ROOT=Path("/workspace/runs/isaac-g1-official-stair-material-round1-v5/training")
PINS=Path("/workspace/runs/g1-round2-mirror-validation")
PARENT="f552d92d07ee300bd1702bb73901ee6442a5754617c164aee98a5d9db538d261"
CHILD="b87284642c34710ab0cc31e82d6d548009ec6093a04c8af10ffd7dbf0f5e4521"
SAMPLES="3827777863e8c02970b3365a6100d83b97e4d43beab0dec24a210d1721a285c2"
RECEIPT="db70d9939890cc7b861081cf1c3024a4500ce1ed13a7c3ea8c4f700bf4f632a7"
RAW="2e185f1b763c470b19fbb7897fe0c87ff69654a83b7f03b7d15aea1df7555d86"


@torch.no_grad()
def defect(model,batch,behavior_sigma):
    net=model[0]
    mirror=stair_mirror(torch.device("cpu"),torch.float32)
    rows=[]
    for b,d in zip(batch["body_history"].split(256),batch["depth_history"].split(256),strict=True):
        mb,md=mirror.observation(b,d)
        rows.append(net(mb,md)-mirror.action(net(b,d)))
    defects=torch.cat(rows).double()
    normalized=defects/(mirror.action_scale.abs()*behavior_sigma[mirror.index]).double()
    joints=sorted(_contract_rows().values(),key=lambda r:int(r["actor_index"]))
    return dict(raw_mse=defects.square().mean().item(), normalized_mse=normalized.square().mean().item(),
                raw_rms=defects.square().mean().sqrt().item(), max_absolute=defects.abs().max().item(),
                per_joint_raw_rms=dict(zip([j["item"] for j in joints],defects.square().mean(0).sqrt().tolist(),strict=True)))


def run():
    files=[PINS/"parent-320.pt",PINS/"child-321.pt",PINS/"samples-321.npz",ROOT/"partial-traces/all-rollouts"/RECEIPT/"receipt.json"]
    assert [file_hash(p) for p in files]==[PARENT,CHILD,SAMPLES,RECEIPT]
    parent,child=map(load,files[:2])
    receipt=json.loads(files[3].read_bytes())
    raw=files[3].parent/receipt["dataset"]["path"]
    assert file_hash(raw)==RAW and receipt["dataset"]["sha256"]==RAW and receipt["checkpoint_sha256"]==PARENT
    assert receipt["run_id"].endswith("/rollout-00000321-primary") and len(receipt["lanes"])==75
    with np.load(files[2],allow_pickle=False) as z:
        assert int(z["rollout_index"])==321
        batch={k:torch.from_numpy(z[k]) for k in FIELDS}
    ids=np.stack((batch["episode_tick"].numpy(),batch["slot"].numpy()),axis=1).astype("<i8")
    with np.load(raw,allow_pickle=False) as z:
        order=np.lexsort((z["action_slot"],z["action_episode_tick"]))
        assert np.array_equal(ids,np.stack((z["action_episode_tick"][order],z["action_slot"][order]),axis=1))
        assert np.array_equal(z["action_raw_action"][order],batch["raw_action"].numpy())
    seed,begin=struct.unpack("<QQ",parent["cuda_rng"].numpy().tobytes())
    cseed,end=struct.unpack("<QQ",child["cuda_rng"].numpy().tobytes())
    start=begin+4*len(train.collected_decisions(batch))
    (PINS/"source.json").write_text(json.dumps(dict(physical_receipt=str(files[3]), physical_dataset_sha256=RAW,
           parent=str(files[0]),rng=dict(seed=seed,pre_rollout_offset=begin,post_collection_offset=start))))
    sample_proof=verify_actions(PINS)
    orders,ties,last=epoch_orders(seed,start,len(ids),5)
    assert seed==cseed==31001 and last==end
    base=restore(parent)
    real=restore(child)
    # Each fit uses the same parent critic width. New heading features require native successor trajectories.
    obs=outputs(real,batch)
    sigma=parent["log_std"].exp()
    result=dict(parent=PARENT,child=CHILD,samples=SAMPLES,receipt=RECEIPT,raw=RAW,
                raw_path=str(raw),pin_directory=str(PINS),actor_contract_sha256=file_hash(CONTRACT),seed=seed,lanes=75,
                transitions=len(ids),sampling_verification=sample_proof,epoch_transition_hashes=[array_hash(ids[o]) for o in orders],
                duplicate_sort_key_islands=ties,
                scope="Existing v5 sampling and 776-column parent critic for all three fits. Frozen batch symmetry defect uses parent sigma throughout. No policy gait outcome measured in this replay.",
                mirror=mirror_settings(MIRROR),parent_defect=defect(base,batch,sigma),native_child_defect=defect(real,batch,sigma),
                native_kl=child["progress"]["optimizer_last_update"]["post_update_exact_kl"],arms={})
    for name in ("v3","v4-cap-only","v4-mirror"):
        model=restore(parent)
        if name!="v3":
            split_official_optimizer(model[-1],model[0],model[1],model[2],fresh=False,
                                     mode=SYMMETRY_MODE,symmetry_profile=MIRROR if name=="v4-mirror" else "off")
        stats,hashes=fit_in_order(model,batch,ids,orders)
        assert hashes==result["epoch_transition_hashes"] and stats["optimizer_steps"]==20
        result["arms"][name]=dict(ppo={k:stats[k] for k in (
            "optimizer_schedule","pre_update_log_prob_max_abs_error","post_update_exact_kl","mean_only_kl",
            "mean_shift_kl","scale_only_kl","max_log_std_change","learning_rate","accepted_log_std_lr",
            "next_learning_rate","next_log_std_lr","optimizer_steps","rejected_ppo_candidates",
            "symmetry_evaluated_rows","symmetry_coefficient","symmetry_raw_mse","symmetry_normalized_mse") if k in stats},
            defect=defect(model,batch,sigma),changes=groups(base,model),mean_difference_to_native_child=delta(outputs(model,batch)[0],obs[0]))
        print(name,stats["post_update_exact_kl"],result["arms"][name]["defect"]["raw_rms"],flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    result=run()
    assert not torch.cuda.is_initialized()
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
