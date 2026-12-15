# Author: Codex (IIC)
"""Verify recorded exploration and draw a reproducible continuation from the original CUDA state."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from simulation.isaaclab.stair_slip_history_inputs import digest


def audit(study, rollout):
    meta=json.loads((study/"replay-inputs"/f"{rollout:04d}.json").read_text())
    receipt=Path(meta["receipt"])
    source=json.loads(receipt.read_text())
    archive=receipt.parent/source["dataset"]["path"]
    checkpoint=Path(meta["checkpoint"])
    if digest(archive)!=meta["dataset_sha256"] or digest(checkpoint)!=meta["checkpoint_sha256"]:
        raise ValueError("Unverified native RNG source")
    weights=torch.load(checkpoint,map_location="cpu",weights_only=True)
    sigma=weights["log_std"].cuda().exp()
    generator=torch.Generator(device="cuda").set_state(weights["cuda_rng"])
    with np.load(archive,allow_pickle=False) as raw:
        slots,ticks=raw["action_slot"],raw["action_episode_tick"]
        order=np.lexsort((slots,ticks))
        slots,ticks=slots[order],ticks[order]
        means,actions=raw["action_behavior_mean"][order],raw["action_raw_action"][order]
    boundaries=np.r_[0,np.flatnonzero(ticks[1:]!=ticks[:-1])+1,len(ticks)]
    batches={}
    future_state=None
    last_source_tick=int(ticks[slots==15].max())
    executed=0
    for a,b in zip(boundaries,boundaries[1:]):
        t=int(ticks[a])
        mu=torch.from_numpy(means[a:b]).cuda()
        seq=torch.normal(mu,sigma.expand_as(mu),generator=generator).cpu().numpy()
        if not np.array_equal(seq,actions[a:b]):
            raise ValueError(f"Original checkpoint CUDA state fails to reproduce all 29 raw actions at {t} in {rollout}")
        ids=slots[a:b]
        if not np.all(np.diff(ids)>0):
            raise ValueError("Duplicate physics lane in action draw")
        batches[t]=ids
        executed+=len(ids)
        if t==last_source_tick:
            future_state=generator.get_state()
    if future_state is None:
        raise ValueError("Original final action missing")
    # Define one continuation when the original lane was removed: keep all
    # *other* lanes' original presence masks and reinsert the survivor at its
    # original sorted slot. Both counterfactual arms receive the same innovations.
    continuation=torch.Generator(device="cuda").set_state(future_state)
    ts=np.arange(last_source_tick+10,6000,10)
    offsets=[]
    for t in ts:
        ids=batches.get(t,np.empty(0,dtype=np.int64))
        if 15 in ids:
            raise ValueError("Original terminated lane reappeared")
        rank=int((ids<15).sum())
        zeros=sigma.new_zeros((len(ids)+1,29))
        offsets.append(torch.normal(zeros,sigma.expand_as(zeros),generator=continuation)[rank].cpu().numpy())
    directory=study/"original-cuda-exploration"
    directory.mkdir(exist_ok=True)
    output=directory/f"{rollout:04d}.npz"
    with output.with_suffix(".writing").open("wb") as f:
        np.savez_compressed(f,ticks=ts,raw_exploration=np.asarray(offsets,dtype=np.float32).reshape(len(ts),29),
                            continuation_start_cuda_rng=future_state.numpy())
    output.with_suffix(".writing").replace(output)
    row=dict(rollout=rollout,source_checkpoint_sha256=meta["checkpoint_sha256"],source_dataset_sha256=meta["dataset_sha256"],
             entire_cohort_action_rows=executed,original_action_columns=29,all_draws_bit_identical=True,max_error=0.,
             original_last_action_tick=last_source_tick,original_seed=meta["seed"],
             continuation_rng_sha256=hashlib.sha256(future_state.numpy().tobytes()).hexdigest(),
             continuation_method="Restore CUDA state after original last action; at each new decision insert slot 15 into original neighbor roster",
             counterfactual_decisions_available=len(ts),continuation_npz=str(output),continuation_sha256=digest(output))
    output.with_suffix(".json").write_text(json.dumps(row,indent=2)+"\n")
    return row


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    args=p.parse_args()
    all_rows=[]
    for path in sorted((args.study/"replay-inputs").glob("*.json"),reverse=True):
        n=int(path.stem)
        row=audit(args.study,n)
        all_rows.append(row)
        if n%10==0 or n==265:print(n,row["entire_cohort_action_rows"],flush=True)
    if len(all_rows)!=94:
        raise ValueError("Missing verified full-cohort RNG input")
    count=sum(row["entire_cohort_action_rows"] for row in all_rows)
    (args.study/"original-cuda-exploration"/"summary.json").write_text(json.dumps(dict(
        cases=94,all_comparable_action_rows=count,all_29_value_rows_identical=count,max_raw_error=0.),indent=2)+"\n")
