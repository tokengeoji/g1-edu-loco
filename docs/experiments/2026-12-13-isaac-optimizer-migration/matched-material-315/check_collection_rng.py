"""Independently validate the RNG offset at the start of the reconstructed native shuffle."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from replay_order import philox
from matched_fit import file_hash
from simulation.isaaclab.stair_policy import POLICY_TICKS


def verify(directory):
    source = json.loads((directory/"source.json").read_bytes())
    path = Path(source["physical_receipt"])
    receipt = json.loads(path.read_bytes())
    raw = path.parent/receipt["dataset"]["path"]
    assert file_hash(raw) == source["physical_dataset_sha256"]
    saved = torch.load(source["parent"], map_location="cpu", weights_only=True)
    scale = saved["log_std"].exp().numpy()
    with np.load(raw, allow_pickle=False) as z:
        ticks, slots = z["action_episode_tick"], z["action_slot"]
        ix = np.lexsort((slots, ticks))
        ticks = ticks[ix]
        means, acts = z["action_behavior_mean"][ix], z["action_raw_action"][ix]
    rng = source["rng"]
    bounds = np.r_[0, np.flatnonzero(np.diff(ticks))+1, len(ticks)]
    assert np.array_equal(ticks[bounds[:-1]], np.arange(len(bounds)-1)*POLICY_TICKS)
    offset = rng["pre_rollout_offset"]
    largest = sum_sq = 0.
    for a,b in zip(bounds[:-1],bounds[1:]):
        actor_mean = means[a:b]
        x,y,_,_ = philox(rng["seed"],offset,np.arange(actor_mean.size))
        # Float32 cuRAND Box-Muller uses __sincosf's sine component for element 0.
        u=(x.astype(np.float32)+np.float32(.5))*np.float32(2**-32)
        phi=(y.astype(np.float32)+np.float32(.5))*np.float32(2*np.pi/2**32)
        noise=np.sqrt(-2*np.log(u))*np.sin(phi)
        projected=actor_mean+scale*noise.reshape(actor_mean.shape)
        error=np.abs(projected.astype(np.float64)-acts[a:b].astype(np.float64))
        largest=max(largest,float(error.max()));sum_sq+=float(np.square(error).sum())
        offset+=4
    assert offset==rng["post_collection_offset"]
    result=dict(actions=int(acts.size),policy_decisions=len(bounds)-1,first_collection_offset=rng["pre_rollout_offset"],
                verified_minibatch_start_offset=offset,native_action_replay_max_abs=largest,
                native_action_replay_rms=(sum_sq/acts.size)**.5)
    assert largest < 3e-6, result
    return result


if __name__=="__main__":
    d=Path(sys.argv[1])
    proof=verify(d)
    (d/"collection-rng.json").write_text(json.dumps(proof,indent=2)+'\n')
    print(proof)
