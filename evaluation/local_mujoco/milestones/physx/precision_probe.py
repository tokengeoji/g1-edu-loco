"""Replay U346 probabilities under two independent local cuDNN precision settings."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from compare_mirror import load_policy
from simulation.policy.training_prep.ppo_rollout import raw_action_distribution


@torch.no_grad()
def probe():
    checkpoint = torch.load(os.environ['G1_EARLY_UPDATE'],map_location='cpu',weights_only=True)
    model = load_policy(346).cuda().eval()
    assert all(torch.equal(v.cpu(),checkpoint['mean_policy'][k]) for k,v in model.state_dict().items())
    with np.load('physx/roll_u346t/batch0.npz') as z:
        x = torch.as_tensor(z['critic_input'][:,:768],device='cuda')
        y = torch.as_tensor(z['depth_frames'][z['depth_index']],device='cuda')
        a = torch.as_tensor(z['raw_action'],device='cuda')
        ll = torch.as_tensor(z['old_log_prob'],device='cuda')
    scale = checkpoint['log_std'].cuda()
    results = []
    for tf in (False,True):
        with torch.backends.cudnn.flags(enabled=True,allow_tf32=tf):
            for size in (14,512,2940):
                v = torch.cat([model(b,h)for b,h in zip(x.split(size),y.split(size),strict=True)])
                if not tf and size==14:
                    reference = v
                error = (raw_action_distribution(v,scale).log_prob(a)-ll).abs()
                results.append(dict(allow_tf32=tf,chunk=size,max_action_change=float((v-reference).abs().max()),
                                    max_log_prob_error=float(error.max()),mean_log_prob_error=float(error.mean()),
                                    over_0_0003=int((error>3.e-4).sum())))
    return dict(torch=torch.__version__,cudnn=torch.backends.cudnn.version(),
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32,n=len(a),results=results)


if __name__=='__main__':
    print(json.dumps(probe(),indent=2,allow_nan=False))
