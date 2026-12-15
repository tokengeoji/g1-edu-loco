"""Compare checkpoint parameters and left/right action defects on the same native PPO 320 observations."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import torch

from simulation.isaaclab.stair_episode_archive import restore_depth_history
from simulation.isaaclab.stair_symmetry import stair_mirror
from simulation.policy.training_prep.stair_network import StairMeanPolicy


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def delta(before, after):
    values = []
    for k, weight in after.items():
        previous = before[k]
        if previous.shape != weight.shape:
            if not (previous.ndim == weight.ndim == 2 and previous.shape[1] == 776
                    and weight.shape == (previous.shape[0], 778)):
                raise ValueError(f'Unmatched shapes for {k}')
            previous = torch.nn.functional.pad(previous, (0, 2))
        values.append((weight - previous).double().flatten())
    d = torch.cat(values)
    return dict(tensors=len(values), changed_tensors=sum(torch.count_nonzero(v).item() > 0 for v in values),
                changed_values=torch.count_nonzero(d).item(), parameters=d.numel(), max_abs=d.abs().max().item(),
                rms=d.square().mean().sqrt().item())


@torch.inference_mode()
def replay(receipt, parent_hash, nets):
    doc = json.loads(receipt.read_bytes())
    raw = receipt.parent / doc['dataset']['path']
    if (digest(receipt) != receipt.parent.name or digest(raw) != doc['dataset']['sha256']
            or doc['checkpoint_sha256'] != parent_hash or doc['policy_mode'] != 'student_mean'):
        raise ValueError('Expected the content-addressed frozen parent panel')
    keys = ['episode_tick','depth_history_frame_ids','depth_history_frame_ticks','depth_history_sha256',
            'body_history','behavior_mean']
    with np.load(raw, allow_pickle=False) as z:
        actions = {k:z['action_' + k] for k in keys}
        depths = {k:z[k] for k in ('depth_frame_id','depth_exposure_tick','depth_processed')}
        action_slot, depth_slot = z['action_slot'], z['depth_slot']
    mirror = stair_mirror(torch.device('cpu'),torch.float32)
    sums = np.zeros((2, len(doc['lanes'])),dtype=np.float64)
    counts = np.zeros(len(doc['lanes']),dtype=np.int64)
    previous_error = 0.
    total_delta = 0.
    for lane in doc['lanes']:
        slot = lane['slot']
        a = {k:v[action_slot == slot] for k,v in actions.items()}
        f = {k:v[depth_slot == slot] for k,v in depths.items()}
        body = torch.from_numpy(a['body_history'])
        images = torch.from_numpy(restore_depth_history(a, f))
        offset = 0
        for b, d in zip(body.split(128),images.split(128),strict=True):
            mb, md = mirror.observation(b,d)
            original = [net(b,d) for net in nets]
            for i, net in enumerate(nets):
                sums[i,slot] += (net(mb,md)-mirror.action(original[i])).double().square().sum().item()
            previous_error = max(previous_error,(original[0]-a['behavior_mean'][offset:offset+len(b)]).abs().max().item())
            total_delta += (original[1] - original[0]).double().square().sum().item()
            counts[slot] += original[0].numel()
            offset += len(b)
    if previous_error > .0001 or len(counts) != 75 or (counts==0).any():
        raise ValueError('Recorded native parent means or lane coverage disagree')
    return dict(receipt=str(receipt),receipt_sha256=receipt.parent.name,raw_sha256=doc['dataset']['sha256'],
                decision_rows=int(counts.sum()//29),parent_replay_max_abs=previous_error,
                parent_reflection_mse=float(sums[0].sum()/counts.sum()),evaluated_reflection_mse=float(sums[1].sum()/counts.sum()),
                reflection_mse_decreased_lanes=int((sums[1]<sums[0]).sum()),total_lanes=len(counts),
                actual_raw_mean_change_rms=float(np.sqrt(total_delta/counts.sum())))


def compare(parent, after, receipts):
    torch.set_num_threads(2)
    hashes = [digest(p) for p in (parent,after)]
    checkpoints = [torch.load(p, map_location='cpu', weights_only=True) for p in (parent,after)]
    nets = [StairMeanPolicy().eval(),StairMeanPolicy().eval()]
    for net, ckpt in zip(nets,checkpoints,strict=True):
        net.load_state_dict(ckpt['mean_policy'])
    parameters = {k:delta(*[getattr(net,k).state_dict() for net in nets]) for k in ('actor','encoder')}
    parameters['critic'] = delta(*[c['critic'] for c in checkpoints])
    parameters['log_std'] = delta(*[{'log_std':c['log_std']} for c in checkpoints])
    return dict(parent=str(parent),parent_sha256=hashes[0],evaluated=str(after),evaluated_sha256=hashes[1],
                updates=[c['progress']['ppo_updates'] for c in checkpoints],parameter_differences=parameters,
                measured_on_parent_fixed_conditions=[replay(r,hashes[0],nets) for r in receipts])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('after',type=Path)
    p.add_argument('receipts',type=Path,nargs='+')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    a.output.write_text(json.dumps(compare(a.parent,a.after,a.receipts),indent=2,allow_nan=False)+'\n')
