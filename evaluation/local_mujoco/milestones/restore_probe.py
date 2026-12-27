"""CPU continuity check against a hash-matched training tree, without a rollout."""
import copy
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch


def source_hash(root):
    h = hashlib.sha256()
    files = sorted((root/'simulation').rglob('*.py'))
    for file in files:
        h.update(str(file.relative_to(root)).encode()+b'\0'+file.read_bytes())
    return len(files), h.hexdigest()


def restore(root, folder):
    pt, = folder.glob('after*/*.pt')
    meta = json.loads(pt.with_suffix('.json').read_text())
    n, src = source_hash(root)
    sha = hashlib.sha256(pt.read_bytes()).hexdigest()
    if not (src == meta['source_sha256'] and sha == meta['checkpoint_sha256']):
        raise ValueError('source tree or checkpoint mismatch')
    sys.path.insert(0, str(root.resolve()))
    from simulation.policy.training_prep.stair_network import StairMeanPolicy
    from simulation.isaaclab.stair_critic_context import make_stair_critic
    from simulation.isaaclab.stair_ppo_optimizer import restore_ppo_optimizer

    saved = torch.load(pt, weights_only=True, map_location='cpu')
    actor = StairMeanPolicy()
    critic = make_stair_critic('cpu')
    actor.load_state_dict(saved['mean_policy'])
    critic.load_state_dict(saved['critic'])
    scale = torch.nn.Parameter(saved['log_std'].clone())
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters(), scale])
    orig = saved['optimizer']
    restore_ppo_optimizer(opt, copy.deepcopy(orig), actor, critic, scale)
    if opt.state_dict()['param_groups'] != orig['param_groups']:
        raise ValueError('group metadata')
    for a, b in [(actor.state_dict(), saved['mean_policy']), (critic.state_dict(), saved['critic']),
                 (scale, saved['log_std']), (opt.state_dict()['state'], orig['state'])]:
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    # The CUDA generators cannot be restored on a CPU host.
    py = random.Random()
    py.setstate(saved['python_rng'])
    name, keys, pos, flag, cached = saved['numpy_rng']
    np_rng = np.random.RandomState(0)
    np_state = (name, np.asarray(keys, np.uint32), pos, flag, cached)
    np_rng.set_state(np_state)
    np.testing.assert_equal(np_state, np_rng.get_state())
    rng = torch.Generator(device='cpu').set_state(saved['torch_rng'])
    if not (py.getstate() == saved['python_rng'] and torch.equal(rng.get_state(), saved['torch_rng'])):
        raise ValueError('RNG state')
    gpu_rng = {k: saved[k].numel() for k in ('sensor_rng','cuda_rng')}
    if any(not count or saved[k].dtype != torch.uint8 for k, count in gpu_rng.items()):
        raise ValueError('unrecorded device RNG')

    # Even zero gradients move a parameter with nonzero Adam history. Check the
    # first step in memory against a direct calculation from every original slot.
    groups = {}
    expected = []
    tables = {'actor_encoder': list(saved['mean_policy'].values()), 'critic': list(saved['critic'].values()),
              'log_std': [saved['log_std']]}
    for group, restored in zip(orig['param_groups'], opt.param_groups, strict=True):
        role = group['role']
        b1, b2 = group['betas']
        if group['weight_decay'] or group['amsgrad']:
            raise ValueError('optimizer type')
        counts = set()
        for pid, param, old in zip(group['params'], restored['params'], tables[role], strict=True):
            torch.testing.assert_close(param, old, rtol=0, atol=0)
            slot = orig['state'][pid]
            t = int(slot['step']) + 1
            counts.add(t-1)
            m = b1*slot['exp_avg'].double() / (1-b1**t)
            v = b2*slot['exp_avg_sq'].double() / (1-b2**t)
            target = old.double() - group['lr']*m/(v.sqrt()+group['eps'])
            expected.append((param, target, t, role))
            param.grad = torch.zeros_like(param)
        step, = counts
        groups[role] = dict(step=step, slots=len(group['params']), lr=group['lr'], max_abs=0.)
    opt.step()
    for p, target, t, role in expected:
        if int(opt.state[p]['step']) != t:
            raise ValueError('slot step')
        torch.testing.assert_close(p.detach().double(), target, rtol=2.e-7, atol=1.e-9)
        delta = float(abs(p.detach().double()-target).max())
        groups[role]['max_abs'] = max(groups[role]['max_abs'],delta)
    if torch.cuda.is_initialized() or hashlib.sha256(pt.read_bytes()).hexdigest() != sha:
        raise RuntimeError('device or file changed')
    return dict(update=meta['update'], checkpoint=sha, source=src, files=n, groups=groups,
                device_rng_bytes=gpu_rng, cpu_rng_equal=True, critic_width=critic[0].in_features)


if __name__ == '__main__':
    print(json.dumps(restore(Path(sys.argv[1]), Path(sys.argv[2])),allow_nan=False,indent=2))
