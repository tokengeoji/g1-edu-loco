"""Matched observation effects without any feedback from the shadow Actor."""
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from verify_ticks import require


def digest(array):
    x = np.ascontiguousarray(array)
    h = hashlib.sha256(str((x.dtype.str, x.shape)).encode())
    h.update(x.tobytes())
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def member_bytes(tar, item):
    return tar.extractfile(item).read()


def shadows(folder):
    obs = {}
    with tarfile.open(folder / 'observations.tar') as tar:
        heads = member_bytes(tar, 'observations/hashes.txt').decode().splitlines()
        for line in heads:
            name, sha, n = line.split()
            require(name not in obs and Path(name).name == name, 'repeated or invalid identifier')
            data = member_bytes(tar, 'observations/' + name + '.npz')
            require(hashlib.sha256(data).hexdigest() == sha, 'observation checksum')
            with np.load(io.BytesIO(data), allow_pickle=False) as z:
                require(z['obs'].shape == (int(n), 896) and z['reference'].shape ==
                        z['other'].shape == (int(n), 29), 'dimension')
                obs[name] = dict(reference=z['reference'], other=z['other'], primary=str(z['primary']),
                                 other_actor=str(z['other_actor']), arrays=json.loads(str(z['array_digests'])))
    require(len(obs) == len(heads) == 200, 'observation panel')
    return obs


def summarize(xs, names):
    delta = np.concatenate(xs, axis=0)
    rms = np.sqrt(np.mean(delta**2, axis=0))
    mean = delta.mean(axis=0)
    peak = np.max(abs(delta), axis=0)
    return dict(decisions=len(delta), episodes=len(xs),
                mrad={names[i]: dict(mean=mean[i], rms=rms[i], peak_abs=peak[i])
                      for i in np.argsort(-rms)})


def evaluate(a, b):
    ident = f'gpu1_u{a}'
    d = Path('boundary') / ident
    ref = read(d / 'checkpoint.json')['sha256']
    other = read(Path('boundary') / f'gpu1_u{b}' / f'gpu1_u{b}/export.json')['files']['actor.onnx']
    obs = shadows(Path(f'audit/shadow_{a}'))
    hw = read(d / 'after1/hardware.json')
    scale = np.array(hw['action_scale_rad']) * np.array(hw['actor_to_physx_sign'])
    order = np.asarray(hw['actor_indices'])
    trials = {r['id']: r for r in map(json.loads, (d / 'trials.jsonl').read_text().splitlines())}
    details = {r['id']: r for r in map(json.loads, (d / 'details.jsonl').read_text().splitlines())}
    require(trials.keys() == details.keys() == obs.keys(), 'episode keys')
    delta = defaultdict(list)
    nticks = 0
    scheme = []
    with tarfile.open(d / 'traces.tar', 'r|*') as tar:
        for m in tar:
            if not m.name.endswith('.npz'):
                continue
            k = Path(m.name).stem
            trial = trials.pop(k)
            target = details[k]
            pair = obs[k]
            raw = member_bytes(tar, m)
            require(hashlib.sha256(raw).hexdigest() == trial['sha256'], 'original archive')
            require(pair['primary'] == trial['pt'] == ref and pair['other_actor'] == other, 'weights')
            with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                fields = sorted(set(z.files) - {'record'})
                require(not scheme or scheme == fields, 'changed fields')
                scheme = fields
                for field in scheme:
                    require(digest(z[field]) == pair['arrays'][field], 'replay mismatch ' + field)
                require(np.array_equal(z['joint_names'][order], hw['order_physx']), 'names')
                command = z['control']
                require(np.array_equal(command[:, 36:], pair['reference']), 'reference action')
                nticks += len(z['state'])
                lower, upper = z['bounds'][2:4, order]
            # Reference q_target was recorded in MuJoCo order, including the waist sign.
            q = command[:, 7:36][:, order]
            first = pair['reference'][:, order].astype(float)
            second = pair['other'][:, order].astype(float)
            require(np.max(abs(q-first*scale-np.array(hw['q_default_rad']))) < 2e-6, 'target mapping')
            q2 = q + (second-first)*scale
            unclipped = (q2-q)*1000
            actual = (np.clip(q2, lower, upper)-np.clip(q, lower, upper))*1000
            # Positive always denotes U_new minus U_old, also on the newer state distribution.
            sign = 1 if b > a else -1
            level = np.searchsorted(target['ticks'], command[:, 0]*4, side='right')
            walking = command[:, 1] > 0
            for group, mask in [('walking', walking), ('stationary', ~walking),
                                ('to_tread_1', walking & (level == 0)),
                                ('tread_1_to_6', walking & (level >= 1) & (level < 6)),
                                ('tread_6_to_10', walking & (level >= 6) & (level < 10)),
                                ('after_10', walking & (level == 10))]:
                if mask.any():
                    k0 = trial['di'] + '_' + group
                    delta[k0].append(actual[mask]*sign)
                    if group == 'walking':
                        delta[k0+'_before_clip'].append(unclipped[mask]*sign)
    require(not trials and nticks == read(d / 'verified.json')['physics_ticks'], 'coverage')
    replay = Path('pilots') / (ident + '_recheck') / 'traces.tar'
    if replay.is_file():
        seen = set()
        with tarfile.open(replay, 'r|*') as tar:
            for m in tar:
                if not m.name.endswith('.npz'):
                    continue
                k = Path(m.name).stem.replace(ident + '_recheck', ident)
                require(k in obs and k not in seen, 'duplicate supplemental field')
                seen.add(k)
                with np.load(io.BytesIO(member_bytes(tar, m)), allow_pickle=False) as z:
                    for field in ('root', 'contact_extra'):
                        require(digest(z[field]) == obs[k]['arrays'][field], 'supplement mismatch')
        require(seen == obs.keys(), 'supplement coverage')
        scheme = sorted(set(scheme) | {'root', 'contact_extra'})

    return dict(reference=a, alternative=b, sign='new minus old, target joint radians x 1000',
                checked=scheme, episodes=200, ticks=nticks,
                groups={k: summarize(v, hw['order_physx']) for k, v in sorted(delta.items())})


if __name__ == '__main__':
    print(json.dumps(evaluate(*map(int, sys.argv[1:3])), ensure_ascii=False, indent=2, allow_nan=False))
