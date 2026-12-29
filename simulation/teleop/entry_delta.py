# Author: Codex (IIC)
"""Replay fixed starts. Compare policies on the SAME histories, without sending their actions."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

from b0_stairs import HASHES, MODEL
from entry_trials import OUT, Settled, ev, evaluation_digest


PUBLIC = {
    'exported/actor.onnx': '81b1af17d36ac1191e2654c35fb902d89c1efd96eea612c0a27d77c1edb5b61a',
    'exported/0-depth_encoder.onnx': '6da9f70e7f1cb3b37f02cac73fa16f6698afd427d9e44d833d345277a33b5b69',
    'export.json': 'b18b12290f003b551941bf164a646f42c6445e7a8f78455ca646b15c3b2d4e31',
}


def check_references():
    for file in (*PUBLIC,'params/env.yaml'):
        expected = HASHES[MODEL+'/'+file]
        for folder,digest in (('gpu1_u346',expected),('gpu1_public',PUBLIC.get(file,expected))):
            path = Path(folder)/file
            if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError('unexpected reference model or configuration')


def load_reference():
    check_references()
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return [ort.InferenceSession(str(Path('gpu1_public')/file),options,providers=['CPUExecutionProvider'])
            for file in PUBLIC if file.endswith('.onnx')]


def infer(session, observation):
    output = session.run(None,{session.get_inputs()[0].name:observation})[0]
    if not np.isfinite(output).all():
        raise ValueError('non-finite reference output')
    return output


class Compare(Settled):
    """Only the original settled controller advances the physics state."""

    def __init__(self, reference):
        super().__init__()
        self.actor, self.encoder = reference
        self.samples = []

    def stair_target(self, tick, r, target, previous, initial_depth=None):
        p = ev.cache[MODEL]
        u346 = infer(p.actor,p.last_actor_input)[0]
        public_latent = infer(self.encoder,p.last_encoder_input)
        history = p.last_actor_input[:,:768]  # 8 samples of the same 96 proprioceptive signals
        inputs = np.concatenate((history,public_latent.reshape(1,-1)),axis=1)
        public = infer(self.actor,inputs)[0]
        # Match the position-only control, including the float32 history round trip.
        x = (r.limits.lower*ev.rollout.SIGNS-r.default)/r.action_scale
        y = (r.limits.upper*ev.rollout.SIGNS-r.default)/r.action_scale
        pad = 2.e-6/r.action_scale
        limited = np.clip(u346,np.minimum(x,y)+pad,np.maximum(x,y)-pad).astype(np.float32)
        angles = (r.default+r.action_scale*np.stack([public,u346,limited,p.prev]))*ev.rollout.SIGNS
        if not np.array_equal(angles[3],target):
            raise ValueError('B0 mapping')
        final = super().stair_target(tick,r,target,previous,initial_depth)
        self.samples.append(np.vstack((angles,final)))
        return final


def compare(reference, count):
    result = dict(evaluation_sha256=evaluation_digest(), starts_per_direction=count,
                  attribution_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for direction in ('UP','DOWN'):
        hashes, samples = [], []
        for index in range(1,count+1):
            entry = Compare(reference)
            try:
                row = ev.trial((MODEL,direction,index,.50,.18,.29,10,1),variant='settled_',operator=entry)
            except RuntimeError:
                if 'trip_tick' not in entry.log:
                    raise
                hashes.append('trip-'+str(entry.log['trip_tick']))
            else:
                path = OUT/(row['id']+'.npz')
                if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:
                    raise ValueError('replay digest')
                hashes.append(row['sha256'])
                path.unlink()
            samples.extend(entry.samples)
        a = np.asarray(samples)
        stats = dict(cycles=len(a), trace_manifest_sha256=hashlib.sha256('\n'.join(hashes).encode()).hexdigest())
        limits = entry.r.limits
        for i,name in enumerate(('public','U346','U346_limit','B0','settled')):
            q = a[:,i]
            outside = (q<limits.lower)|(q>limits.upper)
            stats[name] = dict(outside_target_cycles=int(outside.any(axis=1).sum()))
            if i >= 2 and outside.any():
                raise ValueError('out-of-bounds projected target')
            if i:
                delta = abs(q-a[:,i-1])
                peak = delta.max(axis=1)
                stats[name].update(changed_cycles=int((peak>1.e-6).sum()),
                                   rms_rad=float(np.sqrt(np.mean(delta**2))),
                                   peak_rad_p50_p95_max=np.percentile(peak,[50,95,100]).tolist(),
                                   peak_axis_counts=Counter(ev.rollout.JOINTS[j] for j in
                                                           delta[peak>1.e-6].argmax(axis=1)))
        stats['B0_vs_unlimited_U346_rms_rad'] = float(np.sqrt(np.mean((a[:,3]-a[:,1])**2)))
        result[direction] = stats
    return result


if __name__ == '__main__':
    n = int(sys.argv[1])
    if not 1 <= n <= 100:
        raise ValueError('start count')
    OUT.mkdir(parents=True,exist_ok=True)
    print(json.dumps(compare(load_reference(),n),indent=2,allow_nan=False))
