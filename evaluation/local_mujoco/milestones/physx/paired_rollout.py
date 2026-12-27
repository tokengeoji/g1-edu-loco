"""Run a local MuJoCo comparison on the same parameter vectors and starts as PhysX."""
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import numpy as np
import onnxruntime as ort
import raw_eval as env
from residual import adjust
from strict import episode
from support_geometry import validate


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


class PairedPolicy(env.rollout.StairPolicy):
    def __init__(self, name):
        super().__init__(name, config_path=env.cfg, verify_public_sha256=False)
        load = env.rollout.resolve
        rules = self.cfg['scene']['robot']['init_state']['joint_pos']
        self.home = np.array([load(rules, j, 0.) for j in env.rollout.JOINTS])
        actions = self.cfg['actions']['joint_pos']['scale']
        self.scale = np.array([load(actions, j) for j in env.rollout.JOINTS])
        info = read(Path('source/dynamic.json'))
        assert self.model_info['export_json']['sha256'] == read(Path('source/initial.json'))['base']
        assert sha(Path('source/dynamic.onnx')) == info['graph']
        assert sha(Path('source/initial.json')) == info['recipe']
        hw = read(Path('after1/hardware.json'))
        idx = np.argsort(hw['actor_indices'])
        assert list(np.array(hw['order_physx'])[idx]) == list(env.rollout.JOINTS)
        bounds = np.array([hw['position_lower_rad'], hw['position_upper_rad']])[:, idx]
        raw = (bounds * env.rollout.SIGNS - self.home) / self.scale
        self.lo = raw.min(0) + 2.e-6/self.scale
        self.hi = raw.max(0) - 2.e-6/self.scale
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.dynamic = ort.InferenceSession('source/dynamic.onnx', opts, providers=['CPUExecutionProvider'])

    def reset_candidate(self, weights):
        self.theta = np.array(weights, dtype=np.float64)
        self.first = None
        self.t = 0.
        self.worst = 0.
        self.trace = []

    def action(self, omega, gravity, cmd, qr, qd, depth, ts):
        mean = super().action(omega, gravity, cmd, qr, qd, depth, ts)
        if self.first is None:
            self.first = float(depth.mean())
        age = max(0., self.t-1.)
        joint = qr + self.home
        ctx = np.array([[float(depth.mean()), self.first, cmd[0], age]], dtype=np.float64)
        feed = dict(mean=mean[None], joint=joint[None], context=ctx, coefficients=self.theta)
        action = self.dynamic.run(None, feed)[0][0]
        reference = adjust(mean, depth, joint, cmd, self.scale, self.theta, self.first, age)
        projected = np.clip(reference, self.lo, self.hi).astype(np.float32)
        self.worst = max(self.worst, float(np.max(np.abs(action - projected))))
        assert self.worst < 1.e-5 and np.isfinite(action).all()
        self.trace.append(np.r_[mean, joint, ctx[0]])
        for _ in range(4):
            self.t += .005
        self.prev = action
        return self.prev


def evaluate(job):
    update, slot, case, theta, start = job
    model = 'gpu1_u346'
    if model not in env.cache:
        env.cache[model] = PairedPolicy(model)
    policy = env.cache[model]
    policy.reset_candidate(theta)
    env.mode = f'u{update:06d}'
    env.base = [start]
    args = (model, start['direction'], start['index'], .5, .18, .29, 10, 1)
    r = env.trial(args, variant=f'u{update:06d}p{slot:02d}_')
    folder = Path('output')/env.mode
    file = folder/(r['id']+'.npz')
    assert r['sha256'] == sha(file)
    with np.load(file, allow_pickle=False) as z:
        rec = episode(z, r)
        geo = validate(z) if rec['safe'] else None
        a = z['state']
        lo, hi, elo, ehi, speed, torque = z['bounds']
        invalid = ((a[:,:29] < np.maximum(lo, elo)) | (a[:,:29] > np.minimum(hi, ehi)) |
                   (abs(a[:,29:58]) > speed) | (abs(a[:,58:]) > torque)).any(axis=1)
        assert len(z['control']) == len(policy.trace)
    trace = folder/(r['id']+'.control')
    with trace.open('xb') as f:
        np.savez_compressed(f, inputs=np.array(policy.trace))
    first = min([int(round(v['first_s']*200)) for v in rec['contacts'].values()] + [r['steps']+1])
    if invalid.any():
        first = min(first, 1 + int(invalid.argmax()))
    clean = sum(t < first for t in rec['ticks'])
    safe = bool(geo and rec['vertical_support'] and geo['geometry'] and geo['landing'] and not geo['contact'])
    score = (60.*safe + 4.*clean + rec['level'] + 5.*rec['flat'] +
             min(2., .001*first) - min(5., rec['leg_events']) - 2.*bool(invalid.any())
             - min(2., 5.*abs(rec['vx']-.5)))
    return dict(slot=slot, case=case, score=score, safe=safe, clean=clean, record=r, summary=rec,
                extra=geo, parity=policy.worst, inputs=sha(trace))


def batch(folder, pool):
    request = folder/'request.json'
    cfg = read(request)
    if 'source' in cfg:
        assert cfg['source'] == {p.name: sha(p) for p in Path('source').iterdir() if p.is_file()}
    u = cfg['update']
    assert folder == Path('output')/f'u{u:06d}'
    pop = np.array(cfg['pop'])
    starts = cfg['starts']
    assert pop.shape == (len(pop), 42) and np.isfinite(pop).all()
    initial=read(Path('source/initial.json'))['theta']
    if u>100:
        anchor=Path('source/anchor.json')
        assert sha(anchor)=='d223d2a3fb3b08b707e32c752bb757fa9ca5daea77c7d22357d1de534b216b6a'
        assert (pop[:,:10]==read(anchor)['center'][:10]).all() and (pop[:,20:]==initial[20:]).all()
    else:
        assert (pop[:,10:]==initial[10:]).all()
    jobs = []
    for i, row in enumerate(starts):
        assert row['direction'] in ('UP','DOWN') and .4 <= row['dist'] <= .7 and abs(row['y']) <= .1
        start = dict(direction=row['direction'], index=row.get('index', 100000+u*4+i),
                     seed=row.get('seed', 380000+u*4+i), dist_to_first_step_m=row['dist'],
                     initial_y_m=row['y'], initial_yaw_deg=0.)
        for j, theta in enumerate(pop):
            jobs.append((u, j, i, theta.tolist(), start))
    rows = pool.map(evaluate, jobs)
    assert len(rows) == len(starts)*len(pop)
    file = folder/'rollouts.jsonl'
    with file.open('x') as f:
        for r in rows:
            print(json.dumps(r, separators=(',', ':'), allow_nan=False), file=f)
    values = dict(request=sha(request), records=sha(file), episodes=len(jobs),
                  score=np.array([r['score'] for r in rows]).reshape(len(starts),-1).T.tolist(),
                  safe=np.array([r['safe'] for r in rows]).reshape(len(starts),-1).T.tolist(),
                  ticks=sum(v['record']['steps'] for v in rows),
                  max_error=max(r['parity'] for r in rows))
    if 'source' in cfg:
        values['source'] = cfg['source']
    tmp = folder/'result.part'
    tmp.write_text(json.dumps(values, sort_keys=True, allow_nan=False))
    tmp.rename(folder/'result.json')
    print(u, len(rows), values['ticks'], np.array(values['safe']).sum(0).tolist(), flush=True)


if __name__ == '__main__':
    with get_context('fork').Pool(int(sys.argv[1])) as workers:
        wait = sys.argv[2] == '--wait-input'
        for n in map(int, sys.argv[3:] if wait else sys.argv[2:]):
            path = Path('output')/f'u{n:06d}'
            if wait:
                deadline = time.monotonic()+900
                while not (path/'request.json').exists():
                    if time.monotonic() >= deadline:
                        raise TimeoutError(str(path))
                    time.sleep(3)
            assert not (path/'result.json').exists()
            try:
                batch(path, workers)
            except Exception:
                (path/'failed').touch()
                raise
