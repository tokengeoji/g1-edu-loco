# Author: Codex
"""Independently audit one raw_eval TAR / JSONL pair, one episode at a time."""
import hashlib
import io
import json
import sys
import tarfile
from collections import Counter
from pathlib import PurePosixPath

import numpy as np


def require(ok, field):
    if not ok:
        raise ValueError(field)


def match(actual, expected, field):
    if actual is None or expected is None:
        require(actual is expected, field)
    else:
        require(np.shape(actual) == np.shape(expected) and
                np.allclose(actual, expected, rtol=0, atol=1e-8), field)


def check_episode(z, r, totals, detail=None, *, landing_distance=1., approach=None,
                  approach_speed=.30, depth60=False):
    require(landing_distance >= 1. and np.isfinite(landing_distance), "minimum landing distance")
    require(json.loads(str(z.pop('record'))) == r, 'record')
    hz, depth, steps, n = (r[k] for k in ('hz', 'depth', 'steps', 'n'))
    if depth60:
        require(approach is not None and (r['profile'],hz,depth,r['delay'])==(1,200,60,.02),
                '60 Hz approach profile')
    else:
        require((hz, depth, r['delay']) == [(500, 30, 0.), (200, 50, .02)][r['profile']], 'profile')
    horizon = hz * (35 if n == 10 else 14)
    require(0 < steps <= horizon and r['di'] in ('UP', 'DOWN'), 'duration or direction')
    match(r['duration'], steps / hz, 'duration')
    names, bodies, geoms = [z.pop(k).tolist() for k in ('joint_names', 'body_names', 'geom_names')]
    require(len(set(names)) == len(names) == 29, 'joint names')
    p, u, c = z['pose'], z['control'], z['contacts']
    shapes = dict(state=(steps, 87), pose=(steps, 14), bounds=(6, 29),
                  control=((steps - 1) // (hz // 50) + 1, 65), contacts=(len(c), 9))
    if 'root' in z:
        root=z.pop('root')
        ext=z.pop('contact_extra')
        require(root.shape==(steps,13) and ext.shape==(len(ext),15) and np.isfinite(root).all() and np.isfinite(ext).all(),'extra fields')
        match(ext[(ext[:,3]>0)&(ext[:,0]<=steps-int(r['outcome']=='guard')),:8],c[:,:8],'extra contact alignment')
    if 'actor_imu' in z:
        a = z['actor_imu']
        shapes['actor_imu'] = (len(u),6)
        require(a.dtype==np.float32 and a.shape==shapes['actor_imu'], 'Actor IMU layout')
        require(np.allclose(np.linalg.norm(a[:,3:],axis=1),1.,rtol=0,atol=1.e-5),'projected gravity')
        totals['actor_imu_ticks'] += len(a)
    rate_test=r['model'].startswith('gpu1_f200b_') and r['model'].endswith('_slew')
    issue_test=r['model'].startswith('gpu1_f200b_') and r['model'].endswith('_reserve')
    require(issue_test==('issued_targets' in z)==(r.get('target_limiter')=='pd-at-issue'),'PD issue identity')
    if issue_test:
        shapes.update(initial_pd=(2,29),issued_targets=(len(u),29))
        low,high=z['bounds'][2:4]
        issued=z['issued_targets']
        require((issued>=low).all() and (issued<=high).all(),'PD command range')
        totals['pd_issues']+=len(issued)
        totals['infeasible_axes']+=r['infeasible_axes']
    require(rate_test==('rate_targets' in z)==(r.get('target_limiter')=='position-and-slew'),
            'command limiter identity')
    if rate_test:
        shapes['rate_targets']=(len(u)+1,29)
        targets=z['rate_targets']
        require(targets.shape==shapes['rate_targets'] and targets.dtype==np.float64,
                'limited command layout')
        low,high,speed=z['bounds'][2:5]
        require((targets[1:]>=low).all() and (targets[1:]<=high).all(),'limited command range')
        require((np.abs(np.diff(targets,axis=0))<=speed*.02+1.e-10).all(),'limited command change')
        totals['rate_commands'] += len(u)
    if 'preproject' in z:
        shapes['preproject']=(len(u),29)
        require(z['preproject'].dtype==np.float32,'unprojected actions')
    if r['model'].startswith('gpu1_f200b_'):
        ix = np.r_[0,np.arange(50,len(u),100)]
        m = len(ix)
        shapes.update(sample_decision=(m,),sample_mean=(m,29),sample_action=(m,29),
                      sample_joint=(m,29),sample_body=(m,768),sample_depth=(m,8,18,32),
                      sample_context=(m,4))
        require(np.array_equal(z['sample_decision'],ix), 'sampled decisions')
        require(np.array_equal(z['sample_action'],u[ix,36:]), 'sampled actions')
        require(np.array_equal(z['sample_body'][:,21:24],z['actor_imu'][ix,:3]), 'sampled gyro')
        require(np.array_equal(z['sample_body'][:,45:48],z['actor_imu'][ix,3:]), 'sampled gravity')
        de = z['sample_depth'][:,-1].mean((1,2))
        initial=np.full_like(de,de[0])
        first3=r['model'].endswith(('_first3','_median_slew')) or issue_test
        require(first3==('startup_images' in z)==(r.get('startup')=='median-three-exposures'),'startup mode')
        if first3:
            a=z['startup_images']
            shapes['startup_images']=(3,18,32)
            require(a.shape==shapes['startup_images'] and a.min()>=0 and a.max()<=1,'startup frame range')
            require(np.array_equal(a[0],z['sample_depth'][0,-1]),'startup image')
            require(np.array_equal(u[:4,2],[0,0,1,2]) and (u[:4,1]==0).all(),'startup capture order')
            initial[1:]=np.median(a.mean((1,2)))
        match(z['sample_context'],np.column_stack((de,initial,u[ix,1],np.maximum(ix*.02-1,0))),
              'feedback context')
        totals['actor_probes'] += m
    require(z.keys() == shapes.keys(), 'arrays')
    for k, a in z.items():
        require(a.shape == shapes[k] and (k == 'pose' or np.isfinite(a).all()), k)

    q, dq, effort = np.split(z['state'], 3, axis=1)
    lo, hi, edu_lo, edu_hi, vmax, tmax = z['bounds']
    require(((lo < hi) & (edu_lo < edu_hi) & (vmax > 0) & (tmax > 0)).all(), 'bounds')
    match(r['knee_min'], min(1., q[:, [names.index(s + '_knee_joint') for s in ('left', 'right')]].min()), 'knee')
    match(r['edu_max'], max(0., (q - edu_hi).max(), (edu_lo - q).max()), 'edu')
    pos = np.maximum(lo - q, q - hi)
    trip = np.flatnonzero((pos > .05).any(axis=1)).min(initial=steps) + 1
    for j, excess in enumerate((pos, abs(dq) - vmax, abs(effort) - tmax)):
        over = excess > 0
        # A false separator between joints prevents joining two distinct runs.
        runs = np.pad(over.T, ((0, 0), (0, 1))).ravel()
        starts, stops = np.flatnonzero(np.diff(np.r_[False, runs])).reshape(-1, 2).T
        lengths = stops - starts
        limit = round(hz * (.30 if j == 0 else .10))
        if (lengths >= limit).any():
            trip = min(trip, (starts[lengths >= limit] % (steps + 1)).min() + limit)
        match([r[k][j] for k in ('count', 'peaks', 'longest')],
              [over.sum(), excess.max(initial=0), lengths.max(initial=0)], f'limit {j}')
    angle = pos > 0
    joints = {names[i]: [int(angle[:, i].sum()), float(pos[:, i].max())]
              for i in np.flatnonzero(angle.any(axis=0))}
    require(joints == r['joints'], 'angle by joint')
    guard = trip == steps
    require(trip >= steps and guard == (r['outcome'] == 'guard'), 'guard')
    valid = steps - int(guard)  # Trip-causing state is recorded before pose and contacts.
    require(np.isnan(p[valid:]).all() and np.isfinite(p[:valid]).all(), 'pose')
    p = p[:valid]
    t, body, geom, level = c[:, [0, 1, 2, 8]].astype(int).T
    require(np.array_equal(c[:, [0, 1, 2, 8]], np.c_[t, body, geom, level]) and
            ((t >= 1) & (t <= valid) & (body > 0) & (body < len(bodies)) &
             (geom >= 0) & (geom < len(geoms)) & (c[:, 3] > 0)).all() and
            (np.diff(t) >= 0).all(), 'contact indices')
    foot = np.full(len(bodies), -1)
    for side, prefix in enumerate(('left', 'right')):
        foot[bodies.index(prefix + '_ankle_roll_link')] = side
    side = foot[body]
    hit = np.zeros(valid, bool)
    extra, events = {}, []
    for b in np.unique(body[side < 0]):
        ix = np.flatnonzero(body == b)
        name, i = bodies[b], ix[0]
        extra[name] = [t[i] / hz, level[i], len(ix), c[ix, 3].max()]
        if name in ('pelvis', 'torso_link') or name.startswith('waist_'):
            hit[t[ix] - 1] = True
    require(extra.keys() == r['contact'].keys(), 'nonfoot contacts')
    for key in extra:
        match(r['contact'][key], extra[key], key)
    for s, prefix in enumerate(('left', 'right')):
        ix = np.flatnonzero(np.isin(body, [bodies.index(prefix + k) for k in ('_knee_link', '_ankle_pitch_link')]))
        for i in ix[np.diff(t[ix], prepend=-hz) > round(.1 * hz)]:
            events.append((i, [int(t[i]), s, int(level[i]), bodies[body[i]], geoms[geom[i]], c[i, 3]]))
    require([v for i, v in sorted(events)] == r['events'], 'leg events')

    x, y, height, upright = p[:, :4].T
    finish = 1 + n * r['go']
    outside = ((p[:, [0, 4, 7]] < 0) | (p[:, [0, 4, 7]] > finish + 2.5) |
               (abs(p[:, [1, 5, 8]]) >= .65)).any(axis=1)
    outside[t[(side >= 0) & (geom == geoms.index('iic_floor_col'))] - 1] = True
    h = np.where(x < 1, 0, np.minimum(n, 1 + ((x - 1) / r['go']).astype(int)))
    fall = (upright < .5) | (height < .4 + r['rise'] * (h if r['di'] == 'UP' else n - h))
    stop = np.flatnonzero(outside | fall | hit).min(initial=valid)
    if stop < valid:
        require(stop == steps - 1, 'continued past termination')
        outcome = 'exit' if outside[stop] else 'fall' if fall[stop] else 'body'
    elif guard:
        outcome = 'guard'
    else:
        outcome = 'complete' if r['outcome'] == 'complete' else 'timeout'
        require(outcome == 'complete' or steps == horizon, 'early timeout')
    require(r['outcome'] == outcome, 'outcome')

    # Derive sequential support directly from terrain forces, ignoring logged levels.
    top = (side >= 0) & (c[:, 4] >= .95)
    loads = np.zeros((valid, 2))
    passed, start = [], 0
    def forces(name):
        mask = top & (geom == geoms.index(name))
        f = np.zeros_like(loads)
        np.add.at(f, (t[mask] - 1, side[mask]), c[mask, 3])
        return f
    weight = r['weight_n']
    for step in range(1, n + 1):
        f = forces(f'iic_tread_{step}')
        ok = f[start:stop].max(axis=1) >= .35 * weight
        idx = np.arange(1, len(ok) + 1)
        streak = idx - np.maximum.accumulate(np.where(ok, 0, idx))
        reached = np.flatnonzero(streak >= round(.04 * hz))
        end = start + reached[0] + 1 if reached.size else valid
        loads[start:end] = f[start:end]
        if not reached.size:
            break
        passed.append(end)
        start = end
    land = forces('iic_landing')
    match(p[:, 10:], np.c_[loads, land], 'loads')
    require(np.array_equal(level, np.searchsorted(passed, t)), 'contact level')
    match(r['passed'], np.array(passed) / hz, 'passed')
    match(r['level'], len(passed), 'level')
    seq = start if len(passed) == n else None
    match(r['seq'], None if seq is None else seq / hz, 'seq')
    support = land[:stop] >= .1 * weight
    arrivals = np.flatnonzero((x[:stop] >= finish) & support.any(axis=1) &
                              (np.arange(1, stop + 1) >= (seq or steps + 1)))
    a = int(arrivals[0]) + 1 if arrivals.size else None
    origin = x[a-1] if a else None
    both = support[a-1:stop].any(axis=0) if a else [False, False]
    # Replay every candidate for the final vx check using the stored step indices.
    checks = r['checked_vx']
    candidates=[]
    if a:
        both_seen=np.logical_and.accumulate(np.maximum.accumulate(support[a-1:stop],axis=0),axis=1)[:,1]
        candidates=(np.flatnonzero(both_seen & support[a-1:stop].any(axis=1) &
            (x[a-1:stop] >= origin+landing_distance) & (upright[a-1:stop]>=.8)) + a).tolist()
    require(candidates == [e[0] for e in checks] and all(np.isfinite(e[1]) for e in checks),'terminal velocity checks')
    require([t0 for t0,vx in checks if vx>0]==([steps] if outcome=='complete' else []),'terminal velocity')
    if outcome == 'complete':
        require(a and all(both) and x[-1] >= origin + landing_distance and support[-1].any() and upright[-1] >= .8,
                'flat completion')
        totals['complete_forward_dx'] += int(x[-1] > x[-2])
    fixed=[]
    width=round(.04*hz)
    for end in passed:
        f=(loads[end-width:end]>=.35*weight).all(axis=0)
        fixed.append('L' if f[0] else 'R' if f[1] else 'M')
    flat_fixed=False
    if a:
        flat_fixed=all(any(np.all(leg[j:j+width]) for j in range(len(leg)-width+1))
                       for leg in (land[a-1:stop]>=.35*weight).T)
    strict=bool(outcome=='complete' and not extra and not angle.any() and
                (abs(dq)<=vmax).all() and (abs(effort)<=tmax).all() and (q>=edu_lo).all() and (q<=edu_hi).all())
    require(strict==(outcome=='complete' and not r['contact'] and not any(r['count']) and not r['edu_max']),'strict')
    if detail is not None:
        detail.append(dict(id=r['id'],index=r['index'],di=r['di'],level=len(passed),
           outcome=outcome,strict=strict,consistent_support=('M' not in fixed),flat_fixed=flat_fixed,
           foot_sequence=''.join(fixed),strong=(strict and 'M' not in fixed and flat_fixed),
           final_vx=checks[-1][1] if checks else None))
    first = np.flatnonzero(angle.any(axis=1))
    metrics = dict(arrive=a/hz if a else None, origin=origin, both=both, x=x[-1] if valid else 0,
                   max_x=x.max(initial=0), flat_m=x[-1]-origin if a else None,
                   overflat=angle[a:].sum() if a else 0,
                   first_violation=[(first[0]+1)/hz, np.searchsorted(passed, first[0]+1),
                                    bool(a and first[0] >= a)] if first.size else None)
    ticks = np.arange(len(u)) * (hz // 50)
    cmd = np.where(ticks >= hz, r['speed'], 0.)
    if approach is not None:
        stop, switch, start = approach
        require(50 < stop <= switch <= start <= len(cmd), 'approach timeline')
        require(approach_speed in (.10, .30), 'approach speed')
        cmd[50:stop] = approach_speed
        cmd[stop:start] = 0.
    fid = np.maximum(ticks - round(hz * r['delay']), 0) * depth // hz
    match(u[:, :4], np.c_[np.arange(len(u)), cmd, fid, ((fid * hz + depth-1) // depth)/hz], 'control')
    flat = (cmd > 0) & (ticks >= (a or steps + 1))
    metrics.update(cmd_ticks=(cmd > 0).sum(), vsum=u[cmd > 0, 4].sum(), flat_ticks=flat.sum(),
                   vflat=u[flat, 4].sum(), vmae=abs(u[flat, 4] - cmd[flat]).sum(),
                   frames=1 + (steps - int(outcome != 'timeout')) * depth // hz)
    for key, val in metrics.items():
        match(r[key], val, key)
    totals.update(episodes=1, physics_ticks=steps, pose_ticks=valid, control_ticks=len(u),
                  terrain_contact_rows=len(c), leg_events=len(events), frames=r['frames'])


def audit(archive, manifest, detail=None):
    pending, totals, outcomes = {}, Counter(), Counter()
    with open(manifest) as lines:
        for line in lines:
            rec = json.loads(line)
            require(rec['id'] not in pending, 'duplicate JSONL ID')
            pending[rec['id']] = rec
    require(pending, 'empty manifest')
    with tarfile.open(archive, 'r|*') as tar:
        for member in tar:
            path = PurePosixPath(member.name)
            if path.suffix != '.npz':
                continue
            try:
                require(member.isfile() and path.stem in pending, 'unexpected or duplicate NPZ')
                rec = pending.pop(path.stem)
                buf = tar.extractfile(member).read()
                require(hashlib.sha256(buf).hexdigest() == rec.pop('sha256'), 'sha256')
                with np.load(io.BytesIO(buf), allow_pickle=False) as z:
                    require(len(z.files) == len(set(z.files)), 'duplicate array')
                    check_episode(dict(z), rec, totals, detail)
                outcomes[rec['outcome']] += 1
            except Exception as exc:
                raise ValueError(f'{path}: {exc}') from exc
    require(not pending, f'missing {len(pending)} NPZ')
    return dict(verified=True, **totals, outcomes=dict(outcomes), terminal_world_vx_saved=True)


if __name__ == '__main__':
    print(json.dumps(audit(*sys.argv[1:])))
