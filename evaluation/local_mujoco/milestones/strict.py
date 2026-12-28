"""Replay aligned MuJoCo tick archives. Keep individual records outside Git."""
from collections import Counter
from pathlib import Path
import hashlib
import io
import json
import sys
import tarfile

import numpy as np
from verify_ticks import require


def streaks(mask):
    """Return consecutive true lengths for each independent column."""
    t = np.arange(1, len(mask) + 1)[:, None]
    return t - np.maximum.accumulate(np.where(mask, 0, t), axis=0)


def sequence(loads, threshold, width):
    """[ticks, surfaces, feet]. Start the next tread on the following tick."""
    cursor, ends, feet = 0, [], []
    for i in range(loads.shape[1]):
        held = streaks(loads[cursor:, i] >= threshold) >= width
        rows = np.flatnonzero(held.any(axis=1))
        if not len(rows):
            break
        row = rows[0]
        cursor += int(row) + 1
        ends.append(cursor)
        feet.append('B' if held[row].all() else 'LR'[int(held[row, 1])])
    return ends, ''.join(feet)


def landing(p, load, end, weight, hz):
    if end is None:
        return False
    x, up = p[:, 0], p[:, 3]
    candidates = np.flatnonzero((np.arange(len(x))+1 >= end) & (x >= 3.9)
                                & (load.max(axis=1) >= .1 * weight))
    if not candidates.size:
        return False
    a = candidates[0]
    sustained = streaks(load[a:] >= .35 * weight).max(axis=0)
    return bool((sustained >= round(.04*hz)).all() and x[-1] >= x[a]+1.
                and load[-1].max() >= .1*weight and up[-1] >= .8
                and x[-1] > x[max(a, len(x)-1-round(.2*hz))])


def episode(z, r):
    hz, n = r['hz'], r['steps']
    weight = r['weight_n']
    bodies, geoms, joints = [z[key].tolist() for key in ('body_names','geom_names','joint_names')]
    c, p = z['contacts'], z['pose']
    foot = np.full(len(bodies), -1)
    for i, side in enumerate(('left','right')):
        foot[bodies.index(side+'_ankle_roll_link')] = i
    t, body, geom = c[:, :3].astype(int).T
    side = foot[body]
    surfaces = np.full(len(geoms), -1)
    for i, name in enumerate([f'iic_tread_{k}' for k in range(1,11)]+['iic_landing']):
        surfaces[geoms.index(name)] = i
    surf = surfaces[geom]
    mask = (side >= 0) & (surf >= 0) & (c[:,4] >= .95)
    loads = np.zeros((n,11,2))
    np.add.at(loads, (t[mask]-1, surf[mask], side[mask]), c[mask,3])
    width = round(.04*hz)
    ends, feet = sequence(loads[:,:10], .35*weight, width)
    flat = landing(p, loads[:,10], ends[-1] if len(ends)==10 else None, weight, hz)
    done = r['outcome'] == 'complete'
    final_vx = r.get('checked_vx',[])
    forward = bool(final_vx and final_vx[-1][0]==n and final_vx[-1][1]>0)
    extra = side < 0
    q, dq, tau = np.split(z['state'], 3, axis=1)
    lower, upper, edu_l, edu_u, speed, torque = z['bounds']
    target = z['control'][:,7:36]
    excesses = dict(urdf=np.maximum(lower-q,q-upper), edu=np.maximum(edu_l-q,q-edu_u),
                    velocity=abs(dq)-speed, torque=abs(tau)-torque,
                    raw_target=np.maximum(edu_l-target,target-edu_u))
    axis = {}
    for key, excess in excesses.items():
        over = excess > 0
        freq = 50 if key=='raw_target' else hz
        axis[key] = {joints[j]:[int(over[:,j].sum()),float(excess[:,j].max()),
                               float(1000*streaks(over[:,[j]]).max()/freq)]
                     for j in np.flatnonzero(over.any(axis=0))}
    clean = not any(axis[k] for k in ('urdf','edu','velocity','torque')) and not extra.any()
    require(clean == (not any(r['count']) and not r['contact'] and not r['edu_max']), 'limits')
    safe = done and clean and flat and forward and len(ends)==10
    skip = []
    if len(ends)<10:
        for k in range(len(ends)+1,11):
            if (streaks(loads[:,k] >= .35*weight) >= width).any():
                skip.append(k+1)
    air = np.ones(n,dtype=bool)
    air[t[side>=0]-1] = False
    contacts = {}
    for b in np.unique(body[extra]):
        ix = np.flatnonzero(body==b)
        ticks = np.unique(t[ix])
        contacts[bodies[b]] = dict(rows=len(ix), ticks=len(ticks),
            events=int(1+(np.diff(ticks)>round(.1*hz)).sum()),
            surface=geoms[geom[ix[0]]], first_s=float(ticks[0]/hz),
            peak_n=float(c[ix,3].max()))
    # A discontinuity in the reference floor alone can flip the termination test.
    edge_fall = False
    if n>1 and r['outcome']=='fall':
        h = np.clip(1+np.floor((p[-2:,0]-1.)/.29),0,10)
        floor = .18*(h if r['di']=='UP' else 10-h)
        edge_fall = bool(p[-1,3]>=.5 and floor[0]+.4<=p[-1,2]<floor[1]+.4)
    slip = vertical = None
    if 'contact_extra' in z:
        ext = z['contact_extra']
        ext = ext[(ext[:,3]>0)&(ext[:,0]<=n-int(r['outcome']=='guard'))]
        require(np.array_equal(ext[:,:8],c[:,:8]),'extended contacts')
        on = (side>=0)&(c[:,4]>=.95)
        if on.any():
            slip=float(np.average(np.linalg.norm(ext[on,11:13],axis=1),weights=c[on,3]))
        f = np.zeros_like(loads)
        np.add.at(f,(t[mask]-1,surf[mask],side[mask]),ext[mask,10])
        seq, _ = sequence(f[:,:10], .35*weight, width)
        vertical = len(seq)==10 and landing(p,f[:,10],seq[-1],weight,hz)
    return dict(id=r['id'],di=r['di'],index=r['index'],dist=r['dist'],y=r['initial_y_m'],
        outcome=r['outcome'],seq=feet,ticks=ends,level=len(ends),flat=flat,skip=skip,
        safe=safe,normal_clean=done and clean,vertical_support=vertical,axis=axis,
        contacts=contacts,edge_fall=edge_fall,slip=slip,
        air_ms=float(1000*streaks(air[:,None]).max()/hz),
        vx=r['vsum']/max(1,r['cmd_ticks']),flat_vx=r['vflat']/r['flat_ticks'] if r['flat_ticks'] else None,
        knee_negative=r['knee_min']<0,leg_events=len(r['events']),physics_ticks=n)


def summarize(rows):
    def mean(k):
        values=[x[k] for x in rows if x[k] is not None]
        return float(np.mean(values)) if values else None
    def counts(group):
        return [len(group),sum(x['outcome']=='complete' for x in group),sum(x['safe'] for x in group)]
    axis, contact = {}, {}
    for x in rows:
        for kind, entries in x['axis'].items():
            a = axis.setdefault(kind,{})
            for joint,(n,peak,ms) in entries.items():
                v=a.setdefault(joint,[0,0,0.,0.])
                v[:] = [v[0]+1,v[1]+n,max(v[2],peak),max(v[3],ms)]
        for name, event in x['contacts'].items():
            d=contact.setdefault(name,dict(episodes=0,events=0,ticks=0,peak_n=0,surfaces=Counter()))
            d['episodes']+=1
            d['events']+=event['events']
            d['ticks']+=event['ticks']
            d['peak_n']=max(d['peak_n'],event['peak_n'])
            d['surfaces'][event['surface']]+=1
    return dict(counts=counts(rows),outcomes=Counter(x['outcome'] for x in rows),
        treads=[sum(x['level']>=i for x in rows) for i in range(1,11)],
        first={k:counts([x for x in rows if x['seq'][:1]==k]) for k in ('L','R','B','')},
        distances=[counts([x for x in rows if lo<=x['dist']<hi])
                   for lo,hi in ((.4,.5),(.5,.6),(.6,.700001))],
        axis=axis,contacts=contact,skip=sum(bool(x['skip']) for x in rows),
        edge_fall=sum(x['edge_fall'] for x in rows),knee_negative=sum(x['knee_negative'] for x in rows),
        legacy_clean=sum(x['normal_clean'] for x in rows),leg_events=sum(x['leg_events'] for x in rows),
        mean_vx=mean('vx'),mean_flat_vx=mean('flat_vx'),mean_slip=mean('slip'),
        max_air_ms=max(x['air_ms'] for x in rows),ticks=sum(x['physics_ticks'] for x in rows),
        vertical_disagreement=sum(x['safe'] and x['vertical_support'] is False for x in rows))


def analyze(d):
    rows=[]
    manifest=list(map(json.loads,(d/'trials.jsonl').read_text().splitlines()))
    meta=json.loads((d/d.name/'meta.json').read_text())
    expected=meta['pt_sha256']
    if meta.get('category')=='OFFLINE_MODULE_CROSS':
        export=json.loads((d/d.name/'export.json').read_text())
        parents=export['parents']
        recipe_digest=None
        if expected is not None:
            require(meta.get('identity')=='module pair and frozen recipe', 'cross recipe type')
            folder=d/d.name
            recipe_digest=hashlib.sha256((folder/'residual.json').read_bytes()).hexdigest()
            recipe=json.loads((folder/'residual.json').read_text())
            proof=json.loads((folder/'feedback.json').read_text())
            require(proof==meta['feedback'] and proof['recipe_sha256']==expected==recipe_digest,
                    'cross recipe digest')
            require(proof['base_sha256']==recipe['base']==meta['module_pair_sha256']==meta['base_pt_sha256'],
                    'cross recipe parents')
            require(hashlib.sha256((folder/'feedback.onnx').read_bytes()).hexdigest()==proof['feedback_sha256'],
                    'cross feedback digest')
        require(set(parents)=={'actor','encoder'} and
                export['checkpoint'] is None and meta['update'] is None, 'module provenance')
        expected=hashlib.sha256(json.dumps(parents,sort_keys=True).encode()).hexdigest()
        require(expected==export['sha256']==meta['module_pair_sha256'], 'module pair digest')
        for name in ('actor.onnx','0-depth_encoder.onnx'):
            require(hashlib.sha256((d/d.name/'exported'/name).read_bytes()).hexdigest()==
                    export['files'][name], 'module digest')
        if recipe_digest is not None:
            expected=recipe_digest
    pending = {r['id']:r for r in manifest}
    require(len(manifest)==len(pending)==200,'trial count')
    with tarfile.open(d/'traces.tar','r|*') as tar:
        for member in tar:
            if not member.name.endswith('.npz'):
                continue
            r=pending.pop(Path(member.name).stem)
            data=tar.extractfile(member).read()
            require(hashlib.sha256(data).hexdigest()==r.pop('sha256'),'NPZ digest')
            require(r['pt']==expected and r['model']==d.name and
                    (r['speed'],r['rise'],r['go'],r['n'])==(.5,.18,.29,10),'profile')
            with np.load(io.BytesIO(data),allow_pickle=False) as z:
                require(json.loads(str(z['record']))==r,'record')
                rows.append(episode(z,r))
    require(not pending,'missing files')
    result={}
    for di in ('UP','DOWN'):
        part=[x for x in rows if x['di']==di]
        require(len(part)==100 and {x['index'] for x in part}==set(range(1,101)),'panel')
        result[di]=summarize(part)
        print(d.name,di,result[di]['counts'],result[di]['first'],result[di]['edge_fall'],flush=True)
    (d/'details.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows))
    (d/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    for path in sys.argv[1:]:
        analyze(Path(path))
