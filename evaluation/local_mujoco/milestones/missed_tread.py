"""Diagnose the first missing sequential support on an unchanged fixed panel."""
from collections import Counter,defaultdict
from pathlib import Path
import io
import json
import sys
import tarfile

import numpy as np
from strict import streaks
from verify_ticks import require


def stop_reason(z,hz):
    names=z['joint_names'].tolist()
    lo,hi,_,_,vmax,tmax=z['bounds']
    q,dq,eff=np.split(z['state'],3,axis=1)
    pos=np.maximum(lo-q,q-hi)
    reason=[]
    for label,mask,width in [('angle_0.05',pos>.05,1), ('angle_continuous',pos>0,round(.30*hz)),
                             ('speed_continuous',abs(dq)>vmax,round(.10*hz)),
                             ('torque_continuous',abs(eff)>tmax,round(.10*hz))]:
        if len(mask)>=width:
            for j in np.flatnonzero(mask[-width:].all(axis=0)):
                reason.append(names[j]+'_'+label)
    return reason


def inspect(z, detail):
    r=json.loads(str(z['record']))
    require(r['id']==detail['id'] and r['di']=='DOWN' and r['n']==10, 'direction or matching')
    i=detail['level']
    require(i<10 and i==len(detail['seq'])==len(detail['ticks']),'support sequence')
    tick=detail['ticks'][-1] if i else 0
    trips=stop_reason(z,r['hz'])
    require(bool(trips)==(r['outcome']=='guard'),'guard source')
    count=r['steps']-int(r['outcome']=='guard')
    names=z['body_names'].tolist()
    geom=z['geom_names'].tolist()
    foot=np.full(len(names),-1)
    for j,side in enumerate(['left','right']):
        foot[names.index(side+'_ankle_roll_link')]=j
    tread=np.full(len(geom),-1)
    for j in range(10):
        tread[geom.index('iic_tread_'+str(j+1))]=j
    tread[geom.index('iic_landing')]=10
    c=z['contacts']
    t,b,g=c[:,:3].astype(int).T
    side,surface=foot[b],tread[g]
    width=round(.04*r['hz'])
    mask=(side>=0)&(c[:,4]>=.95)&(c[:,3]>0)&(t>tick)&(t<=count)
    wanted=mask&(surface==i)
    loads=np.zeros((count-tick,2))
    np.add.at(loads,(t[wanted]-tick-1,side[wanted]),c[wanted,3])
    peak=loads.max(axis=0,initial=0.)/r['weight_n']
    longest=streaks(loads>=.35*r['weight_n']).max(axis=0,initial=0)
    require(int(longest.max())<width,'lost support actually held')
    # Stronger evidence than a single touch on a later tread. Require 40 ms on one foot.
    first_later=None
    for j in range(i+1,11):
        m=mask&(surface==j)
        if not m.any():
            continue
        later=np.zeros_like(loads)
        np.add.at(later,(t[m]-tick-1,side[m]),c[m,3])
        where,which=np.where(streaks(later>=.35*r['weight_n'])>=width)
        if len(where):
            item=(int(where[0]),j,int(which[0]))
            if first_later is None or item<first_later:
                first_later=item
    right=np.isin(b,[names.index('right_knee_link'),names.index('right_ankle_pitch_link')])
    window_right=right & (t>tick) & (t<=count)
    ext=z['contact_extra']
    ext=ext[(ext[:,3]>0)&(ext[:,0]<=count)]
    require(np.array_equal(c[:,:8],ext[:,:8]),'contact order')
    def top(j):
        exact=np.zeros_like(loads)
        lo=1.+j*.29
        hi=lo+.29 if j<10 else 6.4
        z0=.18*max(0,9-j)
        ok=mask&(surface==j)&(c[:,5]>=lo-1e-8)&(c[:,5]<=hi+1e-8)&(abs(c[:,6])<=.65+1e-8)
        ok &= abs(c[:,7]-.5*ext[:,-1]*c[:,4]-z0)<1e-6
        np.add.at(exact,(t[ok]-tick-1,side[ok]),ext[ok,10])
        return (streaks(exact>=.35*r['weight_n'])>=width).any(0)
    pending_exact=bool(top(i).any())
    held_exact=right_by_end=False
    if first_later is not None:
        end,j,which=first_later
        held_exact=bool(top(j)[which])
        right_by_end=bool((window_right&(t<=tick+end+1)).any())
        # Contact coordinates for the first supported window, weighted by positive normal force.
        m=mask&(surface==j)&(side==which)&(t>tick+end+1-width)&(t<=tick+end+1)
        x=float(np.average(c[m,5],weights=c[m,3]))
        delta=1000*(x-(1.+(i+1)*.29))
        later_name=('LR'[which]+str(j+1)) if j<10 else 'LR'[which]+'landing'
    else:
        delta=later_name=None
    return dict(missing=i+1,trips=trips,prefix=detail['seq'],outcome=r['outcome'],later=later_name,
                pending_exact=pending_exact,later_exact=held_exact,right_by_end=right_by_end,
                after_previous=bool(window_right.any()),offset_mm=delta,peak=peak,ms=1000*longest/r['hz'],
                ankle_pitch=bool('right_ankle_pitch_link' in detail['contacts']),
                knee=bool('right_knee_link' in detail['contacts']))


def counts(values):
    return dict(Counter(values))


def summarize(v):
    offset=[x['offset_mm'] for x in v if x['offset_mm'] is not None]
    result=dict(n=len(v),prefix=counts(x['prefix'] for x in v),outcome=counts(x['outcome'] for x in v),
                later=counts(x['later'] or 'none' for x in v),right_ankle=sum(x['ankle_pitch'] for x in v),
                right_knee=sum(x['knee'] for x in v),
                later_offset_median_mm=float(np.median(offset)) if offset else None)
    result['trip_axes']=counts(axis for x in v for axis in x['trips'])
    for key in ('pending_exact','later_exact','right_by_end','after_previous'):
        result[key]=sum(x[key] for x in v)
    for i,k in enumerate(('left','right')):
        peak=[x['peak'][i] for x in v]
        result[k]=dict(no_positive_load=sum(int(f==0) for f in peak),above_threshold=sum(int(f>=.35) for f in peak),
                       max_ms=float(max(x['ms'][i] for x in v)),median_peak_bw=float(np.median(peak)))
    return result


def panel(d):
    cases={r['index']:r for r in map(json.loads,open(d/'details.jsonl')) if r['di']=='DOWN'}
    require(len(cases)==100,'expected 100 downward starts')
    return cases


def check(before,now):
    a,b=panel(before),panel(now)
    require(set(a)==set(b) and all((a[k]['dist'],a[k]['y'])==(b[k]['dist'],b[k]['y']) for k in a),'starts')
    shifts=[]
    for i in range(1,11):
        x={k for k,r in a.items() if r['level']>=i}
        y={k for k,r in b.items() if r['level']>=i}
        shifts.append(dict(tread=i,old=len(x),new=len(y),lost=len(x-y),gained=len(y-x)))
    for j in range(1,10):
        v=shifts[j]
        v['previous_support']={}
        for side in ('L','R','B'):
            group=[r for r in b.values() if r['level']>=j and r['seq'][j-1]==side]
            v['previous_support'][side]=dict(n=len(group),missed=sum(r['level']==j for r in group))
        require(sum(r['n'] for r in v['previous_support'].values())==shifts[j-1]['new'],'foot split')
    needed={r['id']:r for r in b.values() if r['level']<10}
    missing=defaultdict(list)
    with tarfile.open(now/'traces.tar','r|*') as f:
        for member in f:
            name=Path(member.name).stem
            if member.name.endswith('.npz') and name in needed:
                with np.load(io.BytesIO(f.extractfile(member).read()),allow_pickle=False) as z:
                    v=inspect(z,needed.pop(name))
                missing[v['missing']].append(v)
    require(not needed,'incomplete input archive')
    return dict(previous=before.name,current=now.name,down=shifts,
                missing={k:summarize(v) for k,v in sorted(missing.items())})


if __name__=='__main__':
    print(json.dumps(check(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
