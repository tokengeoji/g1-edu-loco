"""Replay the full training clock. Open episodes are reported separately at the last cut."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from check_ticks import crossing, rebuild_contacts, read, require, END


def pitch_overlap(geometry,meta,pose):
    require(geometry['usd']==meta['usd'],'pitch USD layers')
    samples = np.asarray(geometry['samples'])
    require(samples.shape==(2,26,3) and abs(samples).max()<=.03,'pitch samples')
    out = []
    for j,kind in enumerate(meta['directions']):
        g = geometry[kind]
        p = pose[:,j].astype(float)
        w,x,y,z = p[...,3:].transpose(2,0,1)
        mat = np.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                        2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                        2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),axis=-1)
        xyz = samples @ mat.reshape(*w.shape,3,3).swapaxes(-1,-2) + p[:,:,None,:3]
        a,b,c = xyz.transpose(3,0,1,2)
        left,right,width = g['bounds']
        idx = np.searchsorted(g['edges'],a,side='right').clip(max=len(g['heights'])-1)
        inside = (a>=left)&(a<=right)&(abs(b-meta['lanes_y'][j])<width)
        out.append((inside&(c-meta['lanes_z'][j]<=np.asarray(g['heights'])[idx])).any(-1))
    return np.stack(out,1)


def judge_episode(data,meta,hw,j,begin,end,reason):
    # Include a terminal sample for safety. Training judges only credit support on admitted ticks.
    def get(k):
        return data[k][begin:end,j]
    w = get('weight')
    assert w.min()==w.max() and w[0]>0. and get('active').all()
    q = get('q')
    lo,hi = np.asarray(hw['position_trip_urdf_bounds_rad']).T
    excess = dict(urdf=np.maximum(lo-q,q-hi),
                  edu=np.maximum(hw['position_lower_rad']-q,q-hw['position_upper_rad']),
                  speed=abs(get('dq'))-hw['max_speed_rad_s'], torque=abs(get('torque'))-hw['max_motor_torque_nm'])
    violations = {k:[hw['order_physx'][a] for a in np.flatnonzero((v>0).any(0))] for k,v in excess.items()}
    pose,feet = get('torso_pose'),get('foot_pose')
    forward = pose[:,0].astype(float)
    xs = np.column_stack((forward,feet[:,:,0]))
    ys = np.column_stack((pose[:,1],feet[:,:,1])).astype(float)-meta['lanes_y'][j]
    inside = bool((xs>=0).all() and (xs<=6.4).all() and (abs(ys)<.65).all() and not get('floor').any())
    eligible = len(w)-int(reason in (1,2,3,4))
    threshold = .35*w[0]
    top = get('vertical')
    cursor = 0
    steps = ''
    for level in range(10):
        ok = crossing(top[:eligible,level],cursor,threshold)
        if ok is None:
            break
        cursor,leg = ok
        steps += 'LR'[leg]
    start = np.flatnonzero((forward>=3.90)&(np.arange(len(w))+1>=cursor)&(get('landing').max(1)>=.1*w))
    flat = False
    dx = None
    if len(steps)==10 and len(start):
        a = int(start[0])
        dx = float(forward[-1]-forward[a])
        route = top[:,10]
        flat = bool(dx>=1. and all(crossing(route[:,b:b+1],a,threshold) for b in range(2))
                    and 1-2*(pose[-1,4:6]**2).sum()>=.8 and get('torso_vel')[-1,0]>0
                    and route[-1].max()>=.1*w[-1] and forward[-1]>forward[max(a,len(w)-41)])
    pitch = int(get('pitch').any(1).sum())
    contact = Counter(name for t,name in data['other'][j] if begin<t<=end)
    clean = not pitch and not contact and not any(violations.values())
    safe = bool(reason==5 and inside and flat and clean)
    return dict(lane=j,direction=meta['directions'][j],first=begin==0,start_tick=begin+1,end_tick=end,
                outcome=END[reason],steps=steps,dx=dx,flat=flat,inside=inside,violations=violations,
                pitch=pitch,contacts=dict(contact),clean=clean,safe=safe)


def audit(folder,hardware,geometry):
    info = read(folder/'sample.json')
    n = info['lanes']
    require(info['joints']==hardware['order_physx'] and info['steps']==420,'training hardware')
    parts = []
    for i,win in enumerate(info['windows']):
        a,b = folder/f'ticks{i}.npz', folder/f'batch{i}.npz'
        require(sha256(a.read_bytes()).hexdigest()==win['ticks'] and
                sha256(b.read_bytes()).hexdigest()==win['batch'],'training sample digest')
        with np.load(a) as z:
            parts.append({k:z[k] for k in ('q','dq','torque','weight','torso_pose','torso_vel','foot_pose',
                        'floor','pitch_pose','knee','active','failed','contacts','load','tick')})
        with np.load(b) as z:
            age = z['episode_tick']
            dur = np.where(z['terminal'],z['terminal_tick']-age,4)
            expected = np.arange(4)[None,:,None]<dur.reshape(-1,1,n)
            np.testing.assert_array_equal(parts[-1]['active'],expected.reshape(-1,n))
            rows = np.zeros_like(expected,dtype=int)
            i0,j0 = np.where(z['terminal'].reshape(-1,n))
            rows[i0,dur.reshape(-1,n)[i0,j0]-1,j0] = z['reason'].reshape(-1,n)[i0,j0]
            parts[-1].update(reason=rows.reshape(-1,n),reset=(age==0).reshape(-1,n))
    data = {k:np.concatenate([row[k] for row in parts]) for k in parts[0]}
    np.testing.assert_array_equal(data['tick'],np.arange(1,len(data['tick'])+1))
    data['contact'] = data.pop('contacts')
    names,normal,vertical,data['other'] = rebuild_contacts(data,info)
    order = [names.index('iic_tread_'+str(l)) for l in range(1,11)]+[names.index('iic_landing')]
    data['vertical'] = vertical[:,:,order]
    data['landing'] = normal[:,:,order[-1]]
    data['pitch'] = pitch_overlap(geometry,info,data['pitch_pose'])
    gap = np.full((n,2),20)
    events = np.zeros_like(data['knee'])
    for i,hit in enumerate(data['knee']|data['pitch']):
        if i%4==0:
            gap[data['reset'][i//4]] = 20
        live = (data['active'][i]&~data['failed'][i])[:,None]
        hit = hit&live
        events[i] = hit&(gap>=20)
        gap = np.where(hit,0,gap+live)
    for i,win in enumerate(info['windows']):
        count = events[i*1680:(i+1)*1680].sum((0,1)).tolist()
        require(count==win['raw']['leg_collision_events_lr'],f'leg event mismatch {count}')
    episodes = []
    for j in range(n):
        starts = 4*np.flatnonzero(data['reset'][:,j])
        terminals = np.flatnonzero(data['reason'][:,j])
        assert starts[0]==0
        assert np.array_equal(starts[1:],4*(terminals[terminals<len(events)-4]//4+1))
        for begin in starts:
            endings = terminals[terminals>=begin]
            end = int(endings[0]+1) if len(endings) else len(events)
            episodes.append(judge_episode(data,info,hardware,j,int(begin),end,int(data['reason'][end-1,j])))
    require(sum(v['outcome']=='complete' for v in episodes)==sum(
        win['raw']['outcomes'].get('complete',0) for win in info['windows']),'terminal counts')
    return dict(seed=info['seed'],checkpoint=info['checkpoint'],events=events.sum((0,1)).tolist(),episodes=episodes)


def summarize(rows):
    closed = [v for v in rows if v['outcome']!='open']
    complete = [v for v in closed if v['outcome']=='complete']
    def stats(group):
        return dict(n=len(group),outcomes=dict(Counter(v['outcome'] for v in group)),
                    steps=[sum(len(v['steps'])>=l for v in group) for l in range(1,11)],
                    clean=sum(v['clean'] for v in group),flat=sum(v['flat'] for v in group),
                    safe=sum(v['safe'] for v in group),pitch=sum(bool(v['pitch']) for v in group),
                    contact=sum(bool(v['contacts']) for v in group),inside=sum(v['inside'] for v in group),
                    by_link=dict(Counter(k for v in group for k in v['contacts'])),
                    joints={k:dict(Counter(j for v in group for j in v['violations'][k]))
                            for k in ('urdf','edu','speed','torque')})
    return dict(censored=len(rows)-len(closed),closed=stats(closed),complete=stats(complete),
                first=stats([v for v in closed if v['first']]))


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[3]),read(Path(sys.argv[1])),read(Path(sys.argv[2]))),allow_nan=False))
