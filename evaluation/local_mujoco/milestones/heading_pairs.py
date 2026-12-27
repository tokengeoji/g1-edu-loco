"""Compare relative yaw from archived Actor inputs on paired initial conditions."""
from pathlib import Path
import hashlib
import io
import json
import tarfile

import numpy as np
from heading_probe import reconstruct, sample
import sys


def readings(obs):
    gyro = obs[:,:24].reshape(-1,8,3)
    gravity = obs[:,24:48].reshape(-1,8,3)
    if not all(np.array_equal(t[1:,:-1],t[:-1,1:]) for t in (gyro,gravity)):
        raise ValueError("observation history order")
    if not np.allclose(np.linalg.norm(gravity[:,-1],axis=1),1.,atol=1.e-5):
        raise ValueError("gravity")
    if not ((obs[:50,69:72]==0).all() and (obs[50:,69:72]==[.5,0.,0.]).all()):
        raise ValueError("command")
    # Match the 20 ms origin used by the independent kinematic reconstruction.
    return np.rad2deg(reconstruct(gravity[1:,-1].astype(float),gyro[1:,-1].astype(float)/.25))


def panel(n):
    folder = Path(f'boundary/gpu1_u{n}')
    path = Path(f'audit/shadow_{n}/observations.tar')
    trials = {r['id']:r for r in map(json.loads,(folder/'trials.jsonl').read_text().splitlines())}
    info = {r['id']:r for r in map(json.loads,(folder/'details.jsonl').read_text().splitlines())}
    result = {}
    with tarfile.open(path) as tar:
        for line in tar.extractfile('observations/hashes.txt').read().decode().splitlines():
            name,sha,count = line.split()
            data = tar.extractfile('observations/'+name+'.npz').read()
            if hashlib.sha256(data).hexdigest()!=sha:
                raise ValueError("observation digest")
            r = trials.pop(name)
            d = info.pop(name)
            with np.load(io.BytesIO(data), allow_pickle=False) as z:
                obs = z['obs']
            if obs.shape!=(int(count),896) or len(obs)!=(r['steps']+3)//4 or r['hz']!=200:
                raise ValueError("policy clock")
            yaw = readings(obs)
            result[r['di'],r['index']] = dict(
                start=(r['dist'],r['initial_y_m'],r['seed']), outcome=r['outcome'],
                first=d['seq'][:1], at={j:float(yaw[min(len(yaw),tick//4)-1]) for j,tick in enumerate(d['ticks'],1)})
    if trials or info or len(result)!=200:
        raise ValueError("trial count")
    return result


def replay(xml):
    import mujoco as mj
    m = mj.MjModel.from_xml_path(xml)
    d = mj.MjData(m)
    with tarfile.open(fileobj=sys.stdin.buffer,mode='r|*') as arc:
        for f in arc:
            if f.name.endswith('.npz'):
                data = arc.extractfile(f).read()
                with np.load(io.BytesIO(data),allow_pickle=False) as z:
                    row = sample(mj,m,d,z)
                print(json.dumps(dict(key=Path(f.name).stem,sha=hashlib.sha256(data).hexdigest(),
                                      at={k:v[0] for k,v in row['at'].items()}),allow_nan=False))


def latest(n):
    d = Path(f'boundary/gpu1_u{n}')
    trials = {r['id']:r for r in map(json.loads,(d/'trials.jsonl').read_text().splitlines())}
    details = {r['id']:r for r in map(json.loads,(d/'details.jsonl').read_text().splitlines())}
    out = {}
    for line in sys.stdin:
        record = json.loads(line)
        trial = trials.pop(record['key'])
        detail = details.pop(record['key'])
        at = {int(k):v for k,v in record['at'].items()}
        if trial["sha256"] != record["sha"] or len(at)!=detail['level'] or detail['ticks'] != [
                round(s*trial["hz"]) for s in trial['passed']]:
            raise ValueError('trace digest or support times')
        out[trial["di"],trial["index"]] = dict(
            start=(trial['dist'],trial['initial_y_m'],trial['seed']),
            outcome=trial['outcome'],first=detail['seq'][:1],at=at)
    if trials or details or len(out)!=200:
        raise ValueError("trial count")
    return out


def changes(first, last, di):
    if (first.keys() != last.keys() or any(first[i]['start']!=last[i]['start'] for i in first)):
        raise ValueError('unpaired starting state')
    ids = [i for i in first if i[0]==di]
    if len(ids)!=100:
        raise ValueError('per direction count')
    rows = {}
    for j in range(1,11):
        eligible = [i for i in ids if j in first[i]['at'] and j in last[i]['at']]
        groups = dict(matched=eligible,
                      same_first=[i for i in eligible if first[i]['first']==last[i]['first']],
                      lost=[i for i in eligible if first[i]['outcome']=='complete' and last[i]['outcome']!='complete'])
        rows[j] = {}
        for k,items in groups.items():
            if not items:
                continue
            a,b = [np.array([panel[i]['at'][j] for i in items]) for panel in (first,last)]
            rows[j][k] = dict(n=len(items),previous=float(np.median(a)),current=float(np.median(b)),
                    delta_quartiles=np.percentile(b-a,[25,50,75]).tolist(),
                    larger_absolute_yaw=int((abs(b)>abs(a)).sum()))
    return rows


def report(n):
    panels = {1000:panel(1000),1050:panel(1050),n:latest(n)}
    return {f'{a}_{b}':{d:changes(panels[a],panels[b],d) for d in ('UP','DOWN')}
            for a,b in ((1000,1050),(1050,n),(1000,n))}


if __name__=='__main__':
    if sys.argv[1]=='replay':
        replay(sys.argv[2])
    else:
        print(json.dumps(report(int(sys.argv[1])),indent=2,allow_nan=False))
