"""Test warning times on saved pitch trajectories without changing a torque, guard or verdict."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from verify_ticks import require

LEAD_MS = (18, 24, 30, 36, 42, 60)
PAD = .03


def warning(q, v, low, high, ms):
    x = q + (.001 * ms) * v
    return np.where(x < low + PAD, -1, np.where(x > high - PAD, 1, 0))


def evaluate(q, v, low, high, confirmed, tally):
    # Control interval j uses the state after 4*j physics steps. Do not read the new command's result.
    hit = np.flatnonzero((q < low) | (q > high))
    at = int(hit[0]) if len(hit) else len(q) - 1
    ticks = np.arange(4, at + 1, 4)
    obs = ticks - 1
    marks = {ms:warning(q[obs],v[obs],low,high,ms) for ms in LEAD_MS}
    if confirmed:
        require(not len(hit), 'unsafe reference')
        for ms, alerts in marks.items():
            a = tally[str(ms)]
            extra = (alerts != 0) & (marks[18] == 0)
            a['clean_episodes'] += 1
            a['clean_observations'] += len(obs)
            a['clean_alerts'] += int(np.count_nonzero(alerts))
            a['added_alerts'] += int(extra.sum())
            a['clean_affected'] += int(extra.any())
    if len(hit):
        require(len(obs)>=2, 'not enough early observations')
        sg = -1 if q[at] < low else 1
        require(ticks[-1] == 4*(at//4), 'wrong control time')
        for ms, alerts in marks.items():
            a = tally[str(ms)]
            a['episodes_with_breach'] += 1
            a['last'] += int(alerts[-1]==sg)
            a['one_cycle_before'] += int(alerts[-2]==sg)
            a['two_cycles_before'] += int(len(obs)>=3 and alerts[-3]==sg)
            a['previous_moving_toward'] += int(v[obs[-2]]*sg > 0.)
            a['last_new'] += int(alerts[-1]==sg and marks[18][-1]!=sg)
            a['prior_new'] += int(alerts[-2]==sg and marks[18][-2]!=sg)


def audit(folder):
    require(json.loads((folder/'verified.json').read_text())['verified'], 'validated trajectories')
    rows = {r['id']:r for r in map(json.loads,(folder/'details.jsonl').read_text().splitlines())
            if r['di']=='DOWN'}
    table = {r['id']:r for r in map(json.loads,(folder/'trials.jsonl').read_text().splitlines())}
    require(len(rows)==100 and len(table)==200, 'panel')
    info = json.loads((folder/'support_geometry.json').read_text())['episodes']
    result = {leg:{str(ms):Counter() for ms in LEAD_MS} for leg in ('right','left')}
    with tarfile.open(folder/'traces.tar','r|*') as tar:
        for member in tar:
            key = Path(member.name).stem
            if key not in rows or not member.name.endswith('.npz'):
                continue
            row = rows.pop(key)
            buf = tar.extractfile(member).read()
            require(hashlib.sha256(buf).hexdigest()==table[key]['sha256'], 'trial digest')
            geom = info.get(key)
            clean = bool(row['safe'] and geom and geom['geometry'] and geom['landing'] and not geom['contact'])
            with np.load(io.BytesIO(buf),allow_pickle=False) as z:
                r = json.loads(str(z['record']))
                require(r['id']==key and r['hz']==200 and r['speed']==table[key]['speed'], 'schedule')
                state = z['state']
                require(len(z['control']) == (len(state)+3)//4, 'duty cycle')
                for side in result:
                    joint = side+'_ankle_pitch_joint'
                    j = z['joint_names'].tolist().index(joint)
                    low, high = z['bounds'][2:4,j]
                    require(max(abs(low+.87267), abs(high-.5236))<1.e-5,'angle limits')
                    q = state[:,j]
                    require(bool(((q<low)|(q>high)).any())==(joint in row['axis']['edu']), 'first breach')
                    evaluate(q,state[:,j+29],low,high,clean,result[side])
    require(not rows, 'missing trajectory')
    return dict(model=folder.name, command_mps=r['speed'], pad_rad=PAD, stats=result)


if __name__=='__main__':
    out = Path(sys.argv[1])
    docs = [audit(Path(f)) for f in sys.argv[2:]]
    out.write_text(json.dumps(docs,indent=2,allow_nan=False)+'\n')
    for d in docs:
        print(d['model'])
        for side, table in d['stats'].items():
            print(side,[(k,a['episodes_with_breach'],a['last'],a['one_cycle_before'],
                  a['previous_moving_toward'],a['clean_affected'],a['added_alerts']) for k,a in table.items()])
