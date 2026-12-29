"""Find signed per-axis reasons for protection stops using original states and bounds."""
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np


def triggering_axes(state, bounds, names, hardware):
    q, v, t = np.split(state, 3, axis=1)
    lo, hi, _, _, speed, torque = bounds
    count = hardware['position_limit_ticks']
    duration = hardware['torque_speed_limit_ticks']
    margin = hardware['position_trip_immediate_excess_rad']
    # Match verify_ticks and hardware_trip. Streaks apply to the axis, regardless of sign.
    sustained = (len(q) >= count) & ((q[-count:] < lo) | (q[-count:] > hi)).all(axis=0)
    result = []
    for delta, sign in ((q[-1]-hi,'+'),(lo-q[-1],'-')):
        ids = np.flatnonzero((delta > margin) | ((delta > 0) & sustained))
        result.extend(names[i]+sign for i in ids)
    if len(q) >= duration:
        for obs, cap, kind in ((v,speed,'speed'),(t,torque,'torque')):
            ids = np.flatnonzero((abs(obs[-duration:]) > cap).all(axis=0))
            result.extend(names[i]+' '+kind for i in ids)
    return result


def audit(d):
    hardware = json.loads((d/f'after{d.name[3]}/hardware.json').read_bytes())
    records = {v['id']: v for v in map(json.loads, (d/'trials.jsonl').read_text().splitlines())}
    assert len(records) == 200
    result = {di:Counter() for di in ('UP','DOWN')}
    with tarfile.open(d/'traces.tar', 'r|*') as archive:
        for member in archive:
            if not member.name.endswith('.npz'):
                continue
            record = records.pop(Path(member.name).stem)
            raw = archive.extractfile(member).read()
            assert sha256(raw).hexdigest()==record['sha256']
            with np.load(io.BytesIO(raw), allow_pickle=False) as data:
                axes = triggering_axes(data['state'],data['bounds'],data['joint_names'].tolist(),hardware)
            assert bool(axes)==(record['outcome']=='guard')
            result[record['di']].update(axes)
    assert not records
    return result


if __name__=='__main__':
    print(json.dumps({Path(k).name:audit(Path(k)) for k in sys.argv[1:]},indent=2))
