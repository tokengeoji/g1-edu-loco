"""Paired changes on the fixed 100 + 100 starts under controlled frame changes."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text())


def select(path, policy):
    assert (path/'ready').is_file()
    for f, h in policy.items():
        assert hashlib.sha256((path/path.name/f).read_bytes()).hexdigest() == h
    rows = list(map(json.loads, (path/'details.jsonl').read_text().splitlines()))
    assert len(rows) == 200 and read(path/'verified.json')['verified']
    contacts = read(path/'support_geometry.json')
    torso = read(path/'torso.json')
    assert len(torso) == 200 and all(torso.values())
    keyed = {}
    for row in rows:
        start = row['di'], row['index'], row['dist'], row['y']
        assert start not in keyed
        key = row['id']
        assert row['safe'] == (key in contacts['episodes'])
        assert torso[key]['error'] < 1.e-6
        values = contacts['episodes'].get(key)
        ok = bool(values and values['geometry'] and values['landing'] and not values['contact'])
        keyed[start] = dict(complete=row['outcome']=='complete', safe=row['safe'], confirmed=ok)
    result = dict(max_torso_error=max(v['error'] for v in torso.values()),
                  max_toe_error=read(path/'toe.json')['max_error'])
    for side in ['UP', 'DOWN']:
        g = contacts['aggregate'][side]
        a = [v for k,v in keyed.items() if k[0]==side]
        counts = {k:sum(v[k] for v in a) for k in ('complete','safe','confirmed')}
        assert len(a)==100 and [100,counts['complete'],counts['safe']]==read(path/'summary.json')[side]['counts']
        assert counts['confirmed']==g['confirmed'] and counts['safe']==g['tested']
        result[side] = dict(n=len(a), **counts, support=g)
    result['DOWN']['last'] = read(path/'last_tread.json')['aggregate']
    return keyed,result


def compare(base):
    paths = ['residual.json','exported/actor.onnx','exported/0-depth_encoder.onnx','feedback.onnx','feedback.json']
    policy = {p:hashlib.sha256((base/base.name/p).read_bytes()).hexdigest() for p in paths}
    ref,summary = select(base,policy)
    out = dict(policy=policy, official=summary)
    for kind in ['lift','frames']:
        x,result = select(base.with_name(base.name+'_usd_'+kind),policy)
        assert ref.keys()==x.keys()
        for side in ['UP','DOWN']:
            for field in ['complete','safe','confirmed']:
                changes=Counter((ref[k][field],x[k][field]) for k in ref if k[0]==side)
                result[side][field+'_pairs'] = dict(gained=changes[False,True], lost=changes[True,False],
                                                  both=changes[True,True], neither=changes[False,False])
        out[kind] = result
    return out


if __name__=='__main__':
    print(json.dumps(compare(Path('pilots')/sys.argv[1]),indent=2,allow_nan=False))
