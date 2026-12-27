"""Compare fixed PhysX support by the existing image-only approach term."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def evaluate(name):
    records=[]
    for path in sorted(Path('physx').glob(name+'[0-9]*')):
        doc=read(path/'verified.json')
        meta=read(path/'meta.json')
        assert not doc['rtx'] and not doc['lag']
        index=read(path/'summary.json')['archives']
        first=path/min(index)
        import hashlib
        assert hashlib.sha256(first.read_bytes()).hexdigest()==index[first.name]
        with np.load(first,allow_pickle=False) as data:
            means=data['ctrl_depth_mean'][0]
            assert data['ctrl_tick'][0]==0
            np.testing.assert_allclose(means,data['ctrl_depth'][0].mean(axis=(-2,-1)).reshape(-1),atol=1.e-6,rtol=0)
        assert len(means)==len(doc['episodes'])
        for j,r in enumerate(doc['episodes']):
            assert r['id']==meta['indices'][j]
            records.append(dict(key=r['id'],di=r['id'].split('_')[0],distance=1-meta['root'][j][0],
                                depth=float(means[j]),safe=r['safe'],contact=r['contact'],first=r['seq'][:1]))
    assert len(records)==len(set(r['key'] for r in records))==200
    def stats(a):
        obj=dict(n=len(a),safe=sum(v['safe'] for v in a),body=sum(v['contact'] for v in a),
                 first=Counter(v['first'] for v in a))
        if a:
            for k in ['depth','distance']:
                x=[v[k] for v in a]
                obj[k]=[float(min(x)),float(np.median(x)),float(max(x))]
        return obj
    out={}
    for di in ('UP','DOWN'):
        a=[v for v in records if v['di']==di]
        assert len(a)==100
        out[di]=dict(active=stats([v for v in a if v['depth']<.531]),
                     inactive=stats([v for v in a if v['depth']>=.531]),
                     saturated=stats([v for v in a if v['depth']<=.519]))
    return out


if __name__=='__main__':
    print(json.dumps({v:evaluate(v) for v in sys.argv[1:]},indent=2,allow_nan=False))
