"""Compare prior G1 episodes against a richer replay without imputing missing data."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np


def load(p):
    return json.loads(p.read_text())


def rows(d):
    return {(r['di'],r['index']):r for r in map(json.loads,(d/'trials.jsonl').open())}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compare(old,new):
    expected=rows(old)
    seen=rows(new)
    assert expected.keys()==seen.keys() and len(expected)==200
    for part in ['exported/actor.onnx','exported/0-depth_encoder.onnx']:
        assert digest(old/old.name/part)==digest(new/new.name/part)
    assert (old/'ready').is_file() and (new/'ready').is_file()
    keys=('state','control','contacts','pose','bounds','joint_names','body_names','geom_names')
    matched={k:0 for k in keys}
    errors={k:0. for k in keys[:5]}
    out=dict(episodes=len(expected),matched=matched,abs_diff=errors,equal_outcome=0,equal_steps=0,
             initial_states=0,physics_ticks=0,original_missing=['root','contact_extra'])
    with tarfile.open(old/'traces.tar') as before,tarfile.open(new/'traces.tar') as after:
        def members(f):
            return {Path(m.name).stem:m for m in f if m.isfile() and m.name.endswith('.npz')}
        m1,m2=members(before),members(after)
        assert len(m1)==len(m2)==len(expected)
        for k,v in expected.items():
            w=seen[k]
            fields=('pt','hz','depth','delay','dist','initial_y_m','seed','speed','rise','go','n','profile')
            assert all(v[f]==w[f] for f in fields)
            out['initial_states']+=1
            out['equal_outcome']+=int(v['outcome']==w['outcome'])
            out['equal_steps']+=int(v['steps']==w['steps'])
            out['physics_ticks']+=w['steps']
            buf=before.extractfile(m1[v['id']]).read()
            replay=after.extractfile(m2[w['id']]).read()
            assert hashlib.sha256(buf).hexdigest()==v['sha256'] and hashlib.sha256(replay).hexdigest()==w['sha256']
            with np.load(io.BytesIO(buf),allow_pickle=False) as a,np.load(io.BytesIO(replay),allow_pickle=False) as b:
                assert not set(out['original_missing']).intersection(a.files)
                assert all(m in b.files for m in out['original_missing'])
                for q in keys:
                    x,y=a[q],b[q]
                    if q in errors:
                        if x.shape==y.shape:
                            valid=np.isfinite(x)&np.isfinite(y)
                            errors[q]=max(errors[q],float(np.max(abs(x[valid]-y[valid]),initial=0.)))
                        equal=np.array_equal(x,y,equal_nan=True)
                    else:
                        equal=np.array_equal(x,y)
                    matched[q]+=int(equal)
    out['exact']=all(v==len(expected) for v in matched.values()) and out['equal_outcome']==out['equal_steps']==200
    out['geometry']=load(new/'support_geometry.json')['aggregate']
    out['last_tread']=load(new/'last_tread.json')['aggregate']
    out['original']={w:s['counts'] for w,s in load(old/'summary.json').items()}
    out['rerun']={w:s['counts'] for w,s in load(new/'summary.json').items()}
    return out


if __name__=='__main__':
    report={m:compare(Path('boundary')/m,Path('pilots')/(m+'_recheck')) for m in sys.argv[2:]}
    assert report
    Path(sys.argv[1]).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for m,entry in report.items():
        print(m,entry['exact'],entry['matched'],entry['geometry'],flush=True)
