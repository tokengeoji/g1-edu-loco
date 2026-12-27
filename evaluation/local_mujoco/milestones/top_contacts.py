"""Match first positive-load body contact on ascent to the end of support on the tenth tread."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np


def stats(values):
    if not values:
        return dict(n=0)
    assert np.isfinite(values).all()
    return dict(n=len(values),minimum=float(min(values)),median=float(np.median(values)),maximum=float(max(values)))


def analyze(path):
    details={a['id']:a for a in map(json.loads,(path/'details.jsonl').read_text().splitlines()) if a['di']=='UP'}
    hashes={a['id']:a['sha256'] for a in map(json.loads,(path/'trials.jsonl').read_text().splitlines()) if a['di']=='UP'}
    toe={a['id']:a for a in json.load(open(path/'toe.json'))['episodes'] if a['direction']=='UP'}
    assert details.keys()==hashes.keys()==toe.keys() and len(details)==100
    assert json.load(open(path/'verified.json'))['verified']
    signals=[]
    with tarfile.open(path/'traces.tar','r|*') as archive:
        for member in archive:
            key=Path(member.name).stem
            if not member.name.endswith('.npz') or key not in details:
                continue
            b=archive.extractfile(member).read()
            assert hashlib.sha256(b).hexdigest()==hashes[key]
            r=details.pop(key)
            with np.load(io.BytesIO(b),allow_pickle=False) as z:
                record=json.loads(str(z['record']))
                assert record['id']==key and record['hz']==200 and record['n']==10
                assert record['rise']==.18 and record['go']==.29
                c=z['contact_extra']
                bodies=z['body_names'].tolist()
                terrain=z['geom_names'].tolist()
                feet=[bodies.index(side+'_ankle_roll_link') for side in ('left','right')]
                hits=c[~np.isin(c[:,1],feet)&(c[:,3]>0)]
                assert bool(len(hits))==bool(r['contacts'])
                top=False
                if len(hits):
                    hit=hits[0]
                    assert hit[0]==round(200*min(h['first_s'] for h in r['contacts'].values()))
                    top=terrain[int(hit[2])]=='iic_tread_10'
                final=len(r['ticks'])==10
                signal=dict(first=r['seq'][:1],safe=r['safe'],top=top,final=final)
                if top:
                    signal.update(body=bodies[int(hit[1])],height_mm=1000*(hit[7]-1.8),
                                  from_edge_mm=1000*(hit[5]-3.61),normal_z=hit[4],
                                  loaded_up=bool(hit[4]>=.95),time=hit[0]/200)
                if final:
                    foot=r['seq'][9]
                    if top:
                        signal.update(after_ms=(int(hit[0])-r['ticks'][9])*5)
                    values=[v*1000 for k,f,v in toe[key]['clearance'] if k==10 and f==foot]
                    if values:
                        assert len(values)==1
                        signal.update(clearance=values[0])
                    signal.update(foot=foot)
                signals.append(signal)
    assert not details and len(signals)==100
    group=[r for r in signals if r['top']]
    return dict(n=len(signals), first_tenth=len(group), by_body=Counter(r['body'] for r in group),
                by_foot=Counter(r['first'] for r in group), loaded_up=sum(r['loaded_up'] for r in group),
                tenth_support_before_hit=sum(r.get('after_ms',-1)>0 for r in group),
                no_tenth_support=sum(not r['final'] for r in group),
                after_ms=stats([r['after_ms'] for r in group if r['final']]),
                from_edge_mm=stats([r['from_edge_mm'] for r in group]),
                contact_height_minus_top_mm=stats([r['height_mm'] for r in group]),
                normal_z=stats([r['normal_z'] for r in group]),
                clearance_mm=stats([r['clearance'] for r in group if 'clearance' in r]),
                tenth_foot=Counter(r.get('foot','none') for r in group),
                safe_clearance_mm={k:stats([r['clearance'] for r in signals if r['safe'] and
                                            r['first']==k and 'clearance' in r]) for k in ['L','R']})


if __name__=='__main__':
    print(json.dumps(analyze(Path(sys.argv[1])),indent=2,allow_nan=False))
