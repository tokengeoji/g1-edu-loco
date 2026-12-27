"""Match every held-weight trial across engines, retaining both support decisions."""
from collections import Counter
from pathlib import Path
import json
import sys

from aggregate import load, physx_group, digest


def table(rows):
    def overlap(field,ref):
        p=[r['physx'][ref] for r in rows]
        m=[r['mujoco'][field] for r in rows]
        return dict(physx=sum(p),mujoco=sum(m),both=sum(a and b for a,b in zip(p,m)),
                    neither=sum(not (a or b) for a,b in zip(p,m)))
    return dict(n=len(rows),complete=overlap('complete','complete'),safe=overlap('safe','safe'),
                confirmed=overlap('confirmed','safe'),
                first_foot=dict(Counter((r['physx']['first'] or '-')+(r['mujoco']['first'] or '-') for r in rows)))


def inspect_boxes(paths):
    lanes=0
    templates=0
    for path in paths:
        meta=load(path/'meta.json')
        # Two saved reference geometries per batch. Validate all lane groups separately.
        assert len(meta['boxes'])==len(meta['terrain'])==2
        assigned=set()
        for k,boxes in enumerate(meta['boxes']):
            surfaces,ids=meta['terrain'][k]
            assert surfaces==['iic_floor']+[g['name'] for g in boxes]
            assert ids and len(set(ids))==len(ids) and not assigned.intersection(ids)
            key=meta['indices'][k]
            assert (key.startswith('UP_'))==(k==0)
            assert all(meta['indices'][i].split('_')[0]==key.split('_')[0] for i in ids)
            assigned.update(ids)
            up=key.startswith('UP_')
            assert up or key.startswith('DOWN_')
            assert len(boxes)==12
            v=[('iic_approach' if up else 'iic_upper_approach',0.,1.,0. if up else 1.8)]
            for i in range(10):
                v.append((f'iic_tread_{i+1}',1.+.29*i,1.+.29*(1+i),.18*(i+1 if up else 9-i)))
            v.append(('iic_landing',3.9,6.4,1.8 if up else 0.))
            for g,(name,lo,hi,h) in zip(boxes,v):
                x,y,z=g['pos']
                a,b,c=g['size']
                assert g['name']==name and min(g['size'])>0 and abs(y)<1.e-8
                assert max(abs(x-a-lo),abs(x+a-hi),abs(b-.65),abs(z+c-h))<1.e-7
            templates+=1
        assert assigned==set(range(len(meta['indices'])))
        lanes+=len(assigned)
    assert lanes==200
    return dict(matched_lanes=lanes,saved_geometries=templates,approach=1.,rise=.18,run=.29,width=1.3,steps=10,landing=2.5)


def check(tag,model):
    paths=sorted(Path('physx').glob(tag+'[0-9]*'))
    fixed=Path('pilots')/model
    source=Path('source/matrix_50.json')
    assert digest(source)==digest(fixed/'source/matrix_50.json')
    assert load(fixed/'verified.json')['verified'] and (fixed/'ready').exists()
    px=physx_group(paths,model,100,False)
    runs={r['id']:r for d in paths for r in load(d/'verified.json')['episodes']}
    normal={f"{r['di']}_{r['index']:03d}":r for r in map(json.loads,(fixed/'details.jsonl').read_text().splitlines())}
    geometry=load(fixed/'support_geometry.json')
    coordinate={v['episode_id']:v for v in load(source)['episodes']}
    assert len(runs)==200 and runs.keys()==normal.keys()==coordinate.keys()
    info={}
    for name,r in normal.items():
        c=coordinate[name]
        assert (r['dist'],r['y'])==(c['dist_to_first_step_m'],c['initial_y_m'])
        p=runs[name]
        g=geometry['episodes'].get(r['id'])
        assert (g is not None)==r['safe']
        strict=bool(g and g['geometry'] and g['landing'] and not g['contact'])
        info[name]=dict(di=c['direction'],dist=r['dist'],physx=dict(complete=p['reason']=='complete',
                        safe=p['safe'],first=p['seq'][:1]),mujoco=dict(complete=r['outcome']=='complete',
                        safe=r['safe'],confirmed=strict,first=r['seq'][:1]))
    out=dict(model=model,course=inspect_boxes(paths),panel=digest(source),policy=digest(fixed/model/'feedback.onnx'))
    for di in ['UP','DOWN']:
        rows=[v for v in info.values() if v['di']==di]
        stats=table(rows)
        assert stats['n']==100
        assert stats['safe']['physx']==px[di]['counts'][-1]
        assert stats['confirmed']['mujoco']==geometry['aggregate'][di].get('confirmed',0)
        stats['distance_cm']={str(i):table([r for r in rows if i/100<=r['dist']<(i+5)/100 or i==65 and r['dist']==.7])
                              for i in range(40,70,5)}
        assert sum(z['n'] for z in stats['distance_cm'].values())==100
        out[di]=stats
    return out


if __name__=='__main__':
    print(json.dumps(check(sys.argv[1],sys.argv[2]),indent=2,allow_nan=False))
