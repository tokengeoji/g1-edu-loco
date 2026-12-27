"""Independently check PhysX CEM replay, parent links, optimizer and common conditions."""
import json
from pathlib import Path
import sys

import numpy as np

from check_ticks import analyze
from replay import check as replay, digest, load


def score(v):
    time=int(v['ticks'])+1
    if v['first'] is not None:
        time=min(time,v['first'][0])
    for axis in v['axis'].values():
        for _,_,at in axis.values():
            time=min(time,at)
    clean=sum(k<time for k in v['passed'][:v['strict_steps']])
    hits=sum(v['force_contacts'].values())+sum(v['pitch_ticks'])
    points=60*v['safe']+4*clean+v['strict_steps']+5*v['flat']
    cost=min(5.,.12*hits)+2*any(v['pitch_ticks'])+2*any(v['axis'].values())+min(2.,5*abs((v['forward'] or 0)-.5))
    return points+min(2,time/1000)-cost


def check(files,output):
    parent=Path('pilots/gpu1_projected_200/gpu1_projected_200/residual.json')
    center=np.asarray(load(parent)['theta'])
    initial=center.copy()
    base_scale=np.array([.028,.025,.020,.041,.043,.037,.030,.034,.025,.017])
    sigma=base_scale.copy()
    output.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(271227851)
    history=digest(parent)
    h=load(Path('boundary/gpu1_u1000/after1/hardware.json'))
    for i,ck in enumerate(files,1):
        v=load(ck)
        near=i>100
        field=slice(10,20) if near else slice(0,10)
        paired_dir=Path('paired/neutral' if i>150 else 'paired/entry' if near else 'paired')
        if i==101:
            original_sigma=sigma.copy()
            assert history==digest(paired_dir/'source/anchor.json')
            assert history=='d223d2a3fb3b08b707e32c752bb757fa9ca5daea77c7d22357d1de534b216b6a'
            base_scale=np.array([.012,.023,.018,.026,.045,.015,.028,.017,.028,.046])
            sigma=.18*base_scale
        if near:
            assert 'paired' in v and v['short_parent']==digest(paired_dir/'source/anchor.json')
            np.testing.assert_allclose(v['sigma'],original_sigma,atol=1.e-14,rtol=0)
        assert v['init']==digest(parent) and v['parent']==history and v['update']==i
        assert ck.name==f'update-{i:06d}.json'
        history=digest(ck)
        for name,value in v['sources'].items():
            src=Path('physx')/name
            if i==1 and name=='fit.py' and digest(src)!=value:
                src=Path('physx/search/first')/name
            if 'paired' in v and name=='fit.py':
                src=paired_dir/name
            assert value==digest(src),src
        starts=v['starts']
        assert len(starts)==4
        for r,(a,b) in enumerate([(.40,.55),(.40,.55),(.55,.70),(.55,.70)]):
            assert starts[r]['direction']==('UP','DOWN')[r%2]
            assert starts[r]['dist']==float(rng.uniform(a,b))
            assert starts[r]['y']==float(rng.integers(-6553,6554))/65536
        noise=rng.normal(size=(3,10))*sigma
        pop=np.tile(center,(7,1))
        pop[1:4,field]+=noise
        pop[4:,field]-=noise
        pop[:,field]=np.clip(pop[:,field],initial[field]-3.5*base_scale,initial[field]+3.5*base_scale)
        np.testing.assert_allclose(v['pop'],pop,atol=1.e-14,rtol=0)
        order=rng.permutation(7)
        np.testing.assert_array_equal(v['assignment'],np.repeat(order,4))
        assert rng.bit_generator.state==v['rng']
        folder=ck.parent/f'u{i:06d}'
        for name,value in v['verified'].items():
            assert digest(folder/name)==value
        obj=np.asarray(v['objectives'])
        ranked=np.array(v['scores'])
        if 'paired' in v:
            assert i>=51
            path=Path('paired/output')/f'u{i:06d}'
            ev=v['paired']
            cfg=load(path/'request.json')
            values=load(path/'result.json')
            assert all(cfg[k]==v[k] for k in ['update','parent','pop','starts'])
            assert cfg['source']==values['source']==ev['source']
            assert cfg['source']=={p.name:digest(p) for p in (paired_dir/'source').iterdir() if p.is_file()}
            assert ev['request']==values['request']==digest(path/'request.json')
            assert ev['records']==values['records']==digest(path/'rollouts.jsonl')
            assert ev['result']==digest(path/'result.json')
            assert ev['ticks']==values['ticks'] and ev['safe']==values['safe']
            assert values['episodes']==28 and 0<=values['max_error']<1.e-5
            other=np.asarray(values['score'])
            assert other.shape==ranked.shape==(7,4) and np.isfinite(other).all()
            assert ('selection_first_depth' in v)==(i>150)
            if i>150:
                first_image=np.asarray(v['selection_first_depth'])
                assert first_image.shape==(7,4) and np.isfinite(first_image).all()
                for k in range(4):
                    if np.min(first_image[:,k])>=.531:
                        ranked[:,k]=np.sum(ranked[:,k])/7
            ranked=np.where(ranked<=other,ranked,other)
        up=ranked[:,::2]
        np.testing.assert_allclose(obj,up.mean(1)+.22*up.min(1)+.20*ranked[:,1::2].mean(1),atol=1.e-12,rtol=0)
        elite=pop[np.argsort(-obj,kind='stable')[:3],field]
        center[field]=.55*center[field]+.45*np.average(elite,axis=0,weights=[.5,.3,.2])
        sigma=np.maximum(.18*base_scale,.88*sigma+.12*elite.std(0))
        np.testing.assert_allclose(v['center'],center,atol=1.e-14,rtol=0)
        np.testing.assert_allclose(v['short_sigma' if near else 'sigma'],sigma,atol=1.e-14,rtol=0)
        saved=output/ck.name
        if saved.exists():
            assert load(saved)['sha256']==history
            continue
        frames=0
        ticks=0
        max_error=0.
        slots=4 if (folder/'verified.json').exists() else 2
        assert slots==2 or i==1
        scores=np.zeros((7,4))
        flags=np.zeros((7,4),bool)
        groups=[folder] if slots==4 else [folder/'pair0',folder/'pair1']
        for pair,p in enumerate(groups):
            meta=load(p/'meta.json')
            assert meta['training'] and meta['population']==v['pop']
            assert meta['starts']==starts[pair*slots:(pair+1)*slots]
            np.testing.assert_array_equal(meta['assignment'],np.repeat(order,slots))
            assert not load(p/'summary.json')['lag']
            if i>150:
                first=p/min(load(p/'summary.json')['archives'])
                with np.load(first,allow_pickle=False) as z:
                    assert z['ctrl_tick'][0]==0
                    for row,sid in enumerate(meta['assignment']):
                        assert z['ctrl_depth_mean'][0,row]==first_image[sid,pair*2+row%2]
            verdict=analyze(p,h)
            assert json.loads(json.dumps(verdict,allow_nan=False))==load(p/'verified.json')
            assert len(verdict['episodes'])==7*slots
            ticks+=verdict['ticks']
            for row,e in enumerate(verdict['episodes']):
                ind=pair*slots+row%slots
                sid=meta['assignment'][row]
                start=starts[ind]
                x,y=meta['root'][row][:2]
                assert abs(x-1+start['dist'])<1.e-5 and abs(y-meta['lanes'][row]-start['y'])<1.e-5
                assert e['id']==f"{start['direction']}_u{i:06d}p{sid:02d}x{ind}"
                scores[sid,ind]=score(e)
                flags[sid,ind]=e['safe']
            tested=replay(p)
            frames+=tested['frames']
            max_error=max(max_error,tested['action'],tested['actor'],tested['target'])
        assert ticks==v['ticks']
        np.testing.assert_array_equal(v['safe'],flags)
        np.testing.assert_allclose(v['scores'],scores,atol=1.e-12,rtol=0)
        record=dict(update=i,ticks=ticks,frames=frames,episodes=28,max_error=max_error,sha256=history,
                    candidate_counts=flags.sum(0).tolist(),parent_counts=flags[0].astype(int).tolist())
        tmp=saved.with_suffix('.tmp')
        tmp.write_text(json.dumps(record,allow_nan=False)+'\n')
        tmp.rename(saved)
        print(i,ticks,frames,max_error,history[:14],flush=True)


if __name__=='__main__':
    targets=sorted([f for path in sys.argv[2:] for f in Path(path).glob('update-*.json')],key=lambda p:p.name)
    assert targets
    check(targets,Path(sys.argv[1]))
