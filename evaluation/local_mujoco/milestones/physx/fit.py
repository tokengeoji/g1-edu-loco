"""Small paired simulation search with frozen ONNX backbone and strict offline adjudication."""
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from check_ticks import analyze
from local_loop import Frozen, simulate


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p,value):
    if p.exists():
        raise FileExistsError(p)
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(value,allow_nan=False,sort_keys=True)+'\n')
    tmp.rename(p)


class Population:
    """One feedback vector per episode. No state is shared across lanes."""
    def __init__(self,path,theta):
        self.weights=np.asarray(theta,dtype=np.float64)
        assert self.weights.ndim==2 and self.weights.shape[1]==42
        self.lane=0
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=opts.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])

    def run(self,names,feed):
        y=self.session.run(names,dict(feed,coefficients=self.weights[self.lane]))
        self.lane=(self.lane+1)%len(self.weights)
        return y


def samples(rng):
    starts=[]
    for low,high in ((.40,.55),(.55,.70)):
        for direction in ('UP','DOWN'):
            starts.append(dict(direction=direction,dist=float(rng.uniform(low,high)),
                               y=float(rng.integers(-6553,6554))/65536))
    return starts


def fitness(ep):
    # Count clean supports only before the first positive non-foot force or limit breach.
    first=[ep['ticks']+1]
    if ep['first'] is not None:
        first.append(ep['first'][0])
    first.extend(a[2] for axis in ep['axis'].values() for a in axis.values())
    clean=sum(t<min(first) for t in ep['passed'][:ep['strict_steps']])
    hits=sum(ep['force_contacts'].values())+sum(ep['pitch_ticks'])
    return (60.*ep['safe']+4.*clean+ep['strict_steps']+5.*ep['flat']
            +min(2.,.001*min(first))-min(5.,.12*hits)
            -2.*bool(ep['pitch_ticks'][0] or ep['pitch_ticks'][1])
            -2.*bool(any(ep['axis'].values()))-min(2.,5*abs((ep['forward'] or 0.)-.5)))


def paired_result(path):
    deadline=time.monotonic()+900
    while not (path/'result.json').exists():
        if (path/'failed').exists() or time.monotonic()>=deadline:
            raise RuntimeError(f'missing paired simulation evidence at {path}')
        time.sleep(3)
    v=json.loads((path/'result.json').read_text())
    assert v['request']==sha(path/'request.json') and v['records']==sha(path/'rollouts.jsonl')
    assert v['episodes']==28 and v['ticks']>0 and 0<=v['max_error']<1.e-5
    scores=np.array(v['score'])
    assert scores.shape==(7,4) and np.isfinite(scores).all()
    return scores,dict(result=sha(path/'result.json'),request=v['request'],records=v['records'],
                       ticks=v['ticks'],safe=v['safe'],source=v['source'])


def train(env,policy,model,out,horizon,meta,hw,first,last,prior):
    """State is persisted after every verified batch before drawing another population."""
    assert first>0 and last>=first and model=='gpu1_projected_200' and horizon==7000
    assert env.count==14 and all(c.kind==('up' if i%2==0 else 'down') for i,c in enumerate(env.courses))
    root=Path('physx')
    paired=os.environ.get('G1_PAIRED')=='1'
    if paired:
        assert first>=51
        paired_source={p.name:sha(p) for p in sorted(Path('paired/source').iterdir()) if p.is_file()}
        assert sha(Path('paired/after1/hardware.json'))==sha(Path('boundary/gpu1_u1000/after1/hardware.json'))
    recipe=Path('pilots')/model/model/'residual.json'
    graph=root/'search/dynamic.onnx'
    identity=json.loads(graph.with_suffix('.json').read_text())
    assert identity['graph']==sha(graph) and identity['recipe']==sha(recipe)
    init=np.array(json.loads(recipe.read_text())['theta'])
    files=['fit.py','trial.py','local_loop.py','check_ticks.py','isaac_stereo.py','search/dynamic.onnx','search/dynamic.json']
    source={p:sha(root/p) for p in files}
    ctrl=Frozen(model,env)
    assert ctrl.hashes['feedback.onnx']==identity['parent'] and not ctrl.has_speed
    ctrl.hashes['dynamic.onnx']=identity['graph']
    rng=np.random.default_rng(271227851)
    scale=np.array([.028,.025,.020,.041,.043,.037,.030,.034,.025,.017])
    short=first>100
    fields=slice(10,20) if short else slice(0,10)
    if short:
        assert paired
        # Preserve the earlier ten gains. Use the scale of the existing lateral search.
        scale=np.array([.012,.023,.018,.026,.045,.015,.028,.017,.028,.046])
        anchor=Path('paired/source/anchor.json')
        assert sha(anchor)=='d223d2a3fb3b08b707e32c752bb757fa9ca5daea77c7d22357d1de534b216b6a'
        frozen=json.loads(anchor.read_text())
    center=init.copy()
    sigma=scale.copy()
    parent=sha(recipe)
    if first>1:
        history=root/prior/f'update-{first-1:06d}.json'
        prev=json.loads(history.read_text())
        if first==151:
            assert short and paired and prev['paired']['source']==paired_source
            assert {k for k in source if source[k]!=prev['sources'][k]}=={'fit.py'}
            assert prev['sources']['fit.py']=='c85b3bb5583b5be97a52b773289f5789e6ae8704c6fafbbca7a515b96b66bb38'
            assert prev['short_parent']==sha(anchor)
        elif first==101:
            assert short and prev==frozen and sha(history)==sha(anchor)
            assert {k for k in source if source[k]!=prev['sources'][k]}=={'fit.py'}
            assert prev['sources']['fit.py']=='7fb2a8b9da417b01038f1029a24315656f85a244ed1168e2cc7e9571f4263d67'
            delta={k for k in paired_source if paired_source[k]!=prev['paired']['source'].get(k)}
            assert delta=={'paired_rollout.py','anchor.json'}
        elif first==2:
            # The first update used a single batch of 28. All later batches use 14 lanes.
            assert sha(history)=='d02f58d920dbbd0fd6919605ae11c74b3341d90a0d3aa0aa23109cbae647580f'
            assert {k for k in source if source[k]!=prev['sources'][k]}=={'fit.py'}
            assert sha(root/'search/first/fit.py')==prev['sources']['fit.py']
        elif paired and first==51:
            assert sha(history)=='f45235f1c35b30b8a2903cba4b3a44422b79e07e3de4c3d628cc3be714353146'
            assert {k for k in source if source[k]!=prev['sources'][k]}=={'fit.py'}
            assert prev['sources']['fit.py']=='1af591f0c63e1168c85adf3e1b1e09d7fb7ae3e9f8f726e654b0ab5b07d9b915'
        else:
            assert prev['sources']==source and paired==('paired' in prev)
            if paired:
                assert prev['paired']['source']==paired_source
        assert prev['update']==first-1 and prev['init']==identity['recipe']
        parent=sha(history)
        rng.bit_generator.state=prev['rng']
        center=np.array(prev['center'])
        if short:
            assert prev['sigma']==frozen['sigma']
            assert prev['center'][:10]==frozen['center'][:10] and prev['center'][20:]==init[20:].tolist()
            sigma=.18*scale if first==101 else np.array(prev['short_sigma'])
        else:
            sigma=np.array(prev['sigma'])
    x0=env.robot.data.default_root_state[:,0].tolist()
    for u in range(first,last+1):
        if shutil.disk_usage(out).free<4_800_000_000:
            raise RuntimeError('low local storage before drawing trial, resume from last durable update')
        clock=time.monotonic()
        folder=out/f'u{u:06d}'
        folder.mkdir()
        starts=samples(rng)
        noise=rng.normal(size=(3,10))*sigma
        pop=np.tile(center,(7,1))
        pop[1:4,fields]+=noise
        pop[4:,fields]-=noise
        pop[:,fields]=np.clip(pop[:,fields],init[fields]-3.5*scale,init[fields]+3.5*scale)
        assert np.array_equal(pop[0],center)
        if short:
            assert (pop[:,:10]==frozen['center'][:10]).all() and (pop[:,20:]==init[20:]).all()
        else:
            assert (pop[:,10:]==init[10:]).all()
        if paired:
            folder_mj=Path('paired/output')/folder.name
            request=dict(update=u,starts=starts,pop=pop.tolist(),parent=parent,source=paired_source)
            request_path=folder_mj/'request.json'
            if request_path.is_file():
                assert json.loads(request_path.read_text())==request
            else:
                save(request_path,request)
        # Shuffle the assignments to avoid a persistent dependence on lane positions.
        order=rng.permutation(len(pop))
        assigned=np.repeat(order,4)
        scores=np.zeros((7,4))
        safe=np.zeros((7,4),dtype=bool)
        initial_depth=np.full((7,4),np.nan)
        ticks=0
        for pair in range(2):
            batch=folder/f'pair{pair}'
            batch.mkdir()
            pick=starts[2*pair:2*pair+2]
            slots=np.repeat(order,2)
            tags=[f"{s['direction']}_u{u:06d}p{p:02d}x{2*pair+i}" for p in order for i,s in enumerate(pick)]
            offsets=[dict(x_m=1.-s['dist']-x,y_m=s['y'],yaw_rad=0.) for s,x in zip(pick*7,x0)]
            env.reset(reset_deltas=offsets)
            policy.reset()
            policy.capture_lanes(env,0)
            assert env.tick==0 and env.domain is None
            root_state=env.state['root'].tolist()
            info=dict(meta,indices=tags,root=root_state,initial_q=env.state['q'].tolist(),
                      training=True,starts=pick,assignment=slots.tolist(),population=pop.tolist())
            save(batch/'meta.json',info)
            for j,s in enumerate(pick*7):
                ex=abs(root_state[j][0]-(1.-s['dist']))
                ey=abs(root_state[j][1]-meta['lanes'][j]-s['y'])
                assert max(ex,ey)<1.e-5,(u,pair,j,ex,ey)
            ctrl.first=None
            ctrl.feedback=Population(graph,pop[slots])
            simulate(env,policy,model,batch,horizon,(),controller=ctrl)
            assert ctrl.feedback.lane==0
            if u>150:
                initial_depth[order,2*pair:2*pair+2]=ctrl.first.reshape(7,2)
            save(batch/'end.json',dict(success=True,horizon=horizon,model=model))
            verified=analyze(batch,hw)
            save(batch/'verified.json',verified)
            ticks+=verified['ticks']
            for i,v in enumerate(verified['episodes']):
                assert v['id']==tags[i]
                scores[slots[i],pair*2+i%2]=fitness(v)
                safe[slots[i],pair*2+i%2]=v['safe']
        ranked=scores
        if paired:
            other,evidence=paired_result(folder_mj)
            assert evidence['source']==paired_source
            assert json.loads(request_path.read_text())==request
            selection=scores.copy()
            if u>150:
                assert short and np.isfinite(initial_depth).all()
                # These trials share the exact same policy, including all active coefficients.
                for k in np.flatnonzero((initial_depth>=.531).all(axis=0)):
                    selection[:,k]=scores[:,k].mean()
            ranked=np.minimum(selection,other)
        up=ranked[:,::2]
        down=ranked[:,1::2]
        obj=up.mean(1)+.22*up.min(1)+.20*down.mean(1)
        best=np.argsort(-obj,kind='stable')[:3]
        elite=pop[best,fields]
        center[fields]=.55*center[fields]+.45*np.average(elite,axis=0,weights=[.5,.3,.2])
        sigma=np.maximum(.18*scale,.88*sigma+.12*elite.std(0))
        files={str(f.relative_to(folder)):sha(f) for f in sorted(folder.glob('pair*/*.json'))}
        state=dict(update=u,init=identity['recipe'],sources=source,parent=parent,center=center.tolist(),sigma=sigma.tolist(),
                   rng=rng.bit_generator.state,assignment=assigned.tolist(),pop=pop.tolist(),starts=starts,
                   safe=safe.tolist(),scores=scores.tolist(),objectives=obj.tolist(),verified=files,
                   ticks=ticks,seconds=time.monotonic()-clock)
        ck=out/f'update-{u:06d}.json'
        if paired:
            state['paired']=evidence
        if u>150:
            state['selection_first_depth']=initial_depth.tolist()
        if short:
            state['short_sigma']=state['sigma']
            state['sigma']=frozen['sigma']
            state['short_parent']=sha(anchor)
        save(ck,state)
        parent=sha(ck)
        print('FIT',u,round(state['seconds'],2),'up',int(safe[:,::2].sum()),'down',int(safe[:,1::2].sum()),
              'parent',int(safe[0,::2].sum()),int(safe[0,1::2].sum()),'best',round(obj.max(),3),parent,flush=True)
