"""Paired offline fit to the remaining staircase task reward. Never modifies a checkpoint."""
from pathlib import Path
import numpy as np
import torch
import json
import sys
import copy
import hashlib
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
cache=Path('critic')
heading = len(sys.argv)>1 and sys.argv[1]=='--heading'
def features(u):
    data=np.load(cache/f'{u}.npy',allow_pickle=False)
    if heading:
        from heading_probe import critic_heading
        return critic_heading(data)
    return data
train=np.concatenate([a[a[:,793]<=80] for a in (features(u) for u in (750,800,850,900))])
alltest=features(950)
test=alltest[alltest[:,793]>80]
assert set(train[:,793]).isdisjoint(set(test[:,793]))
restore_critic = len(sys.argv)>1
ablation=restore_critic and sys.argv[1] in ('--ablation','--heading')
if restore_critic and (len(sys.argv)!=3 or sys.argv[1] not in ('--restore-critic','--ablation','--heading')):
    raise SystemExit('expected --restore-critic, --ablation, or --heading and UPDATE')
checkpoint = int(sys.argv[2]) if restore_critic else 750
assert checkpoint>=750 and checkpoint%50==0
d=Path('boundary')/f'gpu1_u{checkpoint}'
pt=d/f'after1/update-{checkpoint:06d}.pt'
digest=hashlib.sha256(pt.read_bytes()).hexdigest()
assert json.loads((d/'checkpoint.json').read_text())['sha256']==digest
state=torch.load(pt,map_location='cpu',weights_only=True)
assert state['metrics']['update']==checkpoint
adam=state['optimizer']
group,=[g for g in adam['param_groups'] if g.get('role')=='critic']
slots={k:adam['state'][k] for k in group['params']}
assert len(slots)==len(state['critic'])
for param,slot in zip(state['critic'].values(),slots.values()):
    assert slot['exp_avg'].shape==slot['exp_avg_sq'].shape==param.shape
first=slots[group['params'][0]]
assert all(torch.count_nonzero(first[k][:,-4:])==0 for k in ('exp_avg','exp_avg_sq'))
first_step=int(first['step'])
assert state['critic']['0.weight'][:,-4:].abs().max()==0.
pre=state['critic']
def model():
    v=torch.nn.Sequential(torch.nn.Linear(792,256),torch.nn.ELU(),torch.nn.Linear(256,128),torch.nn.ELU(),torch.nn.Linear(128,1))
    v.load_state_dict(pre)
    return v
def tensor(rows):
    return torch.from_numpy(rows[:,:792].copy()),torch.from_numpy(rows[:,792].copy())
x,y=tensor(train)
a,b=tensor(test)
init=model()
base=a.clone();base[:,-4:]=0.
with torch.no_grad():
    parity=float((init(a)-init(base)).abs().max())
assert parity==0.
def scores(errors):
    out={}
    testloss=errors**2
    for label,mask in [('all',np.ones(len(test),dtype=bool)),('up',test[:,794]==1),('down',test[:,794]==0),('dwell',test[:,789]>0),('landing',test[:,790]>0)]:
        if mask.sum()==0:continue
        out[label]=dict(n=int(mask.sum()),rmse=float(np.sqrt(np.mean(testloss[mask]))),mae=float(abs(errors[mask]).mean()))
    return out

batches=(len(y)+511)//512
def train_fit(columns,seed):
    snapshots={}
    step=0
    inputs=x.clone();query=a.clone()
    assert 0<=columns<=4
    inputs[:,788+columns:]=0.;query[:,788+columns:]=0.
    if heading and columns==4:
        # Existing direction flags select disjoint pairs without changing any layer.
        for arr,rows in ((inputs,train),(query,test)):
            assert np.array_equal(rows[:,769],rows[:,794])
            assert np.array_equal(rows[:,770],1-rows[:,794])
            arr[:,790:792] = arr[:,788:790] * arr[:,770:771]
            arr[:,788:790] *= arr[:,769:770]
    net=model()
    # Isolate each copy, retaining all six Critic slots and group hyperparameters when requested.
    optimizer=torch.optim.Adam(net.parameters(),lr=1e-4)
    if restore_critic:
        optimizer.load_state_dict(copy.deepcopy(dict(param_groups=[group],state=slots)))
        assert optimizer.param_groups[0]['lr']==group['lr']
        for param,slot in zip(net.parameters(),slots.values()):
            assert all(torch.equal(value,optimizer.state[param][k]) for k,value in slot.items())
    generator=torch.Generator().manual_seed(seed)
    for epoch in range(8):
        for idx in torch.randperm(len(y),generator=generator).split(512):
            pred=net(inputs[idx]).squeeze(1)
            error=torch.mean((pred-y[idx])**2)
            optimizer.zero_grad(set_to_none=True)
            error.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            optimizer.step()
            step+=1
            if (ablation and step in (20,batches)) or step==8*batches:
                with torch.no_grad():
                    snapshots[step]=(net(query).flatten()-b).numpy()
    if restore_critic:
        slot=optimizer.state[net[0].weight]
        assert int(slot['step'])==first_step+8*((len(y)+511)//512)
        assert torch.count_nonzero(net[0].weight[:,788+columns:])==0
        assert all(bool(torch.count_nonzero(net[0].weight[:,788+i])) for i in range(columns))
        assert int(first['step'])==first_step
    return snapshots

def paired_starts(e0,e1):
    # Equal weight per held-out start. Time samples within a trial are dependent.
    by=[]
    for ident in np.unique(test[:,793]):
        for up in (0,1):
            m=(test[:,793]==ident)&(test[:,794]==up)
            assert m.any()
            by.append(float(np.mean(e1[m]**2)-np.mean(e0[m]**2)))
    return np.array(by).reshape(-1,2)

runs=[]
for seed in (123,456,789):
    control=train_fit(0,seed)
    if ablation:
        for cols in ((2,4) if heading else (1,2,4)):
            results=train_fit(cols,seed)
            for step,e1 in results.items():
                e0=control[step]
                by=paired_starts(e0,e1)
                entry=dict(seed=seed,columns=cols,step=step)
                for k,j in [('up',1),('down',0)]:
                    m=test[:,794]==j
                    v=by[:,j]
                    entry[k]=dict(n=int(m.sum()),baseline_rmse=float(np.sqrt(np.mean(e0[m]**2))),
                        rmse=float(np.sqrt(np.mean(e1[m]**2))),starts=len(v),improved=int(sum(v<0)),
                        mean_delta_mse=float(v.mean()),median_delta_mse=float(np.median(v)),
                        mean_without_best=float(np.sort(v)[1:].mean()))
                runs.append(entry)
        continue
    e0=control[8*batches]
    e1=train_fit(4,seed)[8*batches]
    baseline,extended=scores(e0),scores(e1)
    by=paired_starts(e0,e1).flatten()
    runs.append(dict(seed=seed,baseline=baseline,progress=extended,improved_starts=int(sum(by<0)),starts=len(by)))
    print(seed,'n',len(train),len(test),'rmse',[(k,round(baseline[k]['rmse'],4),round(extended[k]['rmse'],4)) for k in baseline],runs[-1]['improved_starts'],flush=True)
assert hashlib.sha256(pt.read_bytes()).hexdigest()==digest
meta={} if not restore_critic else dict(critic_update=checkpoint,checkpoint_sha256=digest,
     step_before=first_step,step_after=first_step+8*((len(y)+511)//512),lr=group['lr'],
     slots=len(slots),last_four_moments_zero=True)
output=cache/(f'restored_{checkpoint}.json' if restore_critic else 'results.json')
if ablation:output=cache/f'ablation_{checkpoint}.json'
if heading:
    output=cache/f'heading_{checkpoint}.json'
    meta.update(inputs=['sin_relative_yaw','cos_relative_yaw_minus_one'],origin_s=.20,
                layout={2:'shared',4:'pair for ascent then pair for descent'},
                feature_hashes={u:hashlib.sha256((cache/f'{u}.npy').read_bytes()).hexdigest()
                                for u in (750,800,850,900,950)})
output.write_text(json.dumps(dict(**meta,sources=[750,800,850,900],evaluation=950,first_80_train=True,
                  train_rows=len(train),test_rows=len(test),identity_error=parity,runs=runs),indent=2,allow_nan=False))
