"""Paired offline fit to the remaining staircase task reward. Never modifies a checkpoint."""
from pathlib import Path
import numpy as np
import torch
import json
import sys
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
cache=Path('critic')
train=np.concatenate([a[a[:,793]<=80] for a in (np.load(cache/f'{u}.npy',allow_pickle=False) for u in (750,800,850,900))])
alltest=np.load(cache/'950.npy',allow_pickle=False)
test=alltest[alltest[:,793]>80]
assert set(train[:,793]).isdisjoint(set(test[:,793]))
state=torch.load('boundary/gpu1_u750/after1/update-000750.pt',map_location='cpu',weights_only=True)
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

def train_fit(progress,seed):
    inputs=x.clone();query=a.clone()
    if not progress:
        inputs[:,-4:]=0.;query[:,-4:]=0.
    net=model()
    # Separate optimizer for this diagnostic objective. Existing Adam files stay immutable.
    optimizer=torch.optim.Adam(net.parameters(),lr=1e-4)
    generator=torch.Generator().manual_seed(seed)
    for epoch in range(8):
        for idx in torch.randperm(len(y),generator=generator).split(512):
            pred=net(inputs[idx]).squeeze(1)
            error=torch.mean((pred-y[idx])**2)
            optimizer.zero_grad(set_to_none=True)
            error.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            optimizer.step()
    with torch.no_grad():
        errors=(net(query).flatten()-b).numpy()
    return scores(errors),errors
runs=[]
for seed in (123,456,789):
    baseline,e0=train_fit(False,seed)
    extended,e1=train_fit(True,seed)
    by=[]
    for ident in np.unique(test[:,793]):
        for up in (0,1):
            m=(test[:,793]==ident)&(test[:,794]==up)
            by.append(float(np.mean(e1[m]**2)-np.mean(e0[m]**2)))
    runs.append(dict(seed=seed,baseline=baseline,progress=extended,improved_starts=sum(k<0 for k in by),starts=len(by)))
    print(seed,'n',len(train),len(test),'rmse',[(k,round(baseline[k]['rmse'],4),round(extended[k]['rmse'],4)) for k in baseline],runs[-1]['improved_starts'],flush=True)
(cache/'results.json').write_text(json.dumps(dict(sources=[750,800,850,900],evaluation=950,first_80_train=True,
                  train_rows=len(train),test_rows=len(test),identity_error=parity,runs=runs),indent=2,allow_nan=False))
