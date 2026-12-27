"""Audit rollout equations using local copies of the active container sources."""
from pathlib import Path
import ast,sys,math
import torch
import numpy as np
import json
from collections import Counter
from importlib.util import spec_from_file_location,module_from_spec
torch.set_num_threads(1)
def extract(path,name):
    tree=ast.parse(path.read_text())
    node,=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name]
    namespace={'torch':torch,'np':np}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
    return namespace[name]
sys.path.insert(0,str(Path(__file__).resolve().parent))
from costs import costs
rng=np.random.default_rng(82733)
for g in (0,1):
    source=Path(sys.argv[1])/f'src{g}'/'simulation'
    h=source/'isaaclab'
    gae=extract(source/'policy/training_prep/ppo_rollout.py','stair_gae')
    onset=extract(h/'stair_gpu_judge.py','leg_onset')
    excess=extract(h/'stair_joint_safety.py','cpu_excess')
    shape=(420,288)
    reward,value,nextval=[rng.normal(size=shape) for i in range(3)]
    term=rng.random(shape)<.035
    valid=rng.random(shape)>.014
    valid[-1]=True;term[-1,:144]=True;term[-1,144:]=False
    nextval[term|~valid]=np.nan
    expected=np.zeros(shape)
    for lane in range(shape[1]):
        running=0.
        for t in range(419,-1,-1):
            if not valid[t,lane]:running=0.
            elif term[t,lane]:running=reward[t,lane]-value[t,lane]
            else:running=reward[t,lane]+nextval[t,lane]-value[t,lane]+.95*running
            expected[t,lane]=running
    for dtype in [np.float64,np.float32]:
        args=[torch.from_numpy(x.astype(dtype)) for x in [reward,value,nextval]]+[torch.from_numpy(term),torch.from_numpy(valid)]
        a,b=gae(*args,gamma=1.,gae_lambda=.95)
        delta=max(abs(a.numpy()-expected).max(),abs(b.numpy()-np.where(valid,value+expected,0)).max())
        assert delta<1e-5
        print(g,dtype.__name__,int(valid.sum()),'GAE max',delta)
    hz=[500,200][g]
    for gap in [round(hz*.1)-1,round(hz*.1),round(hz*.1)+1]:
        rearm=round(hz*.1)
        count=torch.full((1,2),rearm,dtype=torch.long)
        active=torch.ones(1,dtype=torch.bool)
        rows=[]
        for t in range(2+gap):
            current=torch.tensor([[t in (0,gap+1),t in (1,2)]])
            rows.append(onset(count,current,active,rearm).tolist()[0])
        assert np.sum(rows,0).tolist()==[1+int(gap>=rearm),1]
    first=Path('boundary')/('gpu0_u650' if not g else 'gpu1_u1000')
    hw=json.loads((first/f'after{g}/hardware.json').read_text())
    names=hw['order_physx'];lo,hi=np.array(hw['position_trip_urdf_bounds_rad']).T
    knees=[names.index(s+'_knee_joint') for s in ('left','right')]
    q=rng.uniform(lo-.2,hi+.2,size=(1000,len(lo)))
    dq=rng.normal(size=q.shape)
    bounds=np.stack([lo,hi,lo,hi,hw['max_speed_rad_s'],hw['max_motor_torque_nm']])
    calc=costs(q,dq,bounds,names,hz,True)
    oracle=np.array(excess(q[:-1],lo,hi,knees)[:3]).sum(1)*np.array([-12.5,-90.,-15.])/hz
    assert np.allclose(calc[:3].sum(1),oracle,atol=1e-11,rtol=0.)
    print(g,'cost oracle',float(abs(calc[:3].sum(1)-oracle).max()),'leg rearm',rearm)
    for ck in sorted(Path('boundary').glob(f'gpu{g}_u*/after{g}/*.pt')):
        states=torch.load(ck,map_location='cpu',weights_only=True)
        weight=states['critic']['0.weight']
        opt=states['optimizer']
        buffers=[buf for buf in opt['state'].values() if buf.get('exp_avg',torch.zeros(0)).shape==weight.shape]
        assert len(buffers)==1
        print(ck.stem,weight.shape[1],*[float(a[:,-4:].abs().max()) for a in [weight,buffers[0]['exp_avg'],buffers[0]['exp_avg_sq']]])
