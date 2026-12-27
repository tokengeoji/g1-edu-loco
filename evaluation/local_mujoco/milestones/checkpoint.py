"""Read-only CPU validation of the PyTorch, optimizer and ONNX files."""
from pathlib import Path
import hashlib
import json
import sys
import torch


def state_digest(state):
    h=hashlib.sha256()
    for name,tensor in sorted(state.items()):
        v=tensor.detach().cpu().numpy()
        h.update(json.dumps((name,v.dtype.str,v.shape)).encode()+b'\0')
        h.update(v.tobytes(order='C'))
    return h.hexdigest()


def require(value,field):
    if not value:
        raise ValueError(field)


def check(folder):
    pt,=folder.glob('after*/*.pt')
    model=folder/folder.name
    receipt=json.loads(pt.with_suffix('.json').read_text())
    digest=hashlib.sha256(pt.read_bytes()).hexdigest()
    export=json.loads((model/'export.json').read_text())
    require(digest==receipt.pop('checkpoint_sha256')==export['sha256'],'checkpoint')
    require(receipt['update']==int(folder.name.split('_u')[1])==export['update'],'update')
    require(set(export['files'])=={'actor.onnx','0-depth_encoder.onnx'},'graphs')
    for name,expected in export['files'].items():
        require(hashlib.sha256((model/'exported'/name).read_bytes()).hexdigest()==expected,name)
    for part in ('encoder','actor','end_to_end'):
        require(0<=export['parity'][part+'_max_abs_diff']<1.e-5,'parity')
    if folder.name.startswith('gpu0_'):
        require(receipt.pop('checkpoint_bytes')==pt.stat().st_size,'size')
    ck=torch.load(pt,map_location='cpu',weights_only=True)
    require(ck['metrics']==receipt,'embedded metrics')
    for key,field in [('mean_policy','actor_hash'),('critic','critic_hash'),('log_std','log_std_hash')]:
        state=ck[key] if key!='log_std' else {key:ck[key]}
        require(all(torch.isfinite(t).all() for t in state.values()),key)
        if field in receipt:
            require(state_digest(state)==receipt[field],field)
    opt=ck['optimizer']
    groups=opt['param_groups']
    params=[i for g in groups for i in g['params']]
    require(len(groups)==3 and set(params)==set(opt['state']) and len(params)==len(set(params)),'Adam slots')
    for state in opt['state'].values():
        require(torch.isfinite(state['exp_avg']).all() and torch.isfinite(state['exp_avg_sq']).all()
                and (state['exp_avg_sq']>=0).all() and state['step']>0,'Adam moments')
    sg,=[g for g in groups if g['role']=='log_std']
    s=opt['state'][sg['params'][0]]
    require(s['exp_avg'].shape==(29,), 'noise dimensions')
    std=float(ck['log_std'].exp().mean())
    require(abs(std-receipt['mean_action_std'])<1.e-6,'std')
    result=dict(update=receipt['update'],sha256=digest,adam_slots=len(params),std=std,
                step=int(s['step']),negative_moments=int((s['exp_avg']<0).sum()),
                mean_moment=float(s['exp_avg'].mean()),critic_width=ck['critic']['0.weight'].shape[1],
                parity={k:v for k,v in export['parity'].items() if k.endswith('max_abs_diff')})
    (folder/'checkpoint.json').write_text(json.dumps(result,indent=2)+'\n')
    print(folder.name,result['step'],result['negative_moments'])


if __name__=='__main__':
    for path in sys.argv[1:]:
        check(Path(path))
