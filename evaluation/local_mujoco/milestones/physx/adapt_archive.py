"""Verify a local PPO chain, preserving all optimizer slots and five contiguous updates per file."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tarfile
import torch


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def weight_digest(params):
    h = sha256()
    for name,val in sorted(params.items()):
        a = val.detach().cpu().numpy()
        h.update(json.dumps((name,a.dtype.str,a.shape)).encode()+b'\0')
        h.update(a.tobytes())
    return h.hexdigest()


def check_record(meta,index,parent):
    assert meta['local_update']==index and meta['update']==346+index and meta['run_id']=='local-f200b'
    assert meta['previous_checkpoint']==parent and meta['original_checkpoint']==(
        '8cb6d411c41db75a2263ee070162842b734aed4044499f8f46648480d06cbc34')
    assert meta['feedback_sha256']=='0a62c1a38a32abe7eefb167cd937abcc41a1a012cfd8b3e85b826b8872c35241'
    assert meta['source_sha256']=='700bed485146a318664ef1708b0116328f55b554b615e8c47ab913c61d782e60'
    assert meta['seed']==41873 and meta['transitions']==meta['command_checks']==56*420
    assert meta['engine_ticks']==1680 and meta['optimizer_steps']==20
    assert meta['target_kl']==.003 and 0<=meta['post_update_exact_kl']<=meta['target_kl']
    assert meta['pre_update_log_prob_max_abs_error']<=.0003 and meta['reward_sum_abs_error']<.0056
    assert meta['reward_sums']['leg_collision']==-.5*sum(meta['leg_collision_events_lr'])
    reasons = ['open','hardware_limit_exceeded','course_exit','fall','body_collision','complete','deadline']
    rows = meta['episode_ends']
    assert dict(Counter(reasons[r['reason']] for r in rows))==meta['outcomes']
    for k,d in enumerate(('up','down')):
        results = Counter(reasons[r['reason']] for r in rows if r['lane']%2==k)
        table = meta['directions'][d]
        assert sum(results.values())==table['episodes'] and results['complete']==table['completions']
        assert all(results[c]==v for c,v in table['failures'].items())
    return meta['checkpoint_sha256']


def check(root,n,last):
    pt = root/f'update-{346+n:06}.pt'
    record = json.loads(pt.with_suffix('.json').read_text())
    h = check_record(record,n,last)
    assert h==digest(pt)==pt.with_suffix('.sha256').read_text().split()[0]
    saved = torch.load(pt,weights_only=True,map_location='cpu')
    assert saved['metrics']=={k:v for k,v in record.items() if k!='checkpoint_sha256'}
    assert weight_digest(saved['mean_policy'])==record['actor_hash']
    assert weight_digest(saved['critic'])==record['critic_hash']
    assert weight_digest({'log_std':saved['log_std']})==record['log_std_hash']
    state = saved['optimizer']['state']
    assert len(state)==23
    for g,count,base in zip(saved['optimizer']['param_groups'],[16,6,1],[6880,6920,6880],strict=True):
        assert len(g['params'])==count
        for idx in g['params']:
            slot = state[idx]
            assert int(slot['step'])==base+n*20
            assert all(torch.isfinite(slot[x]).all() for x in ('exp_avg','exp_avg_sq'))
    return h,[pt,pt.with_suffix('.json'),pt.with_suffix('.sha256')]


def seal(root,out,last):
    assert last%5==0 and last>=5
    first = last-4
    name = f'gpu1_f200b_b{first:06}_b{last:06}_learner.tar'
    dst = out/name
    src = root/f'update-{346+first-1:06}.json'
    previous = (json.loads(src.read_text())['checkpoint_sha256'] if first>1 else
                json.loads((root/'sample.json').read_text())['checkpoint'])
    files = []
    for i in range(first,last+1):
        previous,items = check(root,i,previous)
        files.extend(items)
    if not dst.exists():
        with tarfile.open(dst.with_suffix('.tmp'),'w') as f:
            for p in files:
                f.add(p,arcname=p.name)
        dst.with_suffix('.tmp').replace(dst)
    with tarfile.open(dst) as f:
        assert f.getnames()==[p.name for p in files]
        for p in files:
            assert digest(p)==sha256(f.extractfile(p.name).read()).hexdigest()
    assert dst.stat().st_size<=90*2**20
    print(name,dst.stat().st_size,digest(dst))


if __name__=='__main__':
    os.umask(0o077)
    torch.set_num_threads(1)
    seal(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
