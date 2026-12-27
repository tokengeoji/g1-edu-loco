"""Verify a local residual-learning archive with the same tick-level auditor."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile
from verify_ticks import audit,require


def sha(b):
    return hashlib.sha256(b).hexdigest()


def check(root,archive,first,last):
    store=root/'records'
    store.mkdir(exist_ok=True)
    parent=sha((root/'source/initial.json').read_bytes() if first==1 else
               (store/f'update-{first-1:06d}.json').read_bytes())
    identity=json.loads((root/'source/initial.json').read_text())['base']
    source={p.name:sha(p.read_bytes()) for p in (root/'source').glob('*.py')}
    cap='roll_training.py' in source
    if cap:
        for name in ('cap.json','dynamic.json','dynamic.onnx'):
            source[name]=sha((root/'source'/name).read_bytes())
        require(first>=401 and json.loads((root/'source/dynamic.json').read_text())['graph']==source['dynamic.onnx'],
                'roll training graph')
        from verify_roll import verify
        prior=json.loads((store/f'update-{first-1:06d}.json').read_text())
        evidence=[]
    pending=[]
    controls=[]
    for_data=archive.with_suffix('.jsonl')
    with tarfile.open(archive) as f,for_data.open('w') as log:
        for u in range(first,last+1):
            name=f'update-{u:06d}.json'
            content=f.extractfile(name).read()
            ck=json.loads(content)
            require(ck['base']==identity and ck['sources']==source and ck['update']==u,'sources')
            require(ck['parent']==parent,'checkpoint chain')
            parent=sha(content)
            data=f.extractfile(f'u{u:06d}/rollouts.jsonl').read()
            require(ck['rollout_sha256']==sha(data),'rollouts')
            rows=[json.loads(line) for line in data.splitlines()]
            require(len(rows)==len(ck['pop'])*len(ck['starts'])==36,'sample count')
            for k,v in enumerate(rows):
                slot,j=divmod(k,len(ck['starts']))
                ep=ck['starts'][j]
                r=v['record']
                if cap:
                    require(r['training_graph']==source['dynamic.onnx'] and 0<=r['feedback_error']<1.e-5 and
                            0<=r['corrected']<=r['frames'],'roll feedback')
                require(r['pt']==identity and r['id'].startswith(f'u{u:06d}p{slot:02d}_'),'policy')
                require((r['seed'],r['dist'],r['initial_y_m'],r['di'],r['speed'])==
                        (ep['seed'],ep['dist_to_first_step_m'],ep['initial_y_m'],ep['direction'],ep['speed']),'episode')
                require(ck['safe'][slot][j]==v['safe'] and ck['scores'][slot][j]==v['score'],'score')
                # The training wrapper attaches three graph diagnostics after raw_eval saves
                # the NPZ. Verify them above, then compare its entire embedded record separately.
                raw=dict(r)
                if cap:
                    for diagnostic in ('training_graph','feedback_error','corrected'):
                        del raw[diagnostic]
                log.write(json.dumps(raw,allow_nan=False)+'\n')
                if slot==0:
                    controls.append(dict(update=u,di=r['di'],safe=v['safe'],outcome=r['outcome'],
                                         speed=r['speed'],score=v['score']))
            if cap:
                evidence.append(verify(root,f,ck,prior,rows))
                prior=ck
            require(name==f'update-{u:06d}.json','receipt filename')
            pending.append((store/name,content))
    totals=audit(archive,for_data)
    require(totals['episodes']==36*(last-first+1),'archive count')
    for path,data in pending:
        require(not path.exists() or path.read_bytes()==data,'saved receipt conflict')
        if not path.exists():
            path.write_bytes(data)
    if cap:
        totals['roll_training']=evidence
    totals.update(first=first,last=last,checkpoint=parent,center_episodes=controls)
    archive.with_suffix('.verified.json').write_text(json.dumps(totals,allow_nan=False)+'\n')
    print(first,last,totals['episodes'],totals['physics_ticks'],parent,flush=True)


if __name__=='__main__':
    check(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
