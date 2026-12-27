"""Aggregate independent starts and speed sensitivity, checking the exact evaluation graphs."""
import json
from pathlib import Path
import sys
from verify_ticks import require
from verify_series import sha, read
from panel import PANEL


def aggregate(d, base, expected_digest, speed):
    require((d/'ready').is_file() and read(d/'verified.json')['verified'], 'trace verification')
    a,b=d/d.name,base/base.name
    for name in ('residual.json','feedback.onnx','feedback.json'):
        require(sha(a/name)==sha(b/name), 'changed policy')
    meta=read(a/'feedback.json')
    require(meta['feedback_sha256']==sha(a/'feedback.onnx') and
            meta['recipe_sha256']==sha(a/'residual.json'), 'policy digest')
    require(sha(d/'source/matrix_50.json')==expected_digest, 'panel identity')
    matrix=read(d/'source/matrix_50.json')['episodes']
    starts={(r['direction'],r['index']):(r['dist_to_first_step_m'],r['initial_y_m'],r['seed']) for r in matrix}
    raw=list(map(json.loads,open(d/'trials.jsonl')))
    measured={(r['di'],r['index']):(r['dist'],r['initial_y_m'],r['seed']) for r in raw}
    require(starts==measured and len(measured)==len(raw)==200, 'starts')
    require(all(r['speed']==speed and r['pt']==meta['recipe_sha256'] and r['model']==d.name
            and r['feedback_error']<1.e-5 for r in raw), 'trial integrity')
    detail=list(map(json.loads,open(d/'details.jsonl')))
    require(len(detail)==200 and {r['id'] for r in detail}=={r['id'] for r in raw}, 'outcome identity')
    ev=read(d/'summary.json')
    geo=read(d/'support_geometry.json')['aggregate']
    diagnostics={}
    for di in ('UP','DOWN'):
        rows=[r for r in detail if r['di']==di]
        done=[r for r in rows if r['outcome']=='complete']
        safe=[r for r in rows if r['safe']]
        require(len(rows)==100 and [len(rows),len(done),len(safe)]==ev[di]['counts'] and
                len(safe)==geo[di]['tested'], 'counts')
        only_roll=0
        for x in done:
            violations=set().union(*(x['axis'][k] for k in ('urdf','edu','velocity','torque')))
            only_roll+=bool(not x['safe'] and x['level']==10 and x['flat'] and not x['contacts'] and
                            violations=={'right_ankle_roll_joint'})
        diagnostics[di]=dict(completed_only_right_roll=only_roll,
            before_clipping=sum(bool(x['axis']['raw_target']) for x in safe))
        print(d.name,di,ev[di]['counts'],'confirmed',geo[di]['confirmed'],'roll only',only_roll,
              'mean',round(ev[di]['mean_vx'],4),flush=True)
    return dict(panel=expected_digest,command=speed,feedback=meta['feedback_sha256'],
        max_error=max(r['feedback_error'] for r in raw),verified=read(d/'verified.json'),
        evaluation=ev,geometry=geo,last_tread=read(d/'last_tread.json')['aggregate'],
        costs=read(d/'costs.json'),diagnostics=diagnostics)


if __name__=='__main__':
    series,root,output=map(Path,sys.argv[1:4])
    info=read(series)
    require(info['three_boundaries'] and info['fixed'][-1]['feedback']==sha(root/root.name/'feedback.onnx'),
            'series identity')
    panels=info['fresh']['panels']
    data={'series':info,'evaluations':{}}
    for label,digest in panels.items():
        d=root.with_name(root.name+'_'+label)
        data['evaluations'][label]=aggregate(d,root,digest,.50)
    for s in (45,55):
        d=root.with_name(root.name+f'_v_{s}')
        if (d/'ready').is_file():
            data['evaluations'][f'v{s}']=aggregate(d,root,PANEL,s/100)
    data['each_panel_both_at_least_80']=all(data['evaluations'][name]['evaluation'][di]['counts'][2]>=80
                            for di in ('UP','DOWN') for name in panels)
    output.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
