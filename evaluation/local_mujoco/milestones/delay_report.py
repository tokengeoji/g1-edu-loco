"""Paired simulation sensitivity to policy command latency, retaining fixed visual latency."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import sys

import numpy as np
from verify_ticks import require
from verify_series import read,sha
from panel import PANEL


def load(d):
    require(read(d/'verified.json')['episodes']==200 and (d/'ready').is_file(),
            'incomplete trace export')
    require(sha(d/'source/matrix_50.json')==PANEL,'panel')
    records={r['id']:r for r in map(json.loads,open(d/'trials.jsonl'))}
    details={r['id']:r for r in map(json.loads,open(d/'details.jsonl'))}
    require(len(records)==len(details)==200 and records.keys()==details.keys(),'counts')
    return {(r['di'],r['index']):(r,details[k]) for k,r in records.items()}


def paired(root):
    jitter=root.with_name(root.name+'_cmdlag')
    for f in ('feedback.onnx','feedback.json','residual.json'):
        require(sha(root/root.name/f)==sha(jitter/jitter.name/f),'policy')
    require(sha(root/'after1/hardware.json')==sha(jitter/'after1/hardware.json'),'hardware')
    ref=(root/'source/raw_eval.py').read_text()
    require('variant="", command_delay=False' in ref and
            (jitter/'source/raw_eval.py').read_text()==ref.replace(
                'variant="", command_delay=False','variant="", command_delay=True'),'delay setting')
    a,b=load(root),load(jitter)
    require(a.keys()==b.keys(),'identical starts')
    hist=Counter()
    sets={}
    fields=['seed','di','index','dist','initial_y_m','speed','rise','go','n','hz','depth','delay','pt','weight_n']
    for key,(r,_) in a.items():
        v=b[key][0]
        require(all(r[f]==v[f] for f in fields) and 'control_delay_ticks' not in r,'unpaired')
        require((v['hz'],v['delay'],v['speed'])==(200,.02,.5),'profile')
        delays=v['control_delay_ticks']
        expected=np.random.default_rng(v['seed']+4309).integers(5,size=(v['steps']+3)//4)
        require(np.array_equal(delays,expected),'delay RNG')
        hist.update(delays)
    for di in ('UP','DOWN'):
        keys=[k for k in a if k[0]==di]
        require(len(keys)==100,'direction')
        before=read(root/'summary.json')[di]
        after=read(jitter/'summary.json')[di]
        gain=loss=0
        failed=[]
        for k in keys:
            x,y=a[k][1],b[k][1]
            loss+=x['safe'] and not y['safe']
            gain+=not x['safe'] and y['safe']
            if y['outcome']=='complete' and not y['safe']:
                failed.append(y)
        sites=defaultdict(Counter)
        for r in failed:
            for name,v in r['contacts'].items():
                sites[name][v['surface']]+=1
        require(before['counts'][2]-loss+gain==after['counts'][2],'effect')
        require(len(failed)==after['counts'][1]-after['counts'][2],'unsafe completions')
        sets[di]=dict(baseline=before,delayed=after,loss=loss,gain=gain,
                     completed_unsafe=len(failed),first_contacts=dict(sites),
                     edu_in_unsafe=Counter(k for r in failed for k in r['axis']['edu']),
                     geometry=read(jitter/'support_geometry.json')['aggregate'][di])
    return dict(graph=sha(root/root.name/'feedback.onnx'),delay_counts=dict(sorted(hist.items())),
                mean_ms=sum(i*5*n for i,n in hist.items())/sum(hist.values()),directions=sets)


def probe(folder):
    settings=read(folder/'params.json')
    records=list(map(json.loads,open(folder/'trials.jsonl')))
    details=list(map(json.loads,open(folder/'details.jsonl')))
    g=read(folder/'support_geometry.json')['episodes']
    n=len(settings['eps'])
    require(len(records)==len(details)==n*len(settings['params'])==read(folder/'verified.json')['episodes'],
            'development size')
    conditions=[]
    for i,params in enumerate(settings['params']):
        result={}
        rows=records[i*n:i*n+n]
        part=details[i*n:i*n+n]
        for ep,r,a in zip(settings['eps'],rows,part):
            require(a['id']==r['id'] and r['id'].startswith(f'u000001p{i:02d}_'),'correction')
            require((r['di'],r['seed'],r['dist'],r['initial_y_m'])==
                    (ep['direction'],ep['seed'],ep['dist_to_first_step_m'],ep['initial_y_m']),'development pair')
            k=(r['steps']+3)//4
            lag=(np.random.default_rng(r['seed']+4309).integers(5,size=k)
                 if params[0]<0 else np.full(k,params[0]))
            require(np.array_equal(lag,r['control_delay_ticks']),'lag')
        for di in ('UP','DOWN'):
            s=[v for v in part if v['di']==di]
            extra=[g[v['id']] for v in s if v['safe']]
            result[di]=dict(n=len(s),normal=sum(v['outcome']=='complete' for v in s),safe=len(extra),
                         confirmed=sum(v['landing'] and v['geometry'] and not v['contact'] for v in extra),
                         first_contact=Counter(k for v in s for k in v['contacts']),
                         limits=Counter(k for v in s for k in v['axis']['edu']))
        conditions.append(dict(params=params,results=result))
    return dict(checkpoint=settings['initial']['training_checkpoint'],cases=conditions)


if __name__=='__main__':
    args=list(map(Path,sys.argv[2:]))
    data={d.name:(probe(d) if d.name.startswith('approach') else paired(d)) for d in args}
    Path(sys.argv[1]).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    for name,g in data.items():
        if name.startswith('approach'):
            for c in g['cases']:
                print(c['params'],[(x['n'],x['normal'],x['safe'],x['confirmed']) for x in c['results'].values()])
        else:
            print(name,round(g['mean_ms'],3),[(x['delayed']['counts'],x['loss'],x['gain']) for x in g['directions'].values()])
