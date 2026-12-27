"""Recheck equally sized five-centimetre bands against the preregistered panel hashes."""
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path
import json
import sys

from check_confirmation import verify_panel
from confirmation import aggregate
from confirmation_stats import wilson
from verify_series import read, sha
from verify_ticks import require


def tally(rows, top, faces):
    safe=[row for row in rows if row['safe']]
    ids={row['id'] for row in safe}
    valid={i for i in ids if top[i]['geometry'] and top[i]['landing'] and not top[i]['contact']}
    face={i for i in ids if faces[i]['ok']}
    return dict(n=len(rows),complete=sum(row['outcome']=='complete' for row in rows),
                safe=len(ids),confirmed=len(valid),horizontal=len(face),both=len(valid&face))


def split(rows, top, faces):
    result={}
    for side in ('UP','DOWN'):
        sample=[r for r in rows if r['di']==side]
        first=defaultdict(list)
        failures=Counter()
        for row in sample:
            first[row['seq'][:1] or 'none'].append(row)
            contact=row['contacts']
            if contact:
                name=min(contact,key=lambda k:contact[k]['first_s'])
                failures[(name+'@'+contact[name]['surface'])]+=1
        result[side]=dict(first={k:tally(g,top,faces) for k,g in sorted(first.items())},
                          first_contact=failures,by_first_cm={})
        for cm in sorted({int(100*r['dist']) for r in sample}):
            group=[r for r in sample if int(100*r['dist'])==cm]
            result[side]['by_first_cm'][cm]=tally(group,top,faces)
    return result

def report(path, output):
    info=read(path/'reserved.json')
    base=Path('pilots')/'gpu1_cap10_550'
    graph=info['fixed'][-1]['feedback']
    require(sha(base/base.name/'feedback.onnx')==graph,'frozen feedback')
    coords=set()
    seeds=set()
    summary={}
    directions=('UP','DOWN')
    for n in range(40,46):
        key=f'confirmation{n}'
        lo=40+5*(n-40)
        folder=base.with_name(base.name+'_'+key)
        matrix=folder/'source/matrix_50.json'
        digest=info['fresh']['panels'][key]
        require(sha(matrix)==digest, 'reserved panel')
        for ep in read(matrix)['episodes']:
            x,y,seed=ep['dist_to_first_step_m'],ep['initial_y_m'],ep['seed']
            require(lo/100<=x<(lo+5)/100 and abs(y)<=.10 and ep['initial_yaw_deg']==0,'band')
            require((x,y) not in coords and seed not in seeds,'overlap')
            coords.add((x,y))
            seeds.add(seed)
        with redirect_stdout(sys.stderr):
            result=aggregate(folder,base,digest,.50)
        counts=verify_panel(folder,graph,base)
        require(dict(meta=counts,metrics=result)==read(path/(key+'_result.json')),'saved panel')
        top=read(folder/'support_geometry.json')['episodes']
        faces=read(folder/'vertical_faces.json')['episodes']
        rows=list(map(json.loads,open(folder/'details.jsonl')))
        strata=split(rows,top,faces)
        angle=read(path/f'axis{n}.json')
        for side in directions:
            require(tally([r for r in rows if r['di']==side],top,faces)==counts[side],'counts')
            for joint,data in result['evaluation'][side]['axis']['edu'].items():
                if 'ankle' in joint:
                    require(angle[side+'_'+joint]['n']==data[0],'ankle checks')
        summary[lo]=dict(counts=counts,metrics=result,subsets=strata,ankle_first=angle)
    require(len(seeds)==len(coords)==1200,'full coverage')
    totals={}
    for side in directions:
        a=[r['counts'][side] for r in summary.values()]
        s={k:sum(r[k] for r in a) for k in a[0]}
        s['wilson95']={k:wilson(s[k],s['n']) for k in ('safe','confirmed','both')}
        totals[side]=s
    totals['ticks']=sum(r['counts']['ticks'] for r in summary.values())
    totals['decisions']=sum(r['counts']['decisions'] for r in summary.values())
    value=dict(policy=graph,bands=summary,totals=totals)
    output.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    print(totals)


if __name__=='__main__':
    report(*map(Path,sys.argv[1:]))
