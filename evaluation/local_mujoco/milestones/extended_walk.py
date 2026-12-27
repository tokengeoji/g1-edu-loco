"""Cross-check every trial whose exact face support starts later than the regular landing."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import load_check
import strict
import support_geometry
from verify_ticks import check_episode, require

DISTANCE = 1.10


def select(d):
    earlier = json.loads((d/'vertical_faces.json').read_text())['episodes']
    needed = {k for k, v in earlier.items() if v['reason']=='distance'}
    return {r['id']:r for r in map(json.loads,open(d/'trials.jsonl')) if r['id'] in needed}


def verify(d, path):
    queue = select(d)
    results, totals = {}, Counter()
    with tarfile.open(path) as extra, tarfile.open(d/'traces.tar') as orig:
        names = {Path(p.name).stem:p for p in orig if p.name.endswith('.npz')}
        for m in extra:
            if not m.name.endswith('.npz'):
                continue
            key = Path(m.name).stem
            before = queue.pop(key)
            buf = orig.extractfile(names[key]).read()
            require(hashlib.sha256(buf).hexdigest()==before['sha256'],'original digest')
            fresh = extra.extractfile(m).read()
            with np.load(io.BytesIO(fresh),allow_pickle=False) as new, np.load(io.BytesIO(buf),allow_pickle=False) as old:
                r = json.loads(str(new['record']))
                require(set(old.files)==set(new.files),'array names')
                for field in old.files:
                    if field=='record':
                        continue
                    arr = new[field]
                    if field in ('contact_extra','contacts'):
                        arr = arr[arr[:,0]<=before['steps']]
                    elif field in ('pose','control','root','state','preproject'):
                        arr = arr[:len(old[field])]
                    require(np.array_equal(arr,old[field]), 'changed prefix '+field)
                require(all(before[k]==r[k] for k in ('id','di','seed','pt','arrive','seq','passed','speed','hz')),
                        'different episode')
                require(r['steps']>before['steps'], 'missing extension')
                check_episode(dict(new),r,totals,landing_distance=DISTANCE)
                valid = strict.episode(new,r)['safe']
                face = load_check.audit(new)
                geo = support_geometry.validate(new)
                results[key] = dict(direction=r['di'],safe=valid,faces=face,geometry=geo,
                    before=before['steps'],after=r['steps'],sha256=hashlib.sha256(fresh).hexdigest())
    require(not queue,'missing extended trajectory')
    stats = {}
    for di in ('UP','DOWN'):
        group=[v for v in results.values() if v['direction']==di]
        stats[di]=dict(replayed=len(group),safe=sum(v['safe'] for v in group),
                       faces=sum(v['safe'] and v['faces']['ok'] for v in group),
                       geometry=sum(v['safe'] and v['geometry']['geometry'] and v['geometry']['landing']
                                    and not v['geometry']['contact'] for v in group))
    path.with_suffix('.json').write_text(json.dumps(dict(aggregate=stats,verified=totals,episodes=results),allow_nan=False))
    print(d.name,stats,flush=True)


if __name__=='__main__':
    d=Path(sys.argv[1])
    if len(sys.argv)==2:
        print(json.dumps([[r[k] for k in ('model','di','index','speed','rise','go','n','profile')]
                          for r in select(d).values()]))
    else:
        verify(d,Path(sys.argv[2]))
