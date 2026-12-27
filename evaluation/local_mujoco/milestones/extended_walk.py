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


def select(d, geometry=False, *, confirmed=False):
    if geometry or confirmed:
        require(not (geometry and confirmed), 'two replay modes')
        data = json.loads((d/'support_geometry.json').read_text())['episodes']
        if confirmed:
            needed = {k for k, v in data.items() if v['geometry'] and v['landing']
                      and not v['contact'] and v['distance'] is not None and v['distance'] >= 1.}
        else:
            needed = {k for k, v in data.items() if v['geometry'] and not v['landing']
                      and not v['contact'] and v['distance'] is not None and v['distance'] < 1.}
        rows = {r['id']:r for r in map(json.loads,(d/'trials.jsonl').read_text().splitlines()) if r['id'] in needed}
        require(rows.keys()==needed, 'missing start for landing diagnosis')
        return rows
    earlier = json.loads((d/'vertical_faces.json').read_text())['episodes']
    needed = {k for k, v in earlier.items() if v['reason']=='distance'}
    return {r['id']:r for r in map(json.loads,(d/'trials.jsonl').read_text().splitlines()) if r['id'] in needed}


def verify(d, path, geometry=False, *, confirmed=False):
    queue = select(d, geometry, confirmed=confirmed)
    distance = 1.25 if (geometry or confirmed) else DISTANCE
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
                check_episode(dict(new),r,totals,landing_distance=distance)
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
    geometry = '--geometry' in sys.argv[2:]
    confirmed = '--confirmed' in sys.argv[2:]
    extra = [v for v in sys.argv[2:] if v not in ('--geometry','--confirmed')]
    require(len(extra)<=1, 'usage: extended_walk.py directory [archive] [--geometry|--confirmed]')
    if not extra:
        print(json.dumps([[r[k] for k in ('model','di','index','speed','rise','go','n','profile')]
                          for r in select(d, geometry, confirmed=confirmed).values()]))
    else:
        verify(d,Path(extra[0]), geometry, confirmed=confirmed)
