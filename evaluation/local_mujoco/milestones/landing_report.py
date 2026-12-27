"""Summarize fixed landing decisions separately from any longer diagnostic replays."""
import hashlib
import json
from pathlib import Path
import sys

from extended_walk import select, verify
from verify_ticks import require


def read(p):
    return json.loads(p.read_bytes())


def summarize(root):
    g = read(root/'support_geometry.json')['episodes']
    v = read(root/'vertical_faces.json')['episodes']
    details = [json.loads(line) for line in (root/'details.jsonl').read_text().splitlines()]
    require(len(details)==200 and set(g)==set(v)=={r['id'] for r in details if r['safe']},
            'safe episode identities')
    result = {'model':root.name, 'fixed':{}, 'diagnostic':{}}
    for side in ('UP','DOWN'):
        ids = [r['id'] for r in details if r['safe'] and r['di']==side]
        geometry = {k for k in ids if g[k]['geometry'] and g[k]['landing'] and not g[k]['contact']}
        faces = {k for k in ids if v[k]['ok']}
        result['fixed'][side] = dict(safe=len(ids), geometry=len(geometry), vertical=len(faces),
            both=len(faces & geometry), geometry_only=len(geometry-faces), vertical_only=len(faces-geometry))
    for label, option, prefix, distance in [('vertical',False,'',1.10), ('geometry',True,'geo_',1.25)]:
        queue = select(root, option)
        summary = dict(requested_distance=distance, replayed=len(queue))
        if queue:
            path = Path('extra')/(prefix+root.name+'.tar')
            verify(root, path, option)
            data = read(path.with_suffix('.json'))
            require(set(data['episodes'])==set(queue), 'identity after extension')
            summary.update(data['aggregate'])
            summary['archive_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            delta = [v['after']-v['before'] for v in data['episodes'].values()]
            progress = [r['geometry']['distance'] for r in data['episodes'].values()
                        if r['geometry']['distance'] is not None]
            summary['additional_ticks'] = [min(delta),max(delta)]
            if progress:
                summary['measured_range_m'] = [min(progress),max(progress)]
        result['diagnostic'][label] = summary
    path=Path('extra')/('confirmed_'+root.name+'.tar')
    if path.is_file():
        verify(root,path,confirmed=True)
        extra=read(path.with_suffix('.json'))
        results=extra['aggregate']
        for side in ('UP','DOWN'):
            rows=[r for r in extra['episodes'].values() if r['direction']==side]
            require(len(rows)==results[side]['replayed']==result['fixed'][side]['geometry'],
                    'original confirmed set')
            valid=[r['geometry'] for r in rows if r['safe'] and r['geometry']['geometry']
                   and r['geometry']['landing'] and not r['geometry']['contact']]
            results[side].update(min_advance_m=min((r['distance'] for r in valid),default=None),
                                 min_up=min((r['minimum_up'] for r in valid),default=None))
        with path.open('rb') as f:
            digest=hashlib.sha256()
            for chunk in iter(lambda: f.read(2**20),b''):
                digest.update(chunk)
            receipt=digest.hexdigest()
        result['extended_successes']=dict(requested_distance=1.25,sha256=receipt,results=results)
    return result


if __name__ == '__main__':
    d, out = map(Path, sys.argv[1:])
    result = summarize(d)
    out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(result['fixed'])
