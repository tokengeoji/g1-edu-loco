"""Partition fixed starts by observable first-frame gain. No episode outcome is used as a feature."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

from verify_ticks import require
from verify_series import read, sha
from distance_panels import tally


def summarize(d, path):
    starts=read(d/'source/matrix_50.json')['episodes']
    original={(a['direction'],a['index'],a['seed']):a for a in starts}
    samples={(a['di'],a['index'],a['seed']):a for a in map(json.loads,open(path))}
    require(samples.keys()==original.keys() and len(original)==200,'fixed observations')
    ids={r['id']:r for r in map(json.loads,open(d/'trials.jsonl'))}
    detail={r['id']:r for r in map(json.loads,open(d/'details.jsonl'))}
    top=read(d/'support_geometry.json')['episodes']
    faces=read(d/'vertical_faces.json')['episodes']
    require(ids.keys()==detail.keys() and len(ids)==200,'record counts')
    groups={di:{k:[] for k in ('all','roll_only','large','first')} for di in ('UP','DOWN')}
    max_error=0.
    with tarfile.open(d/'traces.tar','r|*') as tar:
        for m in tar:
            if not m.name.endswith('.npz'):
                continue
            key=Path(m.name).stem
            row=ids.pop(key)
            di=row['di']
            i=(di,row['index'],row['seed'])
            start=samples.pop(i)
            require(row['dist']==start['distance']==original[i]['dist_to_first_step_m'],'start location')
            raw=tar.extractfile(m).read()
            require(hashlib.sha256(raw).hexdigest()==row['sha256'],'trace hash')
            with np.load(io.BytesIO(raw),allow_pickle=False) as z:
                decision=z['control'][0]
                require(decision[0]==decision[1]==0,'command')
                error=np.max(abs(decision[7:]-np.array(start['target']+start['action'])))
                require(error<1.e-6,'first decision replay')
                max_error=max(max_error,float(error))
            depth=start['depth']
            group='first' if depth>.775 else 'large' if depth>.75 else 'roll_only'
            for label in ('all',group):
                groups[di][label].append(detail[key])
    require(not ids and not samples,'coverage')
    totals={di:{k:tally(v,top,faces) for k,v in g.items()} for di,g in groups.items()}
    for di in totals:
        require(totals[di]['all']['n']==100 and
                totals[di]['all']['confirmed']==read(d/'support_geometry.json')['aggregate'][di]['confirmed'],
                'partition')
    return dict(groups=totals,graph=sha(d/d.name/'feedback.onnx'),first_error=max_error,
                onset_sha=sha(path),matrix=sha(d/'source/matrix_50.json'))


if __name__=='__main__':
    print(json.dumps(summarize(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
