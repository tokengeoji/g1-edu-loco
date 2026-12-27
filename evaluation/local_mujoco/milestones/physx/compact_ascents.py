"""Extract just the ascent arrays needed for phase_gap.py after checking the base archive."""
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np


def extract(path, dest):
    rows = {r['id']:r for r in map(json.loads,open(path/'trials.jsonl')) if r['di']=='UP'}
    assert len(rows)==100
    dest.mkdir(parents=True,exist_ok=True)
    with tarfile.open(path/'traces.tar') as source:
        for member in source:
            key = Path(member.name).stem
            if key not in rows:
                continue
            assert member.isfile() and member.name.endswith('.npz')
            episode = rows.pop(key)
            raw = source.extractfile(member).read()
            assert hashlib.sha256(raw).hexdigest()==episode['sha256']
            with np.load(io.BytesIO(raw),allow_pickle=False) as z:
                keep = {k:z[k] for k in ('control','bounds','pose','root')}
                keep.update(q=z['state'][:,:29],velocity=z['state'][:,29:58],sha=episode['sha256'])
                output=dest/('%03d.npz'%episode['index'])
                if output.exists():
                    with np.load(output,allow_pickle=False) as old:
                        assert set(old)==set(keep)
                        for k,v in keep.items():
                            assert old[k].tobytes()==np.asarray(v).tobytes()
                else:
                    np.savez_compressed(output,**keep)
    assert not rows and len(list(dest.glob('*.npz')))==100


if __name__=='__main__':
    for name in sys.argv[1:]:
        assert name=='gpu1_roll_4_0_400' or (name.startswith('gpu1_physxfit_') and name.removeprefix('gpu1_physxfit_').isdecimal())
        extract(Path('pilots')/name, Path('paired/analysis')/name)
