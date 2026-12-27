"""Build restartable Drive uploads. Original archives are never modified."""
import hashlib
import os
import json
from pathlib import Path
import sys
import tarfile


def digest(path):
    with path.open('rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
        return h.hexdigest()


def pack(d, out):
    out.mkdir(exist_ok=True)
    name=d.name
    verify=json.loads((d/'verified.json').read_text())
    if not verify['verified'] or verify['episodes']!=200:
        raise ValueError('verified tick audit required')
    tar=out/(name+'_training.tar')
    with tarfile.open(tar.with_suffix('.tmp'),'w') as f:
        for path in [d/('after'+name[3]), d/name/'export.json', d/name/'meta.json',
                     d/name/'exported', d/name/'params',
                     *(d/x for x in ('trials.jsonl','sim.log','verified.json','training.json',
                                       'summary.json','details.jsonl','torque.log','toe.json','torso.json','checkpoint.json','costs.json','costs.jsonl'))]:
            f.add(path,arcname=str(path.relative_to(d)))
        for key in ('support_geometry.json','last_tread.json','conservative.json','profile.json'):
            if (d/key).exists():
                f.add(d/key,arcname=key)
    tar.with_suffix('.tmp').replace(tar)
    files=[(tar,digest(tar))]
    h=hashlib.sha256()
    with (d/'traces.tar').open('rb') as f:
        for i,chunk in enumerate(iter(lambda:f.read(90*1024**2),b'')):
            p=out/f'{name}_traces.tar.{i:03d}'
            if os.environ.get("G1_METADATA_ONLY")!="1":
                p.write_bytes(chunk)
            h.update(chunk)
            files.append((p,hashlib.sha256(chunk).hexdigest()))
    if digest(d/'traces.tar')!=h.hexdigest():
        raise ValueError('changed archive')
    (out/(name+'_SHA256SUMS')).write_text(''.join(f'{code}  {p.name}\n' for p,code in files)
                                         +f'{h.hexdigest()}  {name}_traces.tar\n')


if __name__=='__main__':
    for arg in sys.argv[1:]:
        pack(Path(arg),Path('upload'))
