# Author: Codex
"""Cross-check the stopped runs against container hashes and Drive transfer receipts."""
from collections import Counter
from pathlib import Path
from statistics import mean
import hashlib
import json
import sys
import tarfile


def require(ok, name):
    if not ok:
        raise ValueError(name)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def summarize(rows):
    outcomes = sum((Counter(r['outcomes']) for r in rows), Counter())
    metrics = ['post_update_exact_kl', 'anchor_kl', 'mean_action_std', 'entropy',
               'explained_variance', 'policy_loss', 'value_loss', 'seconds']
    return dict(first=rows[0]['update'], last=rows[-1]['update'], outcomes=dict(outcomes),
                complete_pct=100 * outcomes['complete'] / sum(outcomes.values()),
                averages={k: mean(r[k] for r in rows) for k in metrics})


def audit(gpu, root, uploaded, complete=True):
    name = f'gpu{gpu}_stop29'
    g = root / f'g{gpu}'
    hashes = {}
    for line in (g / 'remote.tsv').read_text().splitlines():
        key, digest, n, receipt = line.split()
        require(key not in hashes, key)
        hashes[key] = [digest, int(n), receipt]
    restored = json.loads((g / 'restore.json').read_text())
    last = restored['update']
    with tarfile.open(uploaded / (name + '-history.tgz')) as f:
        parent = json.load(f.extractfile('./parent.json'))
        start = parent['update'] + 1
        require(set(hashes) == {f'update-{u:06d}' for u in range(start, last+1)}, 'gap')
        require(f.getmember('./STOP').size == 0, 'operator marker')
        require(b'stop marker' in f.extractfile('./monitor.log').read(), 'monitor')
        rows = []
        for key, (digest, size, receipt) in sorted(hashes.items()):
            b = f.extractfile('./' + key + '.json').read()
            r = json.loads(b)
            require(sha(b) == receipt and r['checkpoint_sha256'] == digest and
                    r['source_sha256'] == restored['source'] and r['update'] == int(key[7:]), key)
            rows.append(r)
    with tarfile.open(uploaded / (name + '-core.tar')) as f:
        def checkpoint(index):
            item, = [p for p in f if p.name.endswith(f'/update-{index:06d}.pt')]
            return sha(f.extractfile(item).read())
        require(checkpoint(last) == restored['checkpoint'] == rows[-1]['checkpoint_sha256'], 'final')
        require(checkpoint(start-1) == parent['checkpoint_sha256'], 'parent')
        if gpu == 0:
            require(checkpoint(50) == rows[-1]['init_sha256'], 'anchor')
    drive = {}
    for line in (root.parent / 'drive_sha.tsv').read_text().splitlines():
        key, n, file_id, digest = line.split()
        if key.startswith(name+'-') and key.endswith(('.tgz','.tar')):
            p = uploaded / key
            require(int(n) == p.stat().st_size and digest == sha(p.read_bytes()), key)
            drive[key] = dict(sha=digest, bytes=int(n), id=file_id)
    needed = {'core.tar','source.tgz','history.tgz','assets.tgz' if gpu else 'runtime.tgz'}
    require({name+'-'+k for k in needed} <= drive.keys(), 'missing core')
    seen = set()
    for receipt in sorted(root.glob(name + '_u*.receipt')):
        v = json.loads(receipt.with_suffix('.index').read_text())
        require(v['name'] == receipt.stem+'.tar' and v['name'] not in drive, 'bundle name')
        v['id'] = receipt.read_text().strip()
        require(v['id'] and len(v['sha']) == 64 and v['bytes'] > 0, 'bundle record')
        for key, entry in v['entries'].items():
            require(key not in seen and entry == hashes[key], key)
            seen.add(key)
        drive[v['name']] = v
    if complete:
        require(seen == hashes.keys(), 'missing Drive checkpoint')
    result = dict(gpu=gpu, first=start, last=last, count=len(hashes), archived=len(seen),
                  pt_bytes=sum(x[1] for x in hashes.values()), source=restored['source'],
                  final=restored['checkpoint'], groups=restored['groups'],
                  previous=summarize(rows[-100:-50]), latest=summarize(rows[-50:]),
                  last_update=summarize(rows[-1:]))
    return result, drive


if __name__ == '__main__':
    root, uploaded = map(Path, sys.argv[1:3])
    for gpu in (0, 1):
        result, private = audit(gpu, root, uploaded, complete='--partial' not in sys.argv[3:])
        print(json.dumps(result, allow_nan=False))
        if '--partial' not in sys.argv[3:]:
            (root / f'g{gpu}' / 'archives.json').write_text(
                json.dumps(private, sort_keys=True, indent=2)+'\n')
