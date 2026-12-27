"""Compare Actor outputs on fixed archived inputs. The shared depth latent remains fixed."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnxruntime as ort


PUBLIC = '81b1af17d36ac1191e2654c35fb902d89c1efd96eea612c0a27d77c1edb5b61a'


def read(p):
    return json.loads(p.read_text())


def sha(b):
    return hashlib.sha256(b).hexdigest()


def models():
    path = Path('physx/lib/stair-model/exported/actor.onnx')
    assert sha(path.read_bytes()) == PUBLIC
    result = [(0, path, PUBLIC)]
    for n in sorted([346] + list(range(50, 1051, 50))):
        name = f'gpu1_u{n}'
        if n == 346:
            d = Path('audit') / name
        else:
            d = next(p / name / name for p in [Path('boundary'), Path('prior/checkpoints')]
                     if (p / name / 'ready').exists())
            assert read(d.parent / 'checkpoint.json')['sha256'] == read(d / 'export.json')['sha256']
        info = read(d / 'export.json')
        h = info['files']['actor.onnx']
        path = d / 'exported/actor.onnx'
        assert info['update'] == n and sha(path.read_bytes()) == h
        result.append((n, path, h))
    return result


def responses(x, path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=['CPUExecutionProvider'])
    name = sess.get_inputs()[0].name
    y = np.empty((len(x), 29), dtype=np.float32)
    for i in range(len(x)):
        y[i] = sess.run(None, {name: x[i:i+1]})[0][0]
    assert np.isfinite(y).all()
    return y


def read_panel(n):
    inputs, old, new, key = [], [], [], []
    p = Path(f'audit/shadow_{n}/observations.tar')
    with tarfile.open(p) as t:
        heads = t.extractfile('observations/hashes.txt').read().decode().splitlines()
        assert len(set(a.split()[0] for a in heads)) == 200
        for entry in sorted(heads):
            tid, digest, count = entry.split()
            assert tid.startswith(f'gpu1_u{n}_')
            content = t.extractfile('observations/' + tid + '.npz').read()
            assert sha(content) == digest
            with np.load(io.BytesIO(content), allow_pickle=False) as z:
                assert z['obs'].shape == (int(count), 896)
                inputs.append(z['obs'])
                old.append(z['reference' if n == 1000 else 'other'])
                new.append(z['reference' if n == 1050 else 'other'])
            di = tid.split('_')[2]
            assert di in ('UP', 'DOWN')
            key.extend([di + '_start'] * 50)
            key.extend([di + '_walk'] * (int(count)-50))
    assert len(key) == read(Path(f'boundary/gpu1_u{n}/verified.json'))['control_ticks']
    return np.vstack(inputs), np.vstack(old), np.vstack(new), np.array(key)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))


def run(n, actor_files):
    x, old, new, key = read_panel(n)
    masks = {k: key == k for k in np.unique(key)}
    masks['all'] = np.ones(len(x), dtype=bool)
    pub = responses(x, actor_files[0][1])
    result = dict(reference=n, archive_sha256=sha(Path(f'audit/shadow_{n}/observations.tar').read_bytes()),
                  decisions={k: int(m.sum()) for k, m in masks.items()}, actor_comparisons=[])
    previous = pub
    # Independent single-sample calls preserve the deployed ONNX reduction order.
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i in range(1, len(actor_files), 3):
            batch = actor_files[i:i+3]
            jobs = [pool.submit(responses, x, path) for _, path, _ in batch]
            for (u, _, ck), job in zip(batch, jobs):
                y = job.result()
                if u in (1000, 1050):
                    assert np.array_equal(y, old if u == 1000 else new), 'archived action replay'
                values = {k: {'public_rmse': rms(y[m] - pub[m]), 'previous_rmse': rms(y[m] - previous[m])}
                          for k, m in masks.items()}
                result['actor_comparisons'].append(dict(update=u, actor_sha256=ck, values=values))
                print(n, u, values['all'], flush=True)
                previous = y
    return result


if __name__ == '__main__':
    actors = models()
    report = {'public_actor_sha256': PUBLIC, 'panels': [run(n, actors) for n in (1000, 1050)]}
    Path(sys.argv[1]).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
