"""Build two offline counterfactuals from two independently verified G1 exports."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import torch


def norm_change(a, b, stem):
    x = torch.cat([v.double().flatten() for k, v in a.items() if k.startswith(stem)])
    y = torch.cat([b[k].double().flatten() for k in a if k.startswith(stem)])
    return {"parameters": x.numel(), "relative_l2": float((y - x).norm() / x.norm()),
            "largest_absolute_change": float((y - x).abs().max())}


def load(u, ex):
    name = f'gpu1_u{u}'
    p = Path('boundary') / name
    path = p / 'after1' / f'update-{u:06}.pt'
    original = p / name
    meta = json.loads((original / 'export.json').read_text())
    verified = json.loads((p / 'checkpoint.json').read_text())
    assert ex.sha256_file(path) == verified['sha256'] == meta['sha256']
    assert u == verified['update'] == meta['update']
    for f in ('actor.onnx', '0-depth_encoder.onnx'):
        assert ex.sha256_file(original / 'exported' / f) == meta['files'][f]
    data = torch.load(path, map_location='cpu', weights_only=True)
    assert u == data['metrics']['update']
    assert set(k.split('.')[0] for k in data['mean_policy']) == {'encoder', 'actor'}
    state = data['optimizer']['state'][16]
    w = data['critic']['0.weight']
    tail = {}
    for k, v in [('critic', w), ('exp_avg', state['exp_avg']), ('exp_avg_sq', state['exp_avg_sq'])]:
        assert v.shape == (256, 792)
        tail[k] = {'last_four_nonzero': int(torch.count_nonzero(v[:, -4:])),
                   'other_nonzero': int(torch.count_nonzero(v[:, :-4]))}
    return original, meta, data['mean_policy'], tail


def cross(a, e, originals, ex, *, name=None):
    actor, am, ap, _ = originals[a]
    encoder, em, ep, _ = originals[e]
    assert am['opset_version'] == em['opset_version'] and am['ir_version'] == em['ir_version']
    assert (actor / 'params/env.yaml').read_bytes() == (encoder / 'params/env.yaml').read_bytes()
    name = name or f'gpu1_actor{a}_encoder{e}'
    assert name.startswith('gpu1_') and name.replace('_','').isalnum()
    d = Path('pilots') / name / name
    assert not (d.parent / 'traces.tar').exists()
    paths = {'actor.onnx': actor, '0-depth_encoder.onnx': encoder}
    (d / 'exported').mkdir(parents=True, exist_ok=True)
    (d / 'params').mkdir(exist_ok=True)
    shutil.copyfile(actor / 'params/env.yaml', d / 'params/env.yaml')
    for file, parent in paths.items():
        shutil.copyfile(parent / 'exported' / file, d / 'exported' / file)
    net = ex.StairMeanPolicy().eval()
    net.load_state_dict({k: ap[k] if k.startswith('actor.') else ep[k] for k in ap}, strict=True)
    parity = ex._verify_parity(net, d / 'exported/0-depth_encoder.onnx', d / 'exported/actor.onnx')
    files = {f: ex.sha256_file(d / 'exported' / f) for f in paths}
    assert files == {'actor.onnx': am['files']['actor.onnx'],
                     '0-depth_encoder.onnx': em['files']['0-depth_encoder.onnx']}
    parents = {'actor': am['sha256'], 'encoder': em['sha256']}
    fingerprint = hashlib.sha256(json.dumps(parents, sort_keys=True).encode()).hexdigest()
    metadata = dict(model_name=name, category='OFFLINE_MODULE_CROSS', update=None,
                    pt_sha256=None, module_pair_sha256=fingerprint,
                    onnx_parity_e2e_max_abs_diff=parity['end_to_end_max_abs_diff'])
    export = dict(checkpoint=None, update=None, sha256=fingerprint, parents=parents, files=files,
                  ir_version=am['ir_version'], opset_version=am['opset_version'], parity=parity,
                  policy='Offline diagnostic. SHA identifies the ordered pair of source checkpoint digests.')
    for f, obj in [('export.json', export), ('meta.json', metadata)]:
        (d / f).write_text(json.dumps(obj, indent=2) + '\n')
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('old', type=int)
    parser.add_argument('new', type=int)
    parser.add_argument('--exporter-dir', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.exporter_dir.resolve()))
    import export_pt_to_onnx as ex
    torch.set_num_threads(1)
    a, b = args.old, args.new
    assert 0 < a < b
    original = {u: load(u, ex) for u in (a, b)}
    results = {'critic': {u: original[u][-1] for u in (a, b)},
               'deltas': {k: norm_change(original[a][2], original[b][2], k + '.') for k in ('actor', 'encoder')},
               'crosses': [cross(i, j, original, ex) for i, j in [(a, b), (b, a)]]}
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
