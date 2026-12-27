"""Paired, closed-loop module swaps. Never aggregate them as observations of PPO."""
import json
from pathlib import Path
import sys

from verify_ticks import require


def load_panel(d):
    v = json.loads((d / 'verified.json').read_text())
    require(v['verified'] and v['episodes'] == 200, 'tick check')
    trials = [json.loads(t) for t in (d / 'trials.jsonl').read_text().splitlines()]
    details = [json.loads(t) for t in (d / 'details.jsonl').read_text().splitlines()]
    require(len(trials) == len(details) == 200, 'episode count')
    index = {t['id']: t for t in details}
    pairs = {}
    for t in trials:
        item = index[t['id']]
        require(all(t[k] == item[k] for k in ('di', 'index', 'outcome', 'level')), 'episode mismatch')
        key = tuple(t[k] for k in ('di', 'index', 'seed', 'dist', 'initial_y_m', 'speed', 'rise', 'go',
                                    'n', 'hz', 'depth', 'delay', 'profile'))
        require(key not in pairs and key[5:] == (.5, .18, .29, 10, 200, 50, .02, 1), 'conditions')
        pairs[key] = dict(complete=item['outcome'] == 'complete', safe=bool(item['safe']),
                          **{f'tread{i}': item['level'] >= i for i in (6, 7, 8, 9, 10)})
    return pairs


def compare(panels):
    old, enc, actor, new = panels
    require(all(p.keys() == old.keys() for p in panels), 'different episode conditions')
    data = {}
    for di in ('UP', 'DOWN'):
        keys = [k for k in old if k[0] == di]
        require(len(keys) == 100, 'direction count')
        data[di] = {}
        for measure in old[keys[0]]:
            def paired(p, q):
                return {'lost': sum(p[k][measure] and not q[k][measure] for k in keys),
                        'gained': sum(not p[k][measure] and q[k][measure] for k in keys)}
            scores = [sum(p[k][measure] for k in keys) for p in panels]
            a, b, c, d = scores
            data[di][measure] = dict(counts=scores, interaction_pp=d-c-b+a,
                encoder_given_old_actor=paired(old, enc), actor_given_old_encoder=paired(old, actor),
                encoder_given_new_actor=paired(actor, new), actor_given_new_encoder=paired(enc, new),
                both=paired(old, new))
    return data


def evaluate(a, b):
    names = [f'boundary/gpu1_u{a}', f'pilots/gpu1_actor{a}_encoder{b}',
             f'pilots/gpu1_actor{b}_encoder{a}', f'boundary/gpu1_u{b}']
    inputs = [Path(name) for name in names]
    hashes = [json.loads((d / d.name / 'export.json').read_text()) for d in inputs]
    for i, (act, enc) in enumerate([(0, 0), (0, 3), (3, 0), (3, 3)]):
        require(hashes[i]['files'] == {'actor.onnx': hashes[act]['files']['actor.onnx'],
                '0-depth_encoder.onnx': hashes[enc]['files']['0-depth_encoder.onnx']}, 'graph identity')
    return dict(order=[p.name for p in inputs], effects=compare([load_panel(p) for p in inputs]))


if __name__ == '__main__':
    a, b = map(int, sys.argv[1:3])
    study = evaluate(a, b)
    study['weights'] = json.loads(Path(f'audit/cross_{b}.json').read_text())
    study['training'] = json.loads(Path(f'audit/interval_{b}.json').read_text())
    print(json.dumps(study, indent=2, allow_nan=False))
