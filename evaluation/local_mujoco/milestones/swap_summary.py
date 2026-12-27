"""Aggregate output and closed-loop diagnostics in the same physical joint conventions."""
from collections import Counter
import json
from pathlib import Path
import sys

from module_effects import load_panel
from verify_ticks import require


def read(p):
    return json.loads(p.read_text())


def summarize():
    groups = [Path('boundary/gpu1_u1050')] + [Path('pilots/gpu1_swap1050_' + k)
                                                   for k in ('ankle', 'hip', 'knee', 'leg', 'both')]
    groups.append(Path('pilots/gpu1_actor1000_encoder1050'))
    ref = load_panel(groups[0])
    fixed = {}
    old, new = [read(Path(f'boundary/gpu1_u{u}/gpu1_u{u}/export.json')) for u in (1000, 1050)]
    for p in groups:
        item = read(p / 'summary.json')
        geom = read(p / 'support_geometry.json')['aggregate']
        model = read(p / p.name / 'export.json')
        require(model['files']['0-depth_encoder.onnx'] == new['files']['0-depth_encoder.onnx'],
                'depth encoder must remain fixed')
        data = load_panel(p)
        require(data.keys() == ref.keys(), 'wrong initial conditions')
        plan = model.get('plan')
        if plan:
            require(plan['old_actor'] == old['files']['actor.onnx'] and
                    plan['new_actor'] == new['files']['actor.onnx'] and
                    model['source_max_abs_diff'] < 1e-5, 'source networks')
        obj = dict(files=model['files'], plan=plan, parity=model['parity']['end_to_end_max_abs_diff'],
                   source_error=model.get('source_max_abs_diff'))
        for di in ('UP', 'DOWN'):
            k = [key for key in ref if key[0] == di]
            s = item[di]
            n, general, safe = s['counts']
            require(n == len(k) == 100 and general == sum(data[t]['complete'] for t in k) and
                    safe == sum(data[t]['safe'] for t in k), 'counts')
            stage = [sum(data[t][f'tread{i}'] for t in k) for i in range(6, 11)]
            require(stage == s['treads'][5:10], 'stages')
            delta = {metric: dict(lost=sum(ref[t][metric] and not data[t][metric] for t in k),
                                 gained=sum(data[t][metric] and not ref[t][metric] for t in k))
                     for metric in ('complete', 'safe')}
            completed = [v for v in map(json.loads, (p/'details.jsonl').read_text().splitlines())
                         if v['di'] == di and v['outcome'] == 'complete']
            assert len(completed) == general
            completed_failures = dict(nonfoot=sum(bool(v['contacts']) for v in completed),
                edu=dict(Counter(j for v in completed for j in v['axis']['edu'])))
            obj[di] = dict(complete=general, safe=safe, confirmed=geom[di].get('confirmed', 0),
                           among_completions=completed_failures,
                           treads=s['treads'], starts=delta, outcomes=s['outcomes'], contacts=s['contacts'],
                           limits=s['axis'])
        fixed[p.name] = obj
    shadows = [read(Path('audit/shadow_1000/supplement.json')), read(Path('audit/shadow_1050/summary.json'))]
    for i, row in enumerate(shadows):
        require(row['reference'] == 1000 + 50*i and row['alternative'] == 1050 - 50*i, 'row order')
        require(row['episodes'] == 200 and 'root' in row['checked'] and 'contact_extra' in row['checked'],
                'incomplete replay')
    return dict(observation_replays=shadows, fixed=fixed)


if __name__ == '__main__':
    summary = summarize()
    out = Path(sys.argv[1])
    out.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    for name, rec in summary['fixed'].items():
        print(name, [(rec[di]['complete'], rec[di]['safe'], rec[di]['confirmed']) for di in ('UP', 'DOWN')],
              rec['DOWN']['treads'][5:], rec['DOWN']['starts']['complete'])
