"""Require one fixed policy, matched starting states and independently replayed controls."""
import argparse
from collections import Counter
import json
from pathlib import Path

from aggregate import digest, load, matched, physx_group


def collect(paths, model):
    packet = matched(model, ['official'])
    packet['physx'] = physx_group(paths, model, 100, True)
    signals = []
    rows = []
    for path in paths:
        report = (Path('physx/replay') / (path.name + '.log')).read_text().strip().splitlines()
        assert len(report) == 1
        folder, payload = report[0].split(' ', 1)
        ctl = json.loads(payload)
        assert Path(folder) == path and ctl['model'] == model
        assert ctl['summary'] == digest(path/'summary.json')
        episodes = load(path / 'verified.json')['episodes']
        assert ctl['batches'] == len(episodes)
        assert sum((ep['ticks']+3)//4 for ep in episodes) == ctl['frames']
        signals.append(ctl)
        rows.extend(episodes)
    packet['replay'] = dict(batches=len(signals), episodes=len(rows),
                            decisions=sum(v['frames'] for v in signals),
                            **{k: max(v[k] for v in signals) for k in ('actor', 'action', 'target')})
    assert all(0 <= packet['replay'][k] < 1e-5 for k in ('actor', 'action', 'target'))
    for d in ('UP', 'DOWN'):
        selected = [r for r in rows if r['id'].startswith(d+'_')]
        table = packet['physx'][d]
        assert len(selected) == 100
        limits = {}
        for category in ('edu', 'urdf', 'speed', 'torque'):
            limits[category] = dict(Counter(j for row in selected for j in row['axis'][category]))
        table['episodes_with_excess'] = limits
        table['first_nonfoot_link'] = dict(Counter(str(row['first'][1]) for row in selected if row['first']))
        table['complete_with_contact'] = sum(row['reason']=='complete' and row['contact'] for row in selected)
        table['passing_10_but_incomplete'] = sum(row['strict_steps']==10 and row['reason']!='complete'
                                                for row in selected)
    return packet


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('output', type=Path)
    parser.add_argument('paths', type=Path, nargs='+')
    args = parser.parse_args()
    report = collect(args.paths, args.model)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(args.model, report['replay'], [report['physx'][d]['counts'] for d in ('UP', 'DOWN')])
