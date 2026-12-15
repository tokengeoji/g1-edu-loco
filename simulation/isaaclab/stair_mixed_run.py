# Author: Codex (IIC)
"""Fork a stable PPO 50 checkpoint into a monitored, mixed-height stair run."""
import json
import math
import shutil
from pathlib import Path
from statistics import median

from simulation.isaaclab.stair_stable_train import HEIGHTS, KINDS, checkpoint

BASE = 50
COUNTS = {
    2: ((10, 5, 10), (10, 10, 5), (10, 5, 10)),
    3: ((5, 5, 5, 10), (5, 5, 10, 5), (5, 5, 5, 10)),
    4: ((5, 5, 5, 5, 5),) * 3,
}
GRACE_TICKS = {2: 20, 3: 10, 4: 0}
ANCHOR = .005
DECAY = .002


def read(path):
    return json.loads(path.read_text())


def course_params(stage, direction, rep, block):
    """Rotate height assignments by going-balanced blocks, with long up/down flights."""
    counts = COUNTS[stage][KINDS.index(direction)]
    position = (rep + 5 * block) % 25
    height = next(i for i in range(len(counts)) if position < sum(counts[:i + 1]))
    return HEIGHTS[height], (rep + block) % 5, 12 if direction != 'continuous' and (rep + block) % 4 == 0 else 4


def gate(panels, stage, streak):
    scores = {direction: {key: sum(p['by_course'][direction][key] for p in panels) / len(panels)
                          for key in ('first_step_rate', 'fraction_steps', 'safe_rate')} for direction in KINDS}
    low = panels[0]['by_course']
    passes = (all(s['first_step_rate'] >= .8 and s['fraction_steps'] >= .65 and s['safe_rate'] >= .4
                  for s in scores.values()) and
              all(low[d]['first_step_rate'] >= .4 for d in ('up', 'continuous')))
    streak = streak + 1 if passes else 0
    promoted = streak >= 2 and stage < 4
    return dict(means=scores, passes=passes, streak=0 if promoted else streak,
                next_stage=stage + int(promoted), promoted=promoted)


def recent(root, index, length=26):
    return [read(checkpoint(root, n).with_suffix('.json')) for n in range(max(BASE, index-length+1), index+1)]


def anchor_decision(rows):
    # Start a fresh 10-update window at the fork and at each coefficient change.
    rows = [r for r in rows if r['update'] > BASE]
    if not rows:
        return ANCHOR, None, False
    coef = rows[-1]['official_anchor_coef']
    ratios = []
    for r in reversed(rows):
        if r['official_anchor_coef'] != coef:
            break
        ratios.append(r['official_anchor_to_abs_policy_loss'])
    rolling = median(ratios[:10]) if len(ratios) >= 10 else None
    sustained = len(ratios) >= 14 and all(median(ratios[i:i+10]) > .30 for i in range(5))
    return DECAY if sustained else coef, rolling, sustained and coef <= DECAY


def numerical_stop(metrics, history):
    keys = ('value_explained_variance', 'value_loss', 'policy_loss', 'post_update_exact_kl',
            'official_anchor_loss', 'official_anchor_to_abs_policy_loss', 'rollout_return')
    if any(metrics.get(k) is None or not math.isfinite(metrics[k]) for k in keys):
        return 'nonfinite_training_metric'
    ev = metrics['value_explained_variance']
    if ev <= 0:
        return 'explained_variance_nonpositive'
    series = [r['value_explained_variance'] for r in history] + [ev]
    if len(series) >= 13 and max(series[-3:]) < median(series[-13:-3]) - .30:
        return 'explained_variance_drop'
    return None


def stop(root, at, last, reason, **evidence):
    from simulation.isaaclab.stair_train import replace_json
    replace_json(root/'stop.json', dict(at_update=at, last_checkpoint=last, reason=reason, **evidence))


def prepare(root, parent, config, resume):
    from simulation.isaaclab.stair_train import replace_json
    from simulation.isaaclab.stair_verification import file_digest
    parent_manifest = read(parent/'manifest.json')
    parent_fixed = read(parent/'fixed-000050.json')
    parent_hash = file_digest(checkpoint(parent, BASE))
    if (parent_manifest['profile'] != 'stable-step-v1' or parent_manifest['official_files'] != config['official_files']
            or parent_manifest['seed'] != config['seed'] or parent_fixed['checkpoint_sha256'] != parent_hash):
        raise ValueError('Parent PPO 50 checkpoint, official release, seed or fixed panel disagrees')
    config.update(profile='mixed-stable-step-v1', parent_path=str(parent.resolve()), parent_sha256=parent_hash,
                  initial_update=BASE, height_counts={str(k): [list(row) for row in counts] for k, counts in COUNTS.items()},
                  anchor_median_limit=.30, anchor_window=10, consecutive_windows=5, reduced_anchor=DECAY,
                  ev_drop=.30, ev_baseline_window=10, ev_drop_consecutive=3, stagnation_from_update=200)
    path = root/'manifest.json'
    if resume:
        if read(path) != config:
            raise ValueError('Mixed-run manifest differs on resume')
    else:
        replace_json(path, config)
    for name in ('update-000050.pt', 'update-000050.json', 'fixed-000050.json', 'fixed-inputs-000050.npz', 'long-000050.json'):
        dst = root/name
        src = parent/name
        if not dst.exists():
            tmp = root/('.' + name + '.copy')
            shutil.copyfile(src, tmp)
            tmp.replace(dst)
        if file_digest(dst) != file_digest(src):
            raise ValueError(f'Fork source mismatch: {name}')


def run(args, config, launch):
    from simulation.isaaclab.stair_train import replace_json
    from simulation.isaaclab.stair_verification import file_digest
    root = args.output
    prepare(root, args.fork_ppo50, config, args.resume)
    index = int(max(root.glob('update-*.pt')).stem.split('-')[1])
    if index > args.updates:
        raise ValueError('Run already passed the requested update')
    if not checkpoint(root,index).with_suffix('.json').exists():
        import torch
        saved = torch.load(checkpoint(root,index), weights_only=True, map_location='cpu')
        replace_json(checkpoint(root,index).with_suffix('.json'), saved['metrics'])

    def panel(kind, stage, number, height=None):
        prefix = kind if height is None else f'{kind}-h{round(HEIGHTS[height]*1000):03}'
        path = root/f'{prefix}-{number:06}.json'
        if not path.exists():
            launch(kind, stage, number, number, [] if height is None else ['--gate-height', str(height)])
        data = read(path)
        if (data['checkpoint_sha256'] != file_digest(checkpoint(root, number))
                or data['stage'] != stage or data['update'] != number):
            raise ValueError(f'Unmatched evaluation receipt: {path}')
        if height is not None and {r['rise'] for r in data['lanes']} != {HEIGHTS[height]}:
            raise ValueError(f'Promotion panel used the wrong height: {path}')
        return data

    def boundary(number, stage, streak):
        panels = [panel('promotion', stage, number, h) for h in range(stage+1)]
        decision = gate(panels, stage, streak)
        replace_json(root/f'gate-{number:06}.json', dict(update=number, stage=stage, **decision))
        if number % 50 == 0:
            fixed = panel('fixed', stage, number)
            panel('long', stage, number)
            low = [r for r in fixed['lanes'] if r['course']=='up' and r['rise'] in HEIGHTS[:2]]
            assert len(low) == 10
            if number >= 200 and not any(r['reached'] for r in low) and not any(r['safe'] for r in fixed['lanes']):
                stop(root, number, number, 'fixed_panel_stagnation', low_ascent_first_stable=0,
                     low_ascent_trials=len(low), safe_finishes=0, fixed_trials=75)
        return decision['next_stage'], decision['streak']

    stage, streak = 2, 0
    for n in range(BASE+25, index+1, 25):
        stage, streak = boundary(n, stage, streak)
    while not (root/'stop.json').exists() and index < args.updates:
        end = min(args.updates, (index//25 + 1)*25)
        launch('train', stage, index, end, [])
        if (root/'stop.json').exists():
            index = read(root/'stop.json')['last_checkpoint']
            break
        if not checkpoint(root,end).exists():
            raise RuntimeError('Worker exited without a durable update or anomaly receipt')
        index = end
        if index % 25 == 0:
            stage, streak = boundary(index, stage, streak)
    if index != BASE and not (root/f'fixed-{index:06}.json').exists():
        panel('fixed', stage, index)
    if index != BASE and not (root/f'long-{index:06}.json').exists():
        panel('long', stage, index)
    replace_json(root/'result.json', dict(last_update=index, target=args.updates, stage=stage, streak=streak,
                 stop=read(root/'stop.json') if (root/'stop.json').exists() else None))
