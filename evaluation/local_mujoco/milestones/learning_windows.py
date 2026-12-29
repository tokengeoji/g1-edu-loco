"""Fixed-design comparisons and historical return proxies, computed from sealed learner logs."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean
import sys

from physx.adapt_report import name
from verify_ticks import require


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def panel_checks(replay):
    hashes = {}
    starts = {}
    for n in (0, 6350, 6400, 6450, 6500):
        d = Path('pilots')/name(n)
        for file in ('source/matrix_50.json','source/eng5_scene.py','source/eng5_depth_hz_runner.py',
                     'source/eng5_judge.py','source/residual.py','after1/hardware.json',
                     'action_bounds.json','feedback.onnx','params/env.yaml','source/raw_eval.py'):
            p = d/file if file.startswith(('source/','after1/')) else d/d.name/file
            key = 'original_B0_runner' if not n and file=='source/raw_eval.py' else file
            h = digest(p)
            require(h==hashes.setdefault(key,h), file)
        rows = list(map(json.loads,(d/'trials.jsonl').read_text().splitlines()))
        require(len(rows)==200 and len({r['id'] for r in rows})==200, 'panel rows')
        for di in ('UP','DOWN'):
            group = {v['index']:v for v in rows if v['di']==di}
            require(set(group)==set(range(1,101)), 'coverage')
            for i,v in group.items():
                initial = (v['seed'],v['dist'],v['initial_y_m'])
                require(initial==starts.setdefault((di,i),initial),'pair')
                require((v['speed'],v['rise'],v['go'],v['n'],v['hz'],v['depth'],v['delay'])==
                        (.50,.18,.29,10,200,50,.02) and 'control_delay_ticks' not in v,'test configuration')
        if n==0:
            replayed = list(map(json.loads, replay.read_text().splitlines()))
            require(len(replayed)==200 and {v['id']:v for v in rows}=={v['id']:v for v in replayed},
                    'B0 replay including NPZ hash')
    return dict(common_starts=len(starts), b0_matched_trials_and_sha256=len(replayed),sha256=hashes)


def window(rows):
    out = dict(start=rows[0]['local_update'],end=rows[-1]['local_update'],
               reward_per_lane_window=fmean(r['reward_per_lane_window'] for r in rows),
               mean_std=fmean(r['mean_action_std'] for r in rows))
    for i,k in enumerate(('up','down')):
        episodes = [e for r in rows for e in r['episode_ends'] if e['lane']%2==i]
        counts = Counter(e['reason'] for e in episodes)
        require(len(episodes)==sum(r['directions'][k]['episodes'] for r in rows), 'denominator')
        require(counts[5]==sum(r['directions'][k]['completions'] for r in rows), 'numerator')
        out[k] = dict(n=len(episodes), complete=counts[5],pct=100*counts[5]/len(episodes),
                      avg_episode_return=fmean(e['reward'] for e in episodes))
    return out


def trend():
    root = Path('physx/roll_f200bb')
    rows, blocks, short = [], [], []
    config = None
    for i in range(1,6501):
        f = root/f'update-{346+i:06d}.json'
        r = json.loads(f.read_bytes())
        if i==1:
            prev = r['original_checkpoint']
            config = {k:r[k] for k in ('courses','source_sha256','feedback_sha256','local_files','material_hash')}
        require(all(r[k]==v for k,v in config.items()), ('environment changed', i))
        require(r['run_id']=='local-f200b' and r['local_update']==i and r['update']==346+i
                and r['previous_checkpoint']==prev and r['transitions']==56*420, 'chain')
        require(abs(sum(r['reward_sums'].values())/56-r['reward_per_lane_window'])<1.e-5,'reward sum')
        require(r['reward_sums']['leg_collision']==-.5*sum(r['leg_collision_events_lr']),'leg events')
        require(all(v['lanes']==28 for v in r['directions'].values()),'lanes')
        prev = r['checkpoint_sha256']
        require(prev==f.with_suffix('.sha256').read_text().split()[0], 'recorded checkpoint')
        rows.append(r)
        if i%50==0:
            short.append(window(rows[-50:]))
        if i%500==0:
            blocks.append(window(rows))
            rows.clear()
    return dict(blocks_500=blocks, blocks_50=short)


if __name__=='__main__':
    print(json.dumps(dict(panels=panel_checks(Path(sys.argv[1])),learner=trend()),indent=2,allow_nan=False))
