"""Summarize verified F200B learner records separately from fixed-policy replay."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

sys.path[:0] = [str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1])]
from cap_report import compare, quality
from refinement_report import evaluation, geometry_counts, read


def name(i):
    return 'gpu1_physxfit_200' if i==0 else f'gpu1_f200b_{i}'


def aggregate(rows):
    start,end = rows[0],rows[-1]
    assert len(rows)==end['local_update']-start['local_update']+1
    assert all(r['transitions']==23520 and r['optimizer_steps']==20 for r in rows)
    assert all(a['checkpoint_sha256']==b['previous_checkpoint'] and a['actor_hash']!=b['actor_hash']
               and a['critic_hash']!=b['critic_hash'] and a['log_std_hash']!=b['log_std_hash']
               and a['courses']==b['courses'] for a,b in zip(rows,rows[1:]))
    keys = ['explained_variance','policy_loss','value_loss','entropy','ratio_clip_fraction',
            'post_update_exact_kl','anchor_kl','mean_action_std','learning_rate','accepted_log_std_lr',
            'critic_lr','anchor_raw_action_rmse_after','mean_shift_kl','seconds','transitions_per_second']
    direction = {}
    for offset,d in enumerate(('up','down')):
        terms = [r['directions'][d] for r in rows]
        episodes,completed,arrived = [sum(t[k] for t in terms) for k in ('episodes','completions','arrivals')]
        assert episodes and all(t['lanes']==28 for t in terms)
        histogram = sum((Counter(t['failures']) for t in terms),Counter())
        assert sum(histogram.values())+completed==episodes
        steps = [[x*t['episodes'] for x in t['pass_rates']] for t in terms]
        assert all(abs(x-round(x))<1.e-4 for row in steps for x in row)
        counts = [round(sum(values)) for values in zip(*steps,strict=True)]
        assert len(counts)==10 and all(a>=b for a,b in zip(counts,counts[1:]))
        outcomes = {}
        for r in rows:
            for ep in r['episode_ends']:
                if ep['lane']%2==offset:
                    outcomes.setdefault(str(ep['reason']),[]).append(ep['reward'])
        assert sum(map(len,outcomes.values()))==episodes
        direction[d] = dict(completed=completed,episodes=episodes,arrived=arrived,rate=completed/episodes,
                            failures=dict(histogram),tread_pass=counts,mean_return={k:mean(t) for k,t in outcomes.items()})
    rewards = {k:sum(r['reward_sums'][k] for r in rows) for k in start['reward_sums']}
    events = [sum(x) for x in zip(*(r['leg_collision_events_lr'] for r in rows),strict=True)]
    assert rewards['leg_collision']==-.5*sum(events)
    return dict(first=start['local_update'],last=end['local_update'],directions=direction,
                transitions=sum(r['transitions'] for r in rows),physics_ticks=sum(r['safety']['physics_ticks'] for r in rows),
                mean={k:mean(r[k] for r in rows) for k in keys},
                seconds=sum(r['seconds'] for r in rows),retries=sum(len(r['rejected_ppo_candidates']) for r in rows),
                max_kl=max(r['post_update_exact_kl'] for r in rows),
                std_before=start['mean_std_before'],std_after=end['mean_std_after'],
                std_increased=sum(r['mean_std_after']>r['mean_std_before'] for r in rows),
                max_likelihood_error=max(r['pre_update_log_prob_max_abs_error'] for r in rows),
                leg_events=events,reward_sums=rewards,
                joint_ticks={k:sum(r['safety']['violations'][k] for r in rows) for k in start['safety']['violations']})


def build(root,n):
    assert n>=50 and n%50==0
    def interval(start,last):
        return [read(root/f'update-{346+i:06}.json') for i in range(start,last+1)]
    here = Path('pilots')/name(n)
    before = Path('pilots')/name(n-50)
    rows = interval(n-49,n)
    end = rows[-1]
    checkpoint = read(here/'checkpoint.json')
    assert checkpoint['base_pt_sha256']==end['checkpoint_sha256']
    assert checkpoint['local_update']==n and checkpoint['restore']['files']==299
    proof = read(here/'on_policy_inputs.json')
    assert proof['episodes']==200 and proof['checkpoint']==end['checkpoint_sha256']
    assert max(proof[k] for k in ('full','mean','feedback'))<1.e-5
    base = Path('pilots')/name(0)
    identity = read(base/base.name/'residual.json')['training_checkpoint']
    fixed = evaluation(name(n),name(n-50),identity)
    assert all(fixed['fixed'][s]['counts'][0]==100 for s in ('UP','DOWN'))
    assert all(hashlib.sha256((d/d.name/'feedback.onnx').read_bytes()).hexdigest()==end['feedback_sha256']
               for d in (base,here,before))
    assert fixed['policy']['base_sha256']==end['checkpoint_sha256']
    history = []
    for i in range(0,n+1,50):
        path = Path('pilots')/name(i)
        f = read(path/'summary.json')
        more = geometry_counts(read(path/'support_geometry.json')['aggregate'],f)
        history.append(dict(B=i,ordinary=[f[s]['counts'][1] for s in ('UP','DOWN')],
                            safe=[f[s]['counts'][2] for s in ('UP','DOWN')],
                            confirmed=[more[s]['confirmed'] for s in ('UP','DOWN')]))
    best = max(history[:-1],key=lambda r:(min(r['confirmed']),sum(r['confirmed'])))
    success_run = 0
    for v in reversed(history[1:]):
        if min(v['confirmed'])<80:
            break
        success_run += 1
    return dict(B=n,checkpoint=checkpoint,actor_inputs=proof,training=aggregate(rows),
                previous_training=aggregate(interval(n-99,n-50)) if n>=100 else None,
                first_ten=aggregate(rows[:10]),last_ten=aggregate(rows[-10:]),
                weights=fixed,paired=compare(before,here),base_paired=compare(base,here),
                quality=quality(here),best_before=best,history=history,qualifying_run=success_run)


if __name__=='__main__':
    result = build(Path(sys.argv[1]),int(sys.argv[2]))
    Path(sys.argv[3]).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['history'][-1],result['qualifying_run'])
