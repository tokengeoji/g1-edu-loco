"""Pool episode counts, normalize additive costs by lane-window, retain provenance."""
from collections import Counter
from pathlib import Path
import json
import math
import statistics
import sys


def require(ok, key):
    if not ok:
        raise ValueError(key)


def check(r, gpu):
    hz=(500,200)[gpu]
    require(r['transitions']==288*420, 'transitions')
    require(sum(r['outcomes'].values())==sum(v['episodes'] for v in r['directions'].values()),'denominator')
    require(r['outcomes'].get('complete',0)==sum(v['completions'] for v in r['directions'].values()),'numerator')
    rewards=r['reward_sums']
    components=r['joint_cost_components']
    def match(a,b,key):
        require(math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-6),(key,a,b,r['update']))
    match(sum(rewards.values())/288,r['reward_per_lane_window'],'ledger')
    match(sum(components.values()),rewards['joint_pos_limits'],'joint sum')
    match(-12.5/hz*r['soft_rad_ticks'],components['general'],'soft')
    match(-90/hz*r['knee_rad_ticks'],components['knee_negative'],'negative knees')
    if 'leg_collision' in rewards or r['run_id'].endswith('-leg05'):
        match(-.5*sum(r['leg_collision_events_lr']),rewards['leg_collision'],'leg')
    match(sum(r['safety']['violations'].values()),r['safety']['joint_ticks'],'violations')
    require(0<=r['post_update_exact_kl']<=r['target_kl']+1e-8,'KL bound')


def block(rows, gpu):
    require(len(rows)==50 and all(b['update']==a['update']+1 for a,b in zip(rows,rows[1:])), 'window')
    for r in rows:
        check(r,gpu)
    all_out=Counter()
    for r in rows:
        all_out.update(r['outcomes'])
    totals={di:[sum(r['directions'][di][k] for r in rows) for k in ('episodes','completions')]
            for di in ('up','down')}
    keys=('mean_action_std','entropy','anchor_raw_action_rmse_after','anchor_kl',
          'policy_loss','value_loss','explained_variance','ratio_clip_fraction','approx_kl',
          'post_update_exact_kl','mean_shift_kl','scale_only_kl','learning_rate','critic_lr',
          'accepted_log_std_lr','grad_norm','collection_seconds','ppo_seconds','transitions_per_second',
          'reward_per_lane_window','seconds','optimizer_steps')
    means={k:statistics.fmean(r[k] for r in rows) for k in keys if all(r.get(k)!=None for r in rows)}
    costs={key:{k:sum(r[key].get(k,0.) for r in rows)/50/288 for k in sorted(set().union(*(r[key] for r in rows)))}
           for key in ('reward_sums','joint_cost_components')}
    s=[r['safety'] for r in rows]
    joint={j:[sum(v['violations'][j] for v in s),max(v['peak_excess_rad'][j] for v in s),
              max(v['longest_consecutive'][j] for v in s)] for j in s[0]['violations']}
    require(len(joint)==29,'joints')
    events=[r['leg_collision_events_lr'] for r in rows if 'leg_collision_events_lr' in r]
    return dict(start=rows[0]['update'],end=rows[-1]['update'],runs=Counter(r['run_id'] for r in rows),
        outcomes=all_out,by_direction=totals,completion_pct=100*all_out['complete']/sum(all_out.values()),
        samples_with_leg=len(events),leg_lr=[sum(e[i] for e in events) for i in (0,1)] if events else None,
        joints=joint,violations_per_1000=1000*sum(v['joint_ticks'] for v in s)/sum(v['physics_ticks'] for v in s),
        max_reward_error=max(r['reward_max_error'] for r in rows),means=means,**costs)


def analyze(boundary, history):
    for gpu in [0,1]:
        paths=[history/f'before{gpu}',history/f'after{gpu}']
        folders=sorted(boundary.glob(f'gpu{gpu}_u*'),key=lambda p:int(p.name.split('_u')[1]))
        paths.extend(p/f'after{gpu}' for p in folders)
        data={}
        for path in paths:
            for p in path.glob('update-*.json'):
                r=json.loads(p.read_text())
                u=r['update']
                require(p.name==f'update-{u:06d}.json' and (u not in data or data[u]==r),'overlap')
                data[u]=r
        for d in folders:
            u=int(d.name.split('_u')[1])
            if not (d/'records.ok').is_file():
                continue
            windows=[block([data[k] for k in range(end-49,end+1)],gpu) for end in (u-50,u)]
            print(d.name,[(round(w['completion_pct'],2),round(w['means']['mean_action_std'],5),
                          round(w['violations_per_1000'],3),w['samples_with_leg']) for w in windows])
            (d/'training.json').write_text(json.dumps(windows,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    analyze(*map(Path,sys.argv[1:]))
