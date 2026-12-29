"""Three stored snapshots. Run CPU-only from the local evaluation milestone folder.

audit/three29/{gpu0_u946,gpu1_u1547}/afterN contains each closed 100-update
window, hardware, parent, and final checkpoint. restore.json files come from
restore_probe.py. All episode-level files stay in the private evaluation store.
"""
from collections import Counter
from statistics import fmean
import hashlib
import json
from math import isclose
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from interval_change import pool
from restore_probe import source_hash
from training import check
from verify_ticks import require
from physx.adapt_archive import weight_digest
from completion_risk import stats

ROOT = Path('audit/three29')
SOURCE = Path('physx/code')
sys.path.insert(0, str(SOURCE.resolve()))
from simulation.policy.training_prep.stair_network import StairMeanPolicy


def load(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def panel(d, starts):
    def lines(f):
        return list(map(json.loads,(d/f).read_text().splitlines()))
    require(load(d/'verified.json')['verified'], 'verified trials')
    raw = {r['id']:r for r in lines('trials.jsonl')}
    details = lines('details.jsonl')
    require(len(raw)==len(details)==200 and set(raw)=={v['id'] for v in details}, 'pairing')
    summary=load(d/'summary.json')
    geom=d/'support_geometry.json'
    extra=load(geom) if geom.is_file() else None
    result, paired = {}, {}
    for di in ('UP','DOWN'):
        subset=[r for r in details if r['di']==di]
        require({r['index'] for r in subset}==set(range(1,101)),'coverage')
        data=stats(subset)['completions']
        require(summary[di]['counts']==[100,data['n'],data['safe']], 'completed')
        for r in subset:
            v=raw[r['id']]
            key=di,r['index']
            start=v['seed'],v['dist'],v['initial_y_m']
            require(starts.setdefault(key,start)==start, 'input mismatch')
            require((v['n'],v['rise'],v['go'],v['speed'])==(10,.18,.29,.50),'geometry')
            require((v['hz'],v['depth'],v['delay'])==((500,30,0) if d.name[3]=='0' else (200,50,.02)),
                    'clock mismatch')
            require('control_delay_ticks' not in v,'unexpected command lag')
            if extra:
                e=extra['episodes'].get(r['id'])
                require(bool(e)==r['safe'],'additional check')
                paired[key]=(r['outcome'],bool(e and e['geometry'] and not e['contact'] and e['landing']))
        confirmed=sum(x[1] for k,x in paired.items() if k[0]==di) if extra else None
        if extra:
            require(extra['aggregate'][di].get('confirmed',0)==confirmed, 'confirmed')
        s=summary[di]
        completed=[r for r in subset if r['outcome']=='complete']
        same_foot=sum(r['level']==10 and r['flat'] for r in completed)
        def counts(rows):
            return [len(rows),sum(r['outcome']=='complete' for r in rows),
                    sum(paired[di,r['index']][1] for r in rows) if extra else None]
        start_groups={side:counts([r for r in subset if r['seq'][:1]==side]) for side in ('L','R','B','')}
        ranges=[counts([r for r in subset if lo<=r['dist']<hi])
                for lo,hi in ((.4,.5),(.5,.6),(.6,.700001))]
        require(sum(row[0] for row in ranges)==100 and sum(row[0] for row in start_groups.values())==100,
                'start groups')
        result[di]=dict(complete=data,confirmed=confirmed,same_foot_and_landing=same_foot,
                confirmed_first=start_groups,confirmed_distance=ranges,**{k:s.get(k) for k in
                ('treads','outcomes','first','distances','axis','contacts','mean_vx','mean_slip','skip',
                 'edge_fall','max_air_ms','knee_negative','mean_flat_vx','vertical_disagreement','ticks')})
        if (d/'toe.json').is_file():
            result[di]['toe_mm']=load(d/'toe.json')['stats_mm'].get(di)
        if (d/'costs.json').is_file():
            result[di]['cost_per_joint']=load(d/'costs.json')[di]['mean_by_joint']
    return result,paired


def block(rows,g):
    lanes,hz,steps=((288,500,4),(288,200,10),(56,200,10))[g]
    count=lanes*len(rows)
    for r in rows:
        if g!=2:
            check(r,g)
        require(r['transitions']==lanes*420 and r['optimizer_steps']==20,'step counts')
        require(sum(r['safety']['violations'].values())==r['safety']['joint_ticks'],'joint tick counts')
        require(set(r['directions'])=={'up','down'},'directions')
        require(sum(x['episodes'] for x in r['directions'].values())==sum(r['outcomes'].values()),'ends')
        require(sum(x['completions'] for x in r['directions'].values())==r['outcomes'].get('complete',0),'goals')
        require(all(x['lanes']==lanes//2 and x['transitions']==lanes*210 for x in r['directions'].values()),'lanes')
        cost=r['joint_cost_components']
        sums=r['reward_sums']
        fatal=sum(r['outcomes'].get(k,0) for k in ('hardware_limit_exceeded','course_exit','fall','body_collision'))
        for a,b in [(sum(sums.values())/lanes,r['reward_per_lane_window']),
                    (sums['failure'],-10*fatal),
                    (sums['time'],-.004*r['transitions']),
                    (sums['flat_walk'],1.5*r['outcomes'].get('complete',0)),
                    (sum(r['leg_collision_events_lr'])*-.5,sums['leg_collision']),
                    (cost['general'],-12.5*r['soft_rad_ticks']/hz),
                    (cost['knee_negative'],-90*r['knee_rad_ticks']/hz),
                    (sum(cost.values()),sums['joint_pos_limits'])]:
            require(isclose(a,b,abs_tol=1e-6,rel_tol=1e-8),'reward')
        require(0<=r['post_update_exact_kl']<=r['target_kl']+1e-8,'KL')
        require(r['courses']==rows[0]['courses'] and r['source_sha256']==rows[0]['source_sha256'],'change')
    groups={di:pool([r['directions'][di] for r in rows],steps) for di in ('up','down')}
    if g==0:
        groups.update({k:pool([r['by_course'][k] for r in rows],4) for k in rows[0]['by_course']})
    s=[r['safety']for r in rows]
    joints={k:dict(ticks=sum(t['violations'][k] for t in s),peak_rad=max(t['peak_excess_rad'][k] for t in s),
                   streak_ms=max(t['longest_consecutive'][k]for t in s)*1000/hz) for k in s[0]['violations']}
    require(len(joints)==29,'axes')
    mean_keys=('learning_rate','critic_lr','accepted_log_std_lr','mean_action_std','entropy','post_update_exact_kl',
               'ratio_clip_fraction','policy_loss','value_loss','explained_variance','anchor_kl',
               'anchor_raw_action_rmse_after','official_anchor_loss','grad_norm','seconds','collection_seconds',
               'ppo_seconds','transitions_per_second','reward_per_lane_window','approx_kl','target_kl')
    tracking=[x for r in rows for x in r['speed_tracking'].values()]
    idx='local_update' if g==2 else 'update'
    return dict(first=rows[0][idx],last=rows[-1][idx],transitions=420*count,groups=groups,
                means={k:fmean(r[k] for r in rows) for k in mean_keys},
                critic_vs_gae={k:fmean(r['critic_vs_gae'][k] for r in rows) for k in rows[0]['critic_vs_gae']},
                guards={k:sum(r['hardware_terminations'][k] for r in rows) for k in rows[0]['hardware_terminations']},
                legs=[sum(r['leg_collision_events_lr'][j]for r in rows)for j in range(2)],
                reward={k:sum(r['reward_sums'][k]for r in rows)/count for k in rows[0]['reward_sums']},
                joint_cost={k:sum(r['joint_cost_components'][k]for r in rows)/count for k in rows[0]['joint_cost_components']},
                max_ledger_error=max(r['reward_max_error']for r in rows),joints=joints,
                axis_ticks_per_1000=1000*sum(t['joint_ticks'] for t in s)/sum(t['physics_ticks'] for t in s),
                speed={k:sum(t['decisions']*t[k] for t in tracking)/sum(t['decisions']for t in tracking)
                       for k in ('mean_cmd_m_s','mean_vx_m_s','mae_m_s')},
                attempts=Counter(r['ppo_attempts'] for r in rows),max_kl=max(r['post_update_exact_kl'] for r in rows))


def dist(x,y):
    return {prefix:float((a-b).norm()/b.norm()) for prefix in ['actor','encoder']
            for a,b in [tuple(torch.cat([v.double().flatten() for k,v in sorted(m.items())
                                         if k.startswith(prefix+'.')]) for m in (x,y))]}


def state(p):
    return torch.load(p,map_location='cpu',weights_only=True)


def record():
    torch.set_num_threads(1)
    release=StairMeanPolicy(Path('../models/public_stair')).state_dict()
    early=Path('../results/2026-12-26-2248-leg05-u615-u868/before1/update-000346.pt')
    base=state(early)['mean_policy']
    origin=state(ROOT/'transfer50.pt')['mean_policy']
    sources=source_hash(SOURCE)
    out=dict(hardware={},runs={},fixed={},paired={},release=weight_digest(release),
             transfer=weight_digest(origin),u346=weight_digest(base))
    for g,(key,end) in enumerate((('gpu0_u946',946),('gpu1_u1547',1547),('local_b6700',6700))):
        snap=ROOT/key
        path=snap/f'after{g}' if g<2 else Path('physx/roll_f200bb')
        offset=346 if g==2 else 0
        rows=[load(path/f'update-{j+offset:06d}.json') for j in range(end-99,end+1)]
        require([r['update']-offset for r in rows]==list(range(end-99,end+1)), 'windows')
        r=rows[-1]
        p=path/f'update-{end+offset:06d}.pt'
        require(sha(p)==r['checkpoint_sha256'],'checkpoint')
        ck=state(p)
        require(ck['metrics']=={k:v for k,v in r.items() if k not in ('checkpoint_sha256','checkpoint_bytes')},'record')
        if g==0:
            require(p.stat().st_size==r['checkpoint_bytes'] and sha(ROOT/'transfer50.pt')==r['init_sha256'],'bytes and parent')
        if g<2:
            src=Path((snap/'ok').read_text())
            live={k:v for v,k in map(str.split,(snap/'live_files.sha256').read_text().splitlines())}
            require(source_hash(src)==(len(live),r['source_sha256']) and
                    all(sha(src/k)==v for k,v in live.items()),'active sources')
            out['hardware'][key]=load(path/'hardware.json')
            parent=load(path/'parent.json')
        else:
            require(sha(early)==r['original_checkpoint'] and sources[1]==r['source_sha256'],'local')
            require(all(sha(Path('audit/roll_f200bb_src')/k)==h for k,h in r['local_files'].items()),'local code')
            require(all(a['checkpoint_sha256']==b['previous_checkpoint'] for a,b in zip(rows,rows[1:])), 'chain')
            require(sha(Path('pilots/gpu1_f200b_6500/after1/hardware.json'))==
                    sha(ROOT/'gpu1_u1547/after1/hardware.json'),'hardware')
            parent=dict(update=346,sha256=sha(early),feedback_sha256=r['feedback_sha256'])
        require(weight_digest(ck['mean_policy'])==r['actor_hash'],'network')
        require(weight_digest(origin if g==0 else release)==r['anchor_hash'],'anchor')
        if g!=0:
            require(weight_digest(ck['critic'])==r['critic_hash'],'critic')
        restore=load(snap/'restore.json')
        require(restore['checkpoint']==sha(p),'restored')
        weights={name:dict(shape=list(t.shape),sha256=hashlib.sha256(t.numpy().tobytes()).hexdigest(),
                    norm=float(t.double().norm()))for name,t in ck['mean_policy'].items()}
        critic={name:dict(shape=list(t.shape),sha256=hashlib.sha256(t.numpy().tobytes()).hexdigest(),
                    norm=float(t.double().norm()))for name,t in ck['critic'].items()}
        opt=ck['optimizer']
        require(len(opt['state'])==23 and all(torch.isfinite(t).all()
                    for slot in opt['state'].values() for t in slot.values() if torch.is_tensor(t)), 'Adam')
        result=dict(settings=r['courses'],restore=restore,origin=parent,network=r['actor_hash'],
                actor_encoder=weights,critic=critic,anchor=r['anchor_hash'],log_std_sha=r['log_std_hash'],
                last_four_critic_norm=float(ck['critic']['0.weight'][:,-4:].norm()),
                actor_order_std=ck['log_std'].exp().tolist(),
                relative_to_release=dist(ck['mean_policy'],release),relative_to_u346=dist(ck['mean_policy'],base),
                relative_to_transfer50=dist(ck['mean_policy'],origin),before=block(rows[:50],g),current=block(rows[50:],g))
        out['runs'][key]=result
    starts={}
    pairs={}
    for d in [Path('boundary')/k for k in ('gpu0_u937','gpu0_u946','gpu1_u1528','gpu1_u1550')]+[
        Path('pilots')/k for k in ('gpu1_u346','gpu1_physxfit_200','gpu1_f200b_6500','gpu1_f200b_6700',
                                    'gpu1_check_b6500_raw','gpu1_check_b6500_clip','gpu1_check_u1528_f200')]:
        out['fixed'][d.name],pairs[d.name]=panel(d,starts)
    for k,v in [('gpu0_u937','gpu0_u946'),('gpu1_u1528','gpu1_u1550'),
                ('gpu1_f200b_6500','gpu1_f200b_6700'),('gpu1_physxfit_200','gpu1_f200b_6700'),
                ('gpu1_physxfit_200','gpu1_f200b_6500'),('gpu1_u1528','gpu1_f200b_6500'),
                ('gpu1_check_b6500_raw','gpu1_check_b6500_clip'),('gpu1_check_b6500_clip','gpu1_f200b_6500'),
                ('gpu1_check_b6500_raw','gpu1_f200b_6500'),('gpu1_u1528','gpu1_check_u1528_f200')]:
        out['paired'][k+' to '+v]={di:Counter(str(pairs[k][key][1])+' to '+str(pairs[v][key][1])
                                     for key in starts if key[0]==di) for di in ('UP','DOWN')}
    out['f200']=load(Path('pilots/gpu1_f200b_6500/gpu1_f200b_6500/residual.json'))['theta']
    return out


if __name__=='__main__':
    print(json.dumps(record(),allow_nan=False,indent=2))
