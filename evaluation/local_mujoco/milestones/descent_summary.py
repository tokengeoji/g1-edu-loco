"""Audit identical starting panels and pooled training outcomes. Run from the milestone directory."""
from collections import Counter
import json
from pathlib import Path

from completion_risk import stats
from interval_change import pool
from course_exit import fixed as classify_exits
from guard_axes import audit
from training import check
from verify_ticks import require


def read(p):
    return json.loads(p.read_bytes())


def training(folder, gpu, end):
    rows = []
    for i in range(end-49, end+1):
        r = read(folder/f'after{gpu}/update-{i:06d}.json')
        require(r['update'] == i, 'training update')
        check(r, gpu)
        require(all(r['directions'][di]['lanes']==144 and r['directions'][di]['transitions']==144*420
                    for di in ('up','down')), 'equal exposure')
        rows.append(r)
    out = {di:pool([r['directions'][di] for r in rows], (4,10)[gpu]) for di in ('up','down')}
    if gpu==0:
        out['19x29-down'] = pool([r['by_course']['19x29-down'] for r in rows], 4)
    return out


def fixed(folder, starts):
    verified = read(folder/'verified.json')
    require(verified['verified'] and verified['episodes']==200, 'verified panel')
    summary = read(folder/'summary.json')
    geom = folder/'support_geometry.json'
    extra = read(geom)['aggregate'] if geom.exists() else None
    raw = list(map(json.loads,(folder/'trials.jsonl').read_text().splitlines()))
    details = list(map(json.loads,(folder/'details.jsonl').read_text().splitlines()))
    by_id = {r['id']:r for r in raw}
    require(len(by_id)==len(raw)==len(details)==len({r['id'] for r in details})==200, 'panel size')
    out = {}
    for di in ('UP','DOWN'):
        part = [d for d in details if d['di']==di]
        require({r['index'] for r in part}==set(range(1,101)), 'starts')
        for d in part:
            r = by_id[d['id']]
            require((r['di'],r['index'],r['outcome'])==(di,d['index'],d['outcome']), 'trial')
            require((r['speed'],r['rise'],r['go'],r['n'])==(.5,.18,.29,10), 'panel geometry')
            key = di,r['index']
            start = r['seed'],r['dist'],r['initial_y_m']
            require(starts.setdefault(key,start)==start, 'different start')
        s = summary[di]
        done = stats(part)['completions']
        require(s['counts']==[100,done['n'],done['safe']], 'outcomes')
        require(s['treads']==[sum(r['level']>=i for r in part) for i in range(1,11)], 'sequential support')
        if extra is not None:
            require(extra[di].get('tested',0)==done['safe'], 'geometry checks')
        out[di] = dict(complete=done, confirmed=extra[di].get('confirmed',0) if extra is not None else None,
                       support=s['treads'], outcomes=s['outcomes'],
                       before_first=Counter(d['outcome'] for d in part if d['level']==0),
                       after_ten=Counter(d['outcome'] for d in part if d['level']==10),
                       after_arrival=Counter(r['outcome'] for r in raw if r['di']==di and r['arrive'] is not None))
    return out


def paired(a,b):
    def by_start(folder):
        extra = read(folder/'support_geometry.json')['episodes']
        result = {}
        for r in map(json.loads,(folder/'details.jsonl').read_text().splitlines()):
            v = extra.get(r['id'])
            require((v is not None)==r['safe'], 'safety retest scope')
            ok = bool(v and v['geometry'] and v['landing'] and not v['contact'])
            result[r['di'],r['index']] = r['outcome'],ok
        return result
    left, right = by_start(a), by_start(b)
    require(left.keys()==right.keys(), 'common starts')
    data = {}
    for di in ('UP','DOWN'):
        hits = [k for k in left if k[0]==di]
        data[di] = dict(outcomes=Counter(left[k][0]+' to '+right[k][0] for k in hits),
                        both_confirmed=sum(left[k][1] and right[k][1] for k in hits))
    return data


def report(raw_checks=(6400,6450,6500)):
    starts = {}
    results = {}
    for gpu, ends in ((0, (650, 900, 937)), (1, (*range(1000,1501,50), 1528))):
        for n in ends:
            d = Path('boundary')/f'gpu{gpu}_u{n}'
            results[d.name] = dict(fixed=fixed(d, starts), training=training(d,gpu,n))
    from physx.adapt_report import aggregate, name
    for n in (0,6350,6400,6450,6500):
        d = Path('pilots')/name(n)
        results[d.name] = item = dict(fixed=fixed(d, starts))
        if n:
            rows = [read(Path('physx/roll_f200bb')/f'update-{346+i:06d}.json') for i in range(n-49,n+1)]
            item['training'] = aggregate(rows)
            endings = [r for v in rows for r in v['episode_ends'] if r['lane']%2==1]
            rewards = {}
            for reason, label in ((2,'course_exit'), (3,'fall'), (5,'complete')):
                values = [r['reward'] for r in endings if r['reason']==reason]
                if values:
                    rewards[label] = dict(n=len(values), lowest=min(values), highest=max(values),
                                          nonnegative=sum(x>=0 for x in values))
            require(sum(x['n'] for x in rewards.values())==len(endings), 'descent reasons')
            item['down_terminal_rewards'] = rewards
            proof = read(d/'on_policy_inputs.json')
            require(proof['episodes']==200 and proof['checkpoint']==rows[-1]['checkpoint_sha256']
                    and max(proof[k] for k in ('mean','full','feedback'))<1e-5,'parity')
            item['parity'] = proof
            item['axes_contacts'] = {di:{k:s[k] for k in ('axis','contacts','leg_events')}
                                     for di,s in read(d/'summary.json').items()}
    for n in raw_checks:
        item = results[name(n)]
        d = Path('pilots')/name(n)
        item['paired_previous'] = paired(Path('pilots')/name(n-50),d)
        item['guard'] = audit(d)
        item['exits'] = classify_exits(d)['DOWN']
    return results


if __name__=='__main__':
    print(json.dumps(report(),ensure_ascii=False,allow_nan=False,indent=2))
