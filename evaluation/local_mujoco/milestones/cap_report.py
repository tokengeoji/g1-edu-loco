"""Verified aggregate report for the ankle feedback used in both training and testing."""
from collections import Counter
from statistics import median
from pathlib import Path
import json
import sys

from refinement_report import evaluation, training, read
from verify_series import check_series
from verify_ticks import require

SIDES = [('UP','상행'),('DOWN','하행')]


def compare(prev, cur):
    def data(d):
        rows=list(map(json.loads,(d/'details.jsonl').read_text().splitlines()))
        extra=read(d/'support_geometry.json')['episodes']
        out={}
        for row in rows:
            key=(row['di'],row['index'],row['dist'],row['y'])
            require(key not in out and (row['id'] in extra)==row['safe'],'valid support identities')
            g=extra.get(row['id'])
            out[key]=dict(complete=row['outcome']=='complete', safe=row['safe'],
                          confirmed=bool(g and g['geometry'] and g['landing'] and not g['contact']),
                          body=bool(row['contacts']), axis=any(row['axis'][a] for a in ('urdf','edu','velocity','torque')))
        require(len(out)==200,'starts')
        return out
    a,b=data(prev),data(cur)
    require(a.keys()==b.keys(),'paired starts')
    changes={}
    for side,_ in SIDES:
        changes[side]={}
        for field in ['complete','safe','confirmed','body','axis']:
            pairs=Counter((a[k][field],b[k][field]) for k in a if k[0]==side)
            require(sum(pairs.values())==100,'direction count')
            changes[side][field]=dict(both=pairs[True,True], gained=pairs[False,True],
                                     lost=pairs[True,False], neither=pairs[False,False])
    return changes


def quality(cur):
    episodes=read(cur/'support_geometry.json')['episodes']
    rows=list(map(json.loads,(cur/'details.jsonl').read_text().splitlines()))
    out={}
    for side,_ in SIDES:
        group=[r for r in rows if r['di']==side]
        accepted=[]
        first=Counter()
        timing=[]
        for row in group:
            g=episodes.get(row['id'])
            if g and g['geometry'] and g['landing'] and not g['contact']:
                require(g['level']==10 and len(g['foot'])==10 and g['minimum_force']>=.35 and
                        g['distance']>=1. and g['minimum_up']>=.8,'support and posture')
                accepted.append(g)
            if row['contacts']:
                at=min(v['first_s'] for v in row['contacts'].values())
                surfaces=sorted(set(v['surface'] for v in row['contacts'].values() if v['first_s']==at))
                first[' + '.join(surfaces)]+=1
                timing.append(at)
        out[side]=dict(confirmed=len(accepted),first_contact_surface=first,
                       median_first_contact_s=median(timing) if timing else None,
                       min_post_arrival_m=min((r['distance'] for r in accepted),default=None),
                       min_vertical_load_bw=min((r['minimum_force'] for r in accepted),default=None),
                       min_up=min((r['minimum_up'] for r in accepted),default=None))
    return out


def measure(n):
    require(n>=450 and n%50==0,'eligible boundary')
    series,_=check_series(Path('.'),n,min(3,(n-400)//50),variant='cap10')
    tr=training(n)
    model=f'gpu1_cap10_{n}'
    prev=f'gpu1_cap10_{n-50}'
    cur=Path('pilots')/model
    prevdir=cur.with_name(prev)
    fields=evaluation(model,prev,tr['checkpoint'])
    fields['pairs']=compare(prevdir,cur)
    fields['quality']=quality(cur)
    fields['last_tread']=read(cur/'last_tread.json')['aggregate']
    earlier=read(prevdir/'costs.json')
    for side,_ in SIDES:
        v=fields['costs'][side]['means']
        w=earlier[side]['means']
        require(w.keys()==v.keys(),'same cost metrics')
        fields['costs'][side]['change']={key:val-w[key] for key,val in v.items()}
        ok=fields['pairs'][side]['confirmed']
        require(ok['both']+ok['gained']==fields['geometry'][side].get('confirmed',0)==fields['quality'][side]['confirmed'],'confirmation')
    corrected=[r for j in range(n-49,n,10)
               for r in read(Path('refine/archive')/f'block-{j:06d}-{j+9:06d}.verified.json')['roll_training']]
    require(len(corrected)==50 and sum(r['decisions'] for r in corrected)==tr['control_ticks'],'decision records')
    tr.update(corrected=sum(r['changed'] for r in corrected), max_error=max(r['max_error'] for r in corrected))
    require(tr['corrected']>0 and tr['max_error']<1.e-5,'training feedback')
    stages=[read(Path('refine/records')/f'update-{u:06d}.json') for u in range(n-49,n+1)]
    axes={len(r['sigma']) for r in stages}
    require(len(axes)==1 and all(len(r['sigma'])==11+bool(r.get('tune_flex')) for r in stages),
            'number of tuned coefficients')
    if any(r.get('tune_flex') for r in stages):
        tr['tuned']=axes.pop()
        tr['flexion']=[stages[0]['pop'][0][20],stages[-1]['center'][20]]
        tr['finish_bonus']=sum(sum(sum(v) for v in r['finish_bonus']) for r in stages)
    prev_tr=training(n-50)
    return dict(update=n,training=tr,prior_training=prev_tr['directions'],fixed=fields,series=series)


def render(result):
    n=result['update']
    tr=result['training']
    cur=result['fixed']
    lines=[f'# 로컬 제어 보정 {n-49}~{n}회', '',
           f'GPU 1 U346의 Actor와 깊이 인코더를 고정하고 보정 계수 42개 중 {tr.get("tuned",11)}개를 교차 엔트로피 방법으로 갱신했다. 두 방향에서 같은 제어기를 썼다. [발목 롤 목표 조정](roll_cap_400.md)을 401회부터 학습과 검증에 적용했다. 원격 PPO 횟수와 분리한다.', '',
           '## 고정 0.50 m/s', '',
           '| 방향 | 직전 일반 / 안전 | 일반 | 안전 | 안전 변화 | 추가 검산 | 새로 통과 / 탈락 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for di,ko in SIDES:
        _,general,safe=cur['fixed'][di]['counts']
        _,p,q=cur['previous_counts'][di]
        c=cur['pairs'][di]['confirmed']
        lines.append(f"| {ko} | {p} / {q} | {general} | {safe} | {safe-q:+d}%p | {c['both']+c['gained']} | {c['gained']} / {c['lost']} |")
    lines+=['','각 방향 100건이다. 추가 검산은 10단의 실제 윗면 지지와 접촉 위치, 수직 하중, 도착 후 양발 지지, 전 구간 직립과 1 m 전진까지 확인했다. 마지막 열은 추가 검산의 같은 초기 조건 간 변화다. 400회는 감도 비교용이며 연속 판정 대상에서 제외한다.','']
    for di,ko in SIDES:
        s=cur['fixed'][di]
        c=cur['costs'][di]
        q=cur['quality'][di]
        surfaces=', '.join(f'{k} {v}건' for k,v in q['first_contact_surface'].items()) or '없음'
        contact=', '.join(f"{k} {v['episodes']}건/{v['events']}회" for k,v in s['contacts'].items()) or '없음'
        axis=', '.join(f"{t} {k} {v[0]}건" for t in ['urdf','edu','velocity','torque'] for k,v in s['axis'][t].items()) or '없음'
        first=', '.join(f"{k} {v[2]}/{v[0]}" for k,v in s['first'].items() if v[0] and k)
        lines += [f'### {ko}', '',
                  '- 1~10단 순차 지지 건수는 '+', '.join(map(str,s['treads']))+'이다.',
                  f"- 첫발별 안전은 {first}이다. 실제 평균 속도는 {s['mean_vx']:.3f} m/s다.",
                  f'- 비발 접촉 부위별 시행과 사건 수는 {contact}.',
                  f'- 첫 비발 접촉의 지형은 {surfaces}.',
                  f'- 물리적 관절 한계 초과는 {axis}.',
                  '- 비용과 보상 평균은 '+', '.join(f"{label} {c['means'][key]:+.3f} ({c['change'][key]:+.3f})" for label,key in [('단','step'),('접촉','leg'),('관절','general'),('여유','margin'),('속도','velocity'),('종료','failure')])+'이다. 괄호는 직전 대비 변화다.', '']
        if q['confirmed']:
            lines += [f"추가 검산 통과 표본의 최소 도착 후 전진 거리는 {q['min_post_arrival_m']:.6f} m다. 10개 지지 구간 내 한 발 수직 하중의 최솟값은 체중의 {100*q['min_vertical_load_bw']:.3f}%다.",'']
    lines += ['## 학습 표본과 검증', '',
              f"50회 동안 {tr['episodes']:,}건, 물리 {tr['physics_ticks']:,}틱과 접촉 {tr['terrain_contact_rows']:,}행을 검산했다. {tr['seconds']:.1f}초 동안 초당 {tr['physics_hz']:.1f}틱을 처리했다. {tr['control_ticks']:,}개 제어 중 {tr['corrected']:,}개가 보호식 적용 전과 달랐다. 학습 중 최대 행동 오차는 {tr['max_error']:.4g}다.",'']
    for di,ko in SIDES:
        a,b=tr['directions'][di],result['prior_training'][di]
        lines.append(f"- {ko} 갱신 전 평균 계수의 안전은 {b['safe']}/{b['n']}에서 {a['safe']}/{a['n']}로 바뀌었다. 평균 점수는 {b['mean_score']:.2f}에서 {a['mean_score']:.2f}로 변했다.")
    lines+=['','학습 시작점과 0.45·0.50·0.55 m/s 지령은 섞여 있다. 환산 보상은 진단용이며 교차 엔트로피 학습 점수와 구분한다. 로컬 보정에는 PPO의 KL, 엔트로피, Critic 갱신이 없다.', '',
            f"학습 상태 SHA-256은 `{tr['checkpoint']}`이다. 고정 시험 {cur['verified']['frames']:,}개 행동의 최대 오차는 {cur['max_error']:.4g}다. [관절별 초과량과 연속 시간, 충돌 부위, 비용 및 계보](cap_{n}.json)를 함께 기록했다."]
    if tr.get('tuned')==12:
        first,last=tr['flexion']
        lines+=['',f"발목 피치 하한 부근의 보정 계수는 {first:.6f}에서 {last:.6f}로 변했다. "
                   f"전체 {tr['episodes']:,}건 중 기존 안전 {tr['population_safe']:,}건, "
                   f"윗면과 도착 보행을 확인하고 지급한 보너스는 {tr['finish_bonus']:,}건이다."]
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    result=measure(int(sys.argv[1]))
    path=Path(sys.argv[2])/('cap_'+sys.argv[1])
    path.with_suffix('.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    path.with_suffix('.md').write_text(render(result))
