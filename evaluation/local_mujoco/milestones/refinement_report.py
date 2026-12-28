"""Summarize a verified block of local search and fixed evaluation, with no episode data."""
import hashlib
import json
from pathlib import Path
import sys
from collections import Counter

import numpy as np
from verify_ticks import require


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def training(n):
    root = Path('refine')
    archive = root/'archive'
    records = root/'records'
    parent = digest(root/'source/initial.json' if n==50 else records/f'update-{n-50:06d}.json')
    results = [read(archive/f'block-{i:06d}-{i+9:06d}.verified.json') for i in range(n-49,n,10)]
    require(all(v['verified'] and v['episodes']==360 for v in results), 'training archive')
    rows = [r for v in results for r in v['center_episodes']]
    require(len(rows)==300, 'training sample size')
    stats = {}
    for k in ('episodes','physics_ticks','control_ticks','terrain_contact_rows','leg_events'):
        stats[k] = sum(v[k] for v in results)
    stats['directions'] = {}
    for di in ('UP','DOWN'):
        g = [r for r in rows if r['di']==di]
        stats['directions'][di] = dict(n=len(g),complete=sum(a['outcome']=='complete' for a in g),
            safe=sum(a['safe'] for a in g),mean_score=float(np.mean([a['score'] for a in g])),
            speed_counts=Counter(str(a['speed']) for a in g))
    seconds = 0.
    population_safe = 0
    original_wins = original_losses = paired = 0
    for i in range(n-49,n+1):
        p = records/f'update-{i:06d}.json'
        ck = read(p)
        require(ck['parent']==parent and ck['update']==i, 'checkpoint chain')
        parent = digest(p)
        seconds += ck['seconds']
        population_safe += int(np.sum(ck['safe']))
        if i>1:
            require(ck['pop'][0]==read(records/f'update-{i-1:06d}.json')['center'], 'center continuity')
        if ck['pop'][-1]==read(root/'source/initial.json')['theta']:
            base = np.asarray(ck['safe'][-1])
            center = np.asarray(ck['safe'][0])
            paired += len(base)
            original_wins += int(np.sum(base & ~center))
            original_losses += int(np.sum(center & ~base))
    require(parent==results[-1]['checkpoint'], 'checkpoint hash')
    stats.update(checkpoint=parent, seconds=seconds, physics_hz=stats['physics_ticks']/seconds,
                 population_safe=population_safe,paired=paired,initial_only=original_wins,
                 center_only=original_losses)
    return stats


def geometry_counts(extra,current):
    """Old archives recorded an empty Counter when no trial qualified for the extra checks."""
    result={}
    for di in ('UP','DOWN'):
        count=current[di]['counts'][2]
        row=extra[di]
        if row=={} and count==0:
            row=dict(tested=0,geometry_failed=0,extra_contact=0,flat_failed=0,confirmed=0)
        require(row.get('tested')==count and 0<=row.get('confirmed',-1)<=count,'comparison sample size')
        result[di]=row
    return result


def evaluation(model,previous,identity):
    d = Path('pilots')/model
    require((d/'ready').exists() and read(d/'verified.json')['verified'], 'evaluation archive')
    policy = read(d/model/'feedback.json')
    require(read(d/model/'residual.json')['training_checkpoint']==identity, 'policy identity')
    require(policy['recipe_sha256']==digest(d/model/'residual.json') and
            policy['feedback_sha256']==digest(d/model/'feedback.onnx'), 'ONNX identity')
    trials = [json.loads(s) for s in (d/'trials.jsonl').read_text().splitlines()]
    maximum = max(x['feedback_error'] for x in trials)
    require(maximum<1.e-5 and len(trials)==200, 'policy parity')
    current = read(d/'summary.json')
    prior = read(Path('pilots')/previous/'summary.json')
    extra = geometry_counts(read(d/'support_geometry.json')['aggregate'],current)
    return dict(model=model, previous=previous, policy=policy, fixed=current, geometry=extra,
                verified=read(d/'verified.json'), previous_counts={k:v['counts'] for k,v in prior.items()},
                max_error=maximum, costs=read(d/'costs.json'))


def report(n,out):
    require(n>0 and n%50==0,'boundary')
    tr=training(n)
    policies = [evaluation(f'gpu1_{kind}_{n}',f'gpu1_{kind}_{n-50}' if n>50 else baseline,tr['checkpoint'])
        for kind,baseline in [('refine','gpu1_close_2_6'),('projected','gpu1_bounded26')]]
    out.mkdir(parents=True,exist_ok=True)
    base=out/f'local_{n}'
    base.with_suffix('.json').write_text(json.dumps(dict(update=n,training=tr,policies=policies),
        indent=2,allow_nan=False)+'\n')
    text=[]
    add=text.append
    add(f'# 로컬 보정 학습 {n-49}–{n}회')
    add('')
    add('U346의 Actor와 깊이 인코더를 고정한 로컬 교차 엔트로피 탐색이다. 원격 GPU 0·1의 PPO 횟수와 별도로 센다. 매 경계의 갱신 후 평균 계수를 양방향에 공통으로 적용했다. 두 행동 이력 방식의 통계는 분리했다.')
    add('')
    add('## 0.50 m/s 고정 조건')
    add('')
    add('| 방식 | 방향 | 직전 일반/안전 | 일반 | 안전 | 안전 변화 | 추가 검산 통과 |')
    add('|---|---|---:|---:|---:|---:|---:|')
    for item, label in zip(policies,('원래 이력','출력 제한')):
        for di,k in [('UP','상행'),('DOWN','하행')]:
            s=item['fixed'][di]
            _,general,safe=s['counts']
            _,gb,sb=item['previous_counts'][di]
            check=item['geometry'][di]['confirmed']
            add(f'| {label} | {k} | {gb}/{sb} | {general} | {safe} | {safe-sb:+d}%p | {check} |')
    add('')
    add('각 방향 100회다. 첫 경계의 직전 값은 [초기 정책](policy.md)이다. 일반과 안전의 정의는 [기본 평가](README.md)와 같다. 마지막 열은 안전 완주 중 수직 합력과 접촉 위치, 도착 후 전 구간 직립과 이동을 더 엄격하게 확인한 수다. 반지름 5 mm인 발 충돌 구의 중심이 지형 내부로 들어가면 MuJoCo 3.2.3의 접촉 거리는 −5 mm에서 포화한다. 추가 검산에서는 이때 평면의 높이가 복원되지 않는 접촉을 지지에서 제외한다. 물리 엔진과 합격 한계는 바꾸지 않았다.')
    add('')
    add('## 학습 자료')
    add('')
    add(f"50회 동안 각 6개 후보에 동일한 6개 시작점을 썼다. 검산한 {tr['episodes']:,}건에서 {tr['physics_ticks']:,}틱과 {tr['terrain_contact_rows']:,}개 접촉 행을 보존했다. 기록된 갱신 시간은 {tr['seconds']:.1f}초, 처리량은 초당 {tr['physics_hz']:.0f} 물리 틱이다.")
    add('')
    for di,k in [('UP','상행'),('DOWN','하행')]:
        a=tr['directions'][di]
        add(f"- {k}은 갱신 전 평균 계수로 {a['n']}건 중 일반 {a['complete']}건, 안전 {a['safe']}건이며 평균 학습 점수는 {a['mean_score']:.2f}점이었다.")
    add(f"- 초기 계수와 같은 조건을 비교한 {tr['paired']}쌍 중 갱신 전 평균만 안전한 경우가 {tr['center_only']}건, 초기 계수만 안전한 경우가 {tr['initial_only']}건이다.")
    add('- 훈련 중에는 하행 근거리 표본을 더 자주 사용하고 속도를 0.45·0.50·0.55 m/s로 섞는다. 훈련 표본은 고정 시험의 분모에 더하지 않는다. 로컬 탐색에서는 PPO 손실이나 Adam 갱신이 없다.')
    add('')
    for item,label in zip(policies,('원래 이력','출력 제한')):
        add('## '+label)
        add('')
        add(f"보정 그래프 SHA-256은 `{item['policy']['feedback_sha256']}`이다. {item['verified']['frames']:,}개 행동에서 NumPy와 ONNX의 최대 오차는 {item['max_error']:.8g}로 확인됐다.")
        add('')
        for di,k in [('UP','상행'),('DOWN','하행')]:
            s=item['fixed'][di]
            a=item['costs'][di]['means']
            contacts=', '.join(f"{name} {v['episodes']}건/{v['events']}회" for name,v in s['contacts'].items()) or '없음'
            joints=', '.join(f"{kind} {name} {v[0]}건" for kind in ('edu','velocity','torque') for name,v in s['axis'][kind].items()) or '없음'
            add(f"- {k} 1–10단 순차 지지 건수는 "+', '.join(map(str,s['treads']))+'이다.')
            add(f"- {k} 비발 접촉은 {contacts}. 한계 초과는 {joints}.")
            add(f"- {k} 실제 평균 속도는 {s['mean_vx']:.3f} m/s, 평지는 {s['mean_flat_vx']:.3f} m/s다. 로컬 환산 평균에서 단 보상 {a['step']:+.3f}, 다리 접촉 {a['leg']:+.3f}, 관절 여유 {a['general']:+.3f}, 종료 {a['failure']:+.3f}이다.")
        add('')
    add(f"학습 상태 SHA-256은 `{tr['checkpoint']}`이다. [세부 집계]({base.name}.json)에 관절별 각도·속도·토크와 최대 초과량, 연속 시간, 거리와 첫발별 안전 완주 수, 보상 항목을 기록했다.")
    base.with_suffix('.md').write_text('\n'.join(text)+'\n')


if __name__=='__main__':
    report(int(sys.argv[1]),Path(sys.argv[2]))
