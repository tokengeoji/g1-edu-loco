"""Report a complete local G1 adaptation interval without pooling contacts or simulators."""
from pathlib import Path
from collections import Counter
import json
import sys

import numpy as np

from verify_series import check_series, sha, read
from verify_ticks import require


def interval(root,variant,n):
    line=root/('adapt' if variant=='adapt' else 'physx/search')
    states=[read(line/'records'/f'update-{k:06d}.json') for k in range(n-49,n+1)]
    bits=np.array([u['safe'] for u in states],bool)
    expected=(50,9,4) if variant=='adapt' else (50,7,4)
    require(bits.shape==expected,'search size')
    directions=[s['direction'] for s in states[0]['starts']]
    require(all([v['direction'] for v in r['starts']]==directions for r in states),'order')
    centers=[np.array(v['center']) for v in states]
    distance=float(np.linalg.norm(centers[-1]-np.array(states[0]['pop'][0])))
    counts={}
    for d in ('UP','DOWN'):
        b=bits[:,:,np.array(directions)==d]
        counts[d]=dict(n=int(b.size),all=int(b.sum()),center_n=int(b[:,0].size),
                       center=int(b[:,0].sum()),early=int(b[:10,0].sum()),late=int(b[-10:,0].sum()),
                       ten_n=int(b[:10,0].size))
    mixed=any('paired' in u for u in states)
    sims={}
    if mixed:
        require(variant=='physxfit' and all('paired' in u for u in states),'mixed interval')
        other=np.array([u['paired']['safe'] for u in states],bool)
        require(bits.shape==other.shape,'matched starts')
        for label,values in [('physx',bits),('mujoco',other),('both',bits & other)]:
            sims[label]={}
            for di in ('UP','DOWN'):
                b=values[:,:,np.array(directions)==di]
                sims[label][di]=dict(population=int(b.sum()),total=int(b.size),center=int(b[:,0].sum()),
                                     first_ten=int(b[:10,0].sum()),last_ten=int(b[-10:,0].sum()),
                                     center_count=int(b[:,0].size))
    return dict(first=n-49,last=n,seconds=sum(v['seconds'] for v in states),paired_counts=sims,
                counts=counts,center_delta_l2=distance,sigma=np.mean(states[-1].get('short_sigma', states[-1]['sigma'])),
                mean_objective=float(np.mean([v['objectives'][0] for v in states])))


def evaluation(root,name):
    d=root/'pilots'/name
    verified=read(d/'verified.json')
    require(verified['verified'] and verified['episodes']==200,'replay proof')
    for file in ('residual.json','feedback.onnx','exported/actor.onnx','exported/0-depth_encoder.onnx'):
        require((d/name/file).is_file(),file)
    graphs={k:sha(d/name/k) for k in ('residual.json','feedback.onnx','exported/actor.onnx','exported/0-depth_encoder.onnx')}
    summary=read(d/'summary.json')
    proof=read(d/'support_geometry.json')['aggregate']
    rows=list(map(json.loads,open(d/'trials.jsonl')))
    reference=read(root/'source/matrix_50.json')['episodes']
    require(len(rows)==200 and all(v['pt']==graphs['residual.json'] and v['feedback_error']<1.e-5 and
            v['hz']==200 and v['depth']==50 and v['delay']==.02 and v['speed']==.5 for v in rows),'policy outputs')
    require({(v['di'],v['index'],v['dist'],v['initial_y_m'],v['seed']) for v in rows}==
            {(v['direction'],v['index'],v['dist_to_first_step_m'],v['initial_y_m'],v['seed']) for v in reference},'starts')
    return dict(graphs=graphs,summary=summary,geometry=proof,costs=read(d/'costs.json'),
                parity=max(v['feedback_error'] for v in rows),ticks=verified['physics_ticks'])


def run(root,n,variant,dest):
    assert variant in ('adapt','physxfit') and n>0 and n%50==0
    parent='gpu1_projected_200'
    name=f'gpu1_{variant}_{n}'
    k='충돌 형상 보정' if variant=='adapt' else 'PhysX 보정'
    benchmark,prior=check_series(root,n,min(3,n//50),variant=variant)
    current=interval(root,variant,n)
    old=interval(root,variant,n-50) if n>50 else None
    compare=f'gpu1_{variant}_{n-50}' if old else parent
    models={'기본':name,'정강이 앞쪽 원통':name+'_usd_outer','정강이와 발끝':name+'_usd_both'}
    tests={label:evaluation(root,m) for label,m in models.items()}
    ref=tests['기본']
    require(all(v['graphs']==ref['graphs'] for v in tests.values()),'models across conditions')
    row=benchmark['fixed'][-1]
    require(ref['graphs']['feedback.onnx']==row['feedback'],'policy')
    before=evaluation(root,compare)
    report=dict(experiment=variant,update=n,history=benchmark,training=current,prior_training=old,
                previous=compare,tests=tests)
    lines=[f'# 로컬 {k} {n}회 경계','',
           'GPU 1 U346에서 내보낸 Actor·Depth Encoder와 로컬 200회 출력 제한 보정을 이어받았다. 원격 PPO 갱신과 별도로 센다. 가까운 지형에 반응하는 계수 10개만 변경하고 나머지 32개와 명령 범위, 관절·접촉 판정을 유지했다.','',
           '## 고정 가중치 시험','',
           '각 방향 100건 중 일반 완주 / 기본 안전 / 접촉면과 도착 보행 추가 검산 통과 건수다. 상하행, 형상별 보조 시험 모두 같은 그래프를 사용했다. 18 cm × 29 cm × 10단, 0.50 m/s, 물리와 PD 200 Hz, 정책과 깊이 50 Hz, 깊이 지연 20 ms, 명령 지연 0이다.','',
           '| MuJoCo 조건 | 상행 | 하행 |','|---|---:|---:|']
    for label,x in [('비교 정책 '+compare,before),*tests.items()]:
        vals=[]
        for di in ('UP','DOWN'):
            c=x['summary'][di]['counts']
            vals.append(f"{c[1]} / {c[2]} / {x['geometry'][di].get('confirmed',0)}")
        lines.append(f"| {label} | "+' | '.join(vals)+' |')
    lines+=['','## 학습 구간과 고정 시험의 차이','',
            f"갱신 {n-49}–{n}에서 평균 계수의 이동량은 L2 기준 {current['center_delta_l2']:.5f}, 계산 시간 합계는 {current['seconds']:.1f}초다. 매번 같은 초기 조건으로 후보들을 비교했다. 아래 수치는 각 갱신 직전 평균 계수의 학습 표본이다. 여러 후보를 고정 평가 성적에 넣지 않았다.",'']
    for d,title in [('UP','상행'),('DOWN','하행')]:
        c=current['counts'][d]
        lines.append(f"- {title} {c['center']}/{c['center_n']}건. 첫 10회 {c['early']}/{c['ten_n']}건, 마지막 10회 {c['late']}/{c['ten_n']}건.")
    if current['paired_counts']:
        if variant=='physxfit' and n>=200:
            lines+=['','151회부터 첫 깊이 영상 때문에 해당 보정이 일곱 후보 모두에서 비활성인 조건은 순위 계산에만 PhysX 점수의 후보 평균을 사용했다. 아래 안전 건수와 개별 점수는 원래 관측값을 그대로 사용했다.']
        lines+=['','위 수치는 PhysX 단독의 판정이다. MuJoCo도 같은 후보와 출발점을 사용한다. 각 후보와 출발점에서 두 엔진의 낮은 점수를 먼저 선택했다. 상행 평균에 상행 최솟값의 0.22배와 하행 평균의 0.20배를 더해 후보의 순위를 정했다. 갱신 전 중심 및 전체 후보의 안전 판정을 구별한다.','',
                '| 엔진 | 상행 중심 | 하행 중심 | 상행 전체 | 하행 전체 |','|---|---:|---:|---:|---:|']
        for key,label in [('physx','PhysX'),('mujoco','MuJoCo'),('both','두 엔진 동시')]:
            b=current['paired_counts'][key]
            vals=[f"{b[di][x]} / {b[di][count]}" for x,count in [('center','center_count'),('population','total')]
                  for di in ['UP','DOWN']]
            lines.append(f"| {label} | "+' | '.join(vals)+' |')
        lines+=['','같은 출발점에서 비교한 후보 7개의 점수는 서로 독립적이지 않다. 이 표의 중심은 갱신마다 달라진다. 50회 고정 시험에는 마지막 갱신 직후의 단일 중심을 사용한다.']
    lines+=['','## 기본 장면의 실패와 안전 항목','']
    for di,title in [('UP','상행'),('DOWN','하행')]:
        a=ref['summary'][di]
        b=before['summary'][di]
        lines += [f'### {title}','',
                  f"비교 정책 대비 일반 완주는 {a['counts'][1]-b['counts'][1]:+d}건, 기본 안전 완주는 {a['counts'][2]-b['counts'][2]:+d}건 변했다. 단별 순차 지지는 "+', '.join(map(str,a['treads']))+'건이다.','',
                  '종료 사유별 건수는 '+', '.join(f'{r} {q}' for r,q in a['outcomes'].items())+'이다.','',
                  '| 비발 접촉 부위 | 시행 | 사건 | 물리 틱 | 최대 힘 N |','|---|---:|---:|---:|---:|']
        for link,x in a['contacts'].items():
            lines.append(f"| {link} | {x['episodes']} | {x['events']} | {x['ticks']} | {x['peak_n']:.2f} |")
        if not a['contacts']:lines+=['| 없음 | 0 | 0 | 0 | 0 |']
        lines+=['','| 한계 | 관절 | 시행 | 샘플 | 최대 초과량 | 최장 ms |','|---|---|---:|---:|---:|---:|']
        for group,items in a['axis'].items():
            for joint,x in items.items():
                lines.append(f'| {group} | {joint} | {x[0]} | {x[1]} | {x[2]:.6g} | {x[3]:g} |')
        if not any(a['axis'].values()):lines.append('| 없음 | — | 0 | 0 | 0 | 0 |')
        lines+=['','위치는 rad, 속도는 rad/s, 토크는 N·m이다. 목표는 제어 주기, 실제 상태는 물리 주기로 집계한다.','',
                '평가 궤적에 적용한 비용식의 항목별 평균이다. 학습 중 보상 기록과 분리한다.','',
                '| 항목 | 비교 정책 | 현재 | 변화 |','|---|---:|---:|---:|']
        for key,value in ref['costs'][di]['means'].items():
            last=before['costs'][di]['means'][key]
            lines.append(f'| {key} | {last:.5f} | {value:.5f} | {value-last:+.5f} |')
        lines+=['']
    lines+=['## 검증 기록','',f"- 고정 그래프 SHA-256 `{row['feedback']}`",f"- 학습 상태 SHA-256 `{row['training']}`",
            f"- 기본 장면 {ref['ticks']:,}틱, 직접 계산과 ONNX의 최대 행동 차이 {ref['parity']:.7g}.",
            f"- 연속 세 경계 기본 안전 기준 {'통과' if benchmark['three_boundaries'] else '미충족'}, 추가 접촉면 검산 {'통과' if benchmark['three_geometry'] else '미충족'}.",
            '- 미사용 초기 조건과 별도 물리 환경 확인 전에는 이 결과로 목표 달성을 선언하지 않는다.']
    path=dest/f'{variant}_{n}'
    path.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    path.with_suffix('.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(path,benchmark['fixed'][-1],flush=True)


if __name__=='__main__':
    run(Path('.'),int(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
