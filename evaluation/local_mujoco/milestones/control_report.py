"""Append validated per-direction paired comparisons, independent of policy selection."""
import json
from pathlib import Path
import sys
from verify_ticks import require


def get(p):
    return json.loads(p.read_text())


def compare(n, docs, pilots):
    header='## 발목 보정 정책의 분리 시험'
    target=docs/f'local_{n}.md'
    data=get(target.with_suffix('.json'))
    previous=get(docs/f'local_{n-50}.json')
    text=[]
    add=text.append
    add(header)
    add('')
    add('같은 학습 저장점에 [발목 속도 보정](forecast.md)을 적용했다. [롤 보정](roll.md)은 이 방식에 양쪽 발목 롤 목표를 제약하는 항을 더한다. 시간과 관측을 포함한 모든 계산은 두 방향에서 같다. 정책 이력에는 보정한 행동을 그대로 쓰고 PD 입력만 기존 EDU 범위로 제한한다. 각 열은 방향당 100회이며 추가 검산은 안전 완주 중 접촉면 높이 복원과 평지 검사를 함께 통과한 수다.')
    add('')
    add('| 정책 | 방향 | 직전 일반/안전 | 현재 일반/안전 | 안전 변화 | 추가 검산 | 최고 안전과 경계 |')
    add('|---|---|---:|---:|---:|---:|---:|')
    pairs=[('UP','상행'),('DOWN','하행')]
    methods=[('forecast','속도 보정',100),('roll','롤 보정',250)]
    for key,label,begin in methods:
        item=data[key]
        rows=[get(docs/f'local_{j}.json')[key] for j in range(begin,n+1,50)]
        for di,k in pairs:
            stats=item['fixed'][di]
            count,done,safe=stats['counts']
            require(count==100 and 0<=safe<=done<=100,'success counts')
            p=previous[key]['fixed'][di]['counts'] if key in previous else None
            old=f'{p[1]}/{p[2]}' if p else '첫 시험'
            gap=f'{safe-p[2]:+d}%p' if p else '—'
            top=max(row['fixed'][di]['counts'][2] for row in rows)
            best=next(j for j,v in enumerate(rows) if v['fixed'][di]['counts'][2]==top)
            check=item['geometry'][di]['confirmed']
            add(f'| {label} | {k} | {old} | {done}/{safe} | {gap} | {check} | {top}% ({begin+50*best}회) |')
    add('')
    add('최고 안전은 같은 계열 안에서 해당 방향의 최초 최고점을 표시한다. 이 열의 상행과 하행을 조합해 합격을 판정하지 않는다.')
    for key,label,begin in methods:
        x=data[key]
        d=pilots/x['model']
        trials=list(map(json.loads,open(d/'trials.jsonl')))
        require(len(trials)==200 and all(t['pt']==x['policy']['recipe_sha256'] for t in trials),'policy')
        require(x['verified']['verified'] and x['verified']['control_ticks']==sum((t['steps']+3)//4 for t in trials),'policy ticks')
        records=list(map(json.loads,open(d/'details.jsonl')))
        require(len(records)==200 and {t['id'] for t in trials}=={t['id'] for t in records},'panel')
        add('')
        add('### '+label)
        add('')
        add(f"보정 ONNX SHA-256은 `{x['policy']['feedback_sha256']}`이다. {x['verified']['control_ticks']:,}회 결정에서 기준 계산과 최대 차이는 {x['max_error']:.4g}였다. 원자료는 {x['verified']['physics_ticks']:,}개 물리 틱이다.")
        add('')
        for di,k in pairs:
            a=x['fixed'][di]
            raw=sum(bool(r['axis']['raw_target']) for r in records if r['di']==di)
            pair=x['compare'][di][0]
            before,after,lost,gain=pair['safe']
            require(pair['n']==100 and before+gain-lost==after==a['counts'][2],'paired delta')
            other='속도 보정' if key=='roll' else '원래 이력'
            c=x['costs'][di]['means']
            add(f'- {k}은 같은 시작점에서 {other} 대비 안전 완주가 {before}→{after}건이다. 새 성공 {gain}건, 새 실패 {lost}건이다. 1–10단 지지는 '+', '.join(map(str,a['treads']))+'건이다.')
            add(f"- {k} 첫 단을 왼발로 지지한 경우 안전 {a['first']['L'][2]}/{a['first']['L'][0]}, 오른발은 {a['first']['R'][2]}/{a['first']['R'][0]}이다. 첫 단 거리 0.40–0.50, 0.50–0.60, 0.60–0.70 m에서 안전 완주는 "+', '.join(f'{v[2]}/{v[0]}' for v in a['distances'])+'이다.')
            joints=', '.join(f"{kind} {j} {v[0]}건" for kind in ('edu','velocity','torque') for j,v in a['axis'][kind].items()) or '없음'
            touch=', '.join(f"{j} {v['episodes']}건/{v['events']}회" for j,v in a['contacts'].items()) or '없음'
            add(f'- {k} 비발 접촉은 {touch}. 실제 한계 위반은 {joints}. PD 입력 제한 전 원시 목표가 한계를 벗어난 시행은 {raw}건이다.')
            old=previous.get(key)
            def change(field):
                if not old:
                    return f'{c[field]:+.3f}'
                diff=c[field]-old['costs'][di]['means'][field]
                return f'{c[field]:+.3f} ({diff:+.3f})'
            add(f"- {k} 전진 평균은 {a['mean_vx']:.3f} m/s, 도착 후는 {a['mean_flat_vx']:.3f} m/s다. 로컬 환산 평균은 단 보상 {change('step')}, 다리 충돌 {change('leg')}, 일반 관절 여유 {change('general')}, 무릎 여유 {change('margin')}, 종료 {change('failure')}이다.")
    add('')
    add('괄호는 같은 정책 계열의 직전 경계와 비교한 차이다. 링크별 접촉은 한쪽 다리에서 동시 발생할 수 있어 다리 감점 수와 합계가 다르다. 보상은 원격 식을 적용한 로컬 추정치다. 학습 중 탐색 점수와 원격 PPO 로그는 별도로 유지했다.')
    add('')
    original=target.read_text()
    require(header not in original, 'duplicate section')
    target.write_text(original.rstrip()+'\n\n'+'\n'.join(text))


if __name__=='__main__':
    compare(int(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
