"""Emit aggregate-only Korean scorecards from locally verified milestone folders."""
from pathlib import Path
import json
import sys


def load(p):
    return json.loads(p.read_text())


def fmt(x):
    return '미기록' if x is None else f'{x:.4g}'


def card(folder, output, prior, archived):
    gpu=folder.name[3]
    ck=load(folder/'checkpoint.json')
    u=ck['update']
    before,now=load(folder/'training.json')
    ev=load(folder/'summary.json')
    require_panel(ev)
    m=now['means']
    profile=('4단 혼합 14×30, 17×33, 19×29 cm · 물리와 PD 500 Hz · 깊이 30 Hz',
             '18×29 cm 10단 · 물리와 PD 200 Hz · 깊이 50 Hz, 한 프레임 지연')[int(gpu)]
    historical=(folder/'profile.json').is_file()
    lines=[f'# GPU {gpu} U{u} 검증', '',
        f'학습 구간은 U{u-49}–{u}이다. {profile}. 정책은 50 Hz, 이동 명령은 0.45–0.55 m/s다.',
        f'50회 중 다리 접촉 감점 적용 기록은 {now["samples_with_leg"]}회다. 각 다리의 이벤트당 −0.5점이며 재감지에 비접촉 100 ms가 필요하다.',
        '구간 내부에서 실행이 바뀌면 새 실행의 감점 항목이 없던 이전 기록은 구간 합계에 기여하지 않는다.',
        '', '## 고정 정책 MuJoCo', '',
        '방향마다 100회, 명령 0.50 m/s, 높이 18 cm, 디딤면 29 cm, 폭 1.3 m, 10단이다. [공통 기준과 한계](README.md)를 적용했다.',
        '', '| 방향 | 일반 | 안전 | 1단부터 10단까지 순차 지지 건수 | 이후 면만 지지한 실패 | 경계에서 전도 판정 변화 |',
        '|---|---:|---:|---|---:|---:|']
    for di,label in [('UP','상행'),('DOWN','하행')]:
        v=ev[di]
        lines.append(f'| {label} | {v["counts"][1]}% | {v["counts"][2]}% | {" · ".join(map(str,v["treads"]))} | {v["skip"]} | {v["edge_fall"]} |')
    lines+=['','일반과 안전은 동일한 정책의 결과다. 경계 판정 변화는 직전 틱의 바닥을 대입하면 그 틱의 전도 조건이 사라지는 경우다. 완주로 바꾸지 않았다.']
    if historical:
        prefix=[f'# GPU {gpu} U{u} 선행 실행 검증','',
            f'저장된 U{u-49}–U{u} 구간을 재분석했다. 이 정책은 현재 진행 중인 학습의 선행 가중치다.']
        runtime=load(folder/('after'+gpu)/'hardware.json')
        notes={}
        for record in sorted((folder/('after'+gpu)).glob('update-*.json')):
            r=load(record)
            spec=r['courses']
            task='도착 후 1 m 보행' if spec.get('flat_walk_m')==1. else '기존 도착 판정'
            speed=', '.join(k.replace('-','–') for k in r.get('speed_tracking',{})) or '미기록'
            camera=int(spec['depth_hz'])
            if spec['steps']!=(4 if gpu=='0' else 10) or spec['physics_hz']!=runtime['physics_hz']:
                raise ValueError('check course identity')
            terrain='혼합 4단' if gpu=='0' else '목표 10단'
            landing=spec.get('landing_length_m') if gpu=='0' else spec['platforms_m'][1]
            if landing is not None:
                terrain+=f', 도착면 {landing:g} m'
            k=(terrain,camera,task,speed)
            notes.setdefault(k,[]).append(r['update'])
        prefix+=['', '### 학습 설정', '']
        for (terrain,camera,task,speed),updates in notes.items():
            if sorted(updates)!=list(range(min(updates),max(updates)+1)):
                raise ValueError('nonconsecutive course settings')
            label=f"U{min(updates)}" if len(updates)==1 else f"U{min(updates)}–U{max(updates)}"
            prefix.append(f"- {label} 구간은 {terrain}, {task}, 명령 {speed} m/s, 물리·PD {runtime['physics_hz']} Hz, 깊이 {camera} Hz다.")
        depth='50 Hz와 20 ms 지연' if gpu=='1' else '30 Hz와 추가 지연 0 ms'
        prefix+=['',f"현재와 같은 고정 재시험에는 목표 10단, 정책 50 Hz, 물리·PD {runtime['physics_hz']} Hz, 깊이 {depth} 조건을 사용했다. 학습 프로필과 고정 시험 프로필은 별도 보존했다."]
        prefix.append('원격 훈련 로그상 다리 이벤트 감점은 이 구간에 없었다. 아래의 발별 지지와 다리 충돌 비용 계산은 비교용 로컬 분석이다.')
        prefix.append('이 구간의 훈련 원본은 '+', '.join(f'{name} {n}회' for name,n in now['runs'].items())+'다.')
        if 'settle_timeout' in now['reward_sums']:
            prefix.append('도착 후 정지 판정이 있던 시기의 원격 일반 완주율은 후속 1 m 보행 과제와 판정이 다르다. 고정 시험은 동일한 도착 후 1 m 기준을 적용한다.')
        lines=prefix+['']+lines[lines.index('## 고정 정책 MuJoCo'):]
    if (folder/'support_geometry.json').exists():
        geom=load(folder/'support_geometry.json')['aggregate']
        g=[geom.get(di,{}).get('confirmed',0) for di in ('UP','DOWN')]
        lines+=['',f'수직 힘과 접촉면을 보수적으로 다시 확인한 통과 수는 상행 {g[0]}건, 하행 {g[1]}건이다. [기본 및 추가 검사 구분](last_tread.md)을 참조한다.']
    if (folder/'last_tread.json').exists():
        last=load(folder/'last_tread.json')['aggregate']
        if last['n']:
            lines+=['',f"하행 안전 {last['n']}건 중 10단을 지지하는 한 발이 같은 구간에 도착면도 누른 경우는 {last['same_foot_landing']}건이다. 10단 단독 수직 하중의 구간 최댓값 중앙값은 체중의 {last['median_peak_bw']:.2f}배다."]
    toe=load(folder/'toe.json')['stats_mm']['UP'] if (folder/'toe.json').is_file() else None
    if toe:
        lines+=['','### 상행 발끝 여유', '',
                '통과 판정 틱의 지지발을 대상으로 앞쪽 두 구의 중심이 각각 모서리 x를 처음 넘을 때 구의 하단과 단 윗면의 높이 차를 보간했다. 두 값 중 작은 쪽이다. 두 구가 다 지나지 못한 경우는 표본에서 제외했다. 관측된 통과 표본에 한정되므로 실패 전부를 설명하지 않는다.', '',
                '| 단 | 표본 | 중앙값 mm | 10 mm 미만 |','|---|---:|---:|---:|']
        for k,v in enumerate(toe,1):
            lines.append(f'| {k} | {v["n"]} | {fmt(v["median"])} | {v["below_10mm"]} |')
    costs=load(folder/'costs.json') if (folder/'costs.json').is_file() else None
    if costs:
        lines+=['','### 로컬 궤적에 학습 비용식을 적용한 결과','',
                '시행당 평균이다. 실제 훈련 로그와 구분한다. 각도 비용은 보호 종료를 일으킨 틱을 제외하고 속도 비용은 포함한다. 29축별 내역은 동명의 집계 JSON에 있다.',
                '', '| 방향 | 일반 관절 여유 | 무릎 음각 | 무릎 여유 | 각속도 | 다리 접촉 | 모서리 | 미끄러짐 |',
                '|---|---:|---:|---:|---:|---:|---:|---:|']
        for di,label in [('UP','상행'),('DOWN','하행')]:
            a=costs[di]
            text=' | '.join(fmt(a['means'][k]) for k in ['general','negative','margin','velocity','leg','edge','slide'])
            lines.append(f'| {label} | {text} |')
        for di,label in [('UP','상행'),('DOWN','하행')]:
            a=costs[di]
            if a['unsafe_pairs']:
                lines+=['',f"{label}에서 안전 완주와 위반 동반 완주를 비교한 {a['unsafe_pairs']:,}쌍 중 위반 동반 완주의 추정 보상이 더 높은 경우는 {a['unsafe_higher']:,}쌍이다. 각 시행은 여러 쌍에 쓰였다."]
    prev=prior.get(u-50)
    if prev:
        changes=[ev[k]['counts'][i]-prev[k]['counts'][i] for k in ('UP','DOWN') for i in (1,2)]
        lines+=['',f'직전 경계 대비 상행 일반 {changes[0]:+d}%p, 안전 {changes[1]:+d}%p, 하행 일반 {changes[2]:+d}%p, 안전 {changes[3]:+d}%p다.']
    if prior:
        best=max(prior,key=lambda k:(min(prior[k][d]['counts'][2] for d in ev),sum(prior[k][d]['counts'][2] for d in ev)))
        lines+=['',f'앞선 비교 가능 경계 중 양방향 안전율의 최솟값이 가장 높은 정책은 U{best}이다. 동률이면 두 방향 합으로 비교했다. 이 정책의 상행 안전율은 {prior[best]["UP"]["counts"][2]}%, 하행은 {prior[best]["DOWN"]["counts"][2]}%다.']
    else:
        lines+=['','현재 대조가 끝난 앞선 50회 경계가 없다. 다른 실행의 집계는 별도로 비교한다.']
    lines+=['','## 학습 중 집계','',
        '| 구간 | 일반 완주율 | 상행 완주/종료 | 하행 완주/종료 | 1,000틱당 관절각 위반 | 420결정당 환경 평균 보상 |',
        '|---|---:|---:|---:|---:|---:|']
    for b in (before,now):
        if b is None:
            continue
        up,down=(b['by_direction'][di] for di in ('up','down'))
        lines.append(f'| U{b["start"]}–{b["end"]} | {b["completion_pct"]:.2f}% | {up[1]}/{up[0]} | {down[1]}/{down[0]} | {b["violations_per_1000"]:.3f} | {b["means"]["reward_per_lane_window"]:.4f} |')
    lines+=['', '훈련 중 종료된 에피소드를 합산했다. 학습의 안전 완주율은 에피소드별 원시 시계열이 없어 산출할 수 없다.',
            '', '| 평균 지표 | 직전 50회 | 현재 50회 |','|---|---:|---:|']
    for k,v in m.items():
        lines.append(f'| {k} | {fmt(before["means"].get(k) if before else None)} | {fmt(v)} |')
    lines+=['',f'Adam의 log_std 갱신 단계는 {ck["step"]:,}이고 29축 중 1차 모멘트가 음수인 축은 {ck["negative_moments"]}개다. 이 값은 단독으로 퇴화의 인과관계를 입증하지 않는다.',
            '', '### 보상 분해','', '환경 하나의 420결정 구간 평균이다. 마지막 세 행은 관절각 항의 구성요소다.',
            '', '| 항목 | 직전 | 현재 | 변화 |','|---|---:|---:|---:|']
    for group in ('reward_sums','joint_cost_components'):
        for k,v in now[group].items():
            old=before[group].get(k) if before else None
            delta='해당 없음' if old is None else f'{v-old:+.5f}'
            lines.append(f'| {k} | {fmt(old)} | {v:.5f} | {delta} |')
    for di,label in [('UP','상행'),('DOWN','하행')]:
        a=ev[di]
        lines+=['',f'## {label} 상세','',
            f'명령 중 시행별 평균 전진 속도의 평균은 {fmt(a["mean_vx"])} m/s다. 평지 구간 평균은 {fmt(a["mean_flat_vx"])} m/s다. 힘으로 가중한 접촉점 수평 속도의 시행 평균은 {fmt(a["mean_slip"])}이다. 기록 단위는 m/s다.',
            f'두 발 모두 하중이 없는 최장 구간은 {fmt(a["max_air_ms"])} ms다. 이 값만으로 자유낙하를 판정할 수 없다. 무릎 음각은 {a["knee_negative"]}건이다.',
            '', '첫발 및 시작 거리별로 시행 수, 일반 완주, 안전 완주를 차례로 적었다.',
            '', '| 조건 | 시행 | 일반 | 안전 |','|---|---:|---:|---:|']
        for k,v in list(zip(['왼발','오른발','동시','첫 단 미통과'],[a['first'][j] for j in ('L','R','B','')]))+list(zip(['40–50 cm 미만','50–60 cm 미만','60–70 cm'],a['distances'])):
            lines.append(f'| {k} | {v[0]} | {v[1]} | {v[2]} |')
        lines+=['','### 제한 초과','', '0건인 축은 생략했다. 각도는 rad, 속도는 rad/s, 토크는 N·m이다. 원시 목표는 EDU 범위로 제한하기 전 50 Hz 명령이며 실제 상태와 구분한다.',
                '', '| 기준 | 관절 | 시행 | 표본 | 최대 초과 | 최장 ms |','|---|---|---:|---:|---:|---:|']
        for kind,joints in a['axis'].items():
            for j,(episodes,n,peak,ms) in sorted(joints.items()):
                lines.append(f'| {kind} | {j} | {episodes} | {n} | {peak:.6g} | {ms:g} |')
        lines+=['','### 비발 접촉','',f'다리 단위 재감지 이벤트는 {a["leg_events"]}회다. 아래 링크별 이벤트는 각각 비접촉 100 ms 후 다시 센 값이다. 같은 다리의 두 링크가 함께 닿을 수 있다.',
                '', '| 링크 | 시행 | 이벤트 | 접촉 틱 | 최대 N | 최초 접촉면별 시행 |','|---|---:|---:|---:|---:|---|']
        for key,v in sorted(a['contacts'].items()):
            surfaces=', '.join(f'{k} {n}' for k,n in sorted(v['surfaces'].items()))
            lines.append(f'| {key} | {v["episodes"]} | {v["events"]} | {v["ticks"]} | {v["peak_n"]:.1f} | {surfaces} |')
    lines+=['','## 해석과 다음 50회','',
        f'학습 일반 완주율은 직전 대비 {now["completion_pct"]-before["completion_pct"]:+.2f}%p 변했다. 상행 안전 완주를 막은 주요 지표는 아래와 같다.' if before else '동일 계보의 선행 50회 원자료가 없는 첫 구간은 직전 대비 변화를 계산하지 않았다.']
    for key,values in [('비발 접촉',{k:v['episodes'] for k,v in ev['UP']['contacts'].items()}),
                       ('URDF 위반',{k:v[0] for k,v in ev['UP']['axis']['urdf'].items()})]:
        if values:
            k=max(values,key=values.get)
            lines.append(f'- {key} 최다 항목은 {k}이며 {values[k]}건이다.')
    lines+=['',('4단 이후 연속 착지 일반화가 부족하다는 가설을 하행 5→6단과 오른발 지지로 점검한다.' if gpu=='0' else
              '정책 이탈과 탐색 증가가 함께 작용한다는 가설을 평균 정책과 표준편차의 교차 시험으로 확인한다. 하행 9단 접촉과 상행 허리 피치도 추적한다.'),
              '운영 학습은 변경하지 않았다. 발별 연속 지지 검산은 평가에만 적용했다. 원격 정책 개선 효과는 아직 확인되지 않았다.',
              '', '## 검증 기록','',f'- 체크포인트 SHA-256은 `{ck["sha256"]}`이다.',
              f'- ONNX 종단 최대 절대 오차는 {ck["parity"]["end_to_end_max_abs_diff"]:.7g}이다.',
              f'- 검산한 물리 틱은 {sum(x["ticks"] for x in ev.values()):,}개다.',
              '- GitHub dev에는 이 보고서와 집계만 싣고 원자료는 Drive로 분리한다.',
              '- Drive 원자료는 '+('파일명, 상위 폴더, 크기를 대조했다.' if archived else '업로드 검증 중이다. 로컬 원본을 보존한다.')]
    if archived and (folder/'sha_checked').is_file():
        lines[-1]='- Drive 원자료의 파일명, 상위 폴더, 크기와 SHA-256을 대조했다. 분할 파일은 원본 TAR의 해당 구간과도 일치했다.'
    (output/(folder.name+'.md')).write_text('\n'.join(lines)+'\n')
    data=dict(training=now,evaluation=ev,checkpoint=ck,ascent_clearance_mm=toe,local_cost_model=costs)
    for key in ('support_geometry','last_tread'):
        if (folder/(key+'.json')).is_file():
            data[key]=load(folder/(key+'.json'))['aggregate']
    (output/(folder.name+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    return ev


def require_panel(ev):
    if set(ev)!={'UP','DOWN'} or any(v['counts'][0]!=100 for v in ev.values()):
        raise ValueError('incomplete evaluation')


def render(root,out,ancestors=None):
    out.mkdir(exist_ok=True,parents=True)
    required=('summary.json','training.json','verified.json','checkpoint.json','costs.json','toe.json')
    for gpu in (0,1):
        prior={}
        folders=list(root.glob(f'gpu{gpu}_u*'))
        if ancestors is not None:
            folders += [d for d in ancestors.glob(f'gpu{gpu}_u*') if (d/'ready').is_file()]
        for d in sorted(folders,key=lambda d:int(d.name.split('_u')[1])):
            # The newest run gets its ready marker only after reporting and packaging.
            if not all((d/f).is_file() and (d/f).stat().st_size for f in required):
                continue
            if not load(d/'verified.json').get('verified'):
                raise ValueError('missing tick proof')
            u=int(d.name.split('_u')[1])
            if u in prior:
                raise ValueError('duplicate boundary')
            prior[u]=card(d,out,prior,(d/'drive_checked').is_file())


if __name__=='__main__':
    render(*map(Path,sys.argv[1:]))
