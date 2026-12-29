"""Create aggregate tables for the Korean report from compare_stair_runs.py output."""
import json
import sys
from pathlib import Path
from math import degrees

data=json.loads(Path(sys.argv[1]).read_text())
runs=list(data['runs'].values())
labels=['서버 0','서버 1','로컬']
h,t=data['hardware'].values()
keys=[k for k,a in h.items() if type(a)==list and len(a)==29]
assert all(h[k]==t[k] for k in keys) and sorted(h['actor_indices'])==list(range(29))


def table(header,rows,*,last=False):
    print('| '+' | '.join(header)+' |')
    print('|'+'|'.join(['---']+['---:']*(len(header)-1))+'|')
    for row in rows:
        assert len(row)==len(header)
        print('| '+' | '.join(map(str,row))+' |')
    if not last:
        print()


def bounds(a,b):
    return f'{a:.4f}~{b:.4f}'


def name(k):
    return k.removesuffix('_joint').replace('left_', 'L_').replace('right_', 'R_')


print('# 세 학습 실행의 수치 검산표\n')
print('서버 0은 U847~896과 U897~946, 서버 1은 U1448~1497과 U1498~1547, 로컬은 B6601~6650과 B6651~6700을 비교한다. 앞 구간과 뒤 구간은 서로 겹치지 않는다. 종료 에피소드 기준 일반 완주율과 고정 정책 안전 검증을 구분했다.\n')
print('## 학습 중 도착과 종료 원인\n')
for label,v in zip(labels,runs):
    print('### '+label+'\n')
    rows=[]
    for k,x in v['current']['groups'].items():
        y=v['before']['groups'][k]
        a=x['failures']
        rows.append([k,x['episodes'],' · '.join(f'{z:.1f}' for z in x['of_all_pct'][:-2]),
            x['arrivals'],x['completions'],f"{y['of_all_pct'][-1]:.2f}→{x['of_all_pct'][-1]:.2f}",
            *[a.get(s,0) for s in ('course_exit','fall','hardware_limit_exceeded','body_collision','deadline')]])
    table(['방향','종료','1단부터 순차 지지율 %','도착','완주','직전→현재 %','이탈','전도','보호','몸체 충돌 종료','시간 초과'],rows)

print('## PPO와 처리량\n')
print('각 셀은 직전→현재다. 평균 속도는 전진 명령이 있는 결정 수로 가중했다. 각도 위반은 여러 관절이 한 틱에 동시에 초과할 수 있어서 개별 에피소드 확률로 해석하지 않는다.\n')
def fmt(z):
    return f'{z:.6g}' if type(z)==float else str(z)
def change(v,sel):
    return '→'.join(fmt(sel(v[w])) for w in ('before','current'))
def totals(what,sel):
    return [[k]+[change(v,lambda x:sel(x)[k]) for v in runs]for k in what]

rows=totals(runs[0]['current']['means'],lambda x:x['means'])
for k in ('transitions','max_kl','axis_ticks_per_1000','max_ledger_error','legs'):
    rows.append([k]+[change(v,lambda x:x[k])for v in runs])
rows+=totals(runs[0]['current']['speed'],lambda x:x['speed'])
rows+=totals(runs[0]['current']['critic_vs_gae'],lambda x:x['critic_vs_gae'])
rows += [['guard_'+k]+[change(v,lambda x:x['guards'][k])for v in runs]
         for k in runs[0]['current']['guards']]
table(['지표']+labels,rows)
print('## 보상 및 비용의 실제 합계\n')
print('한 환경에서 420번 결정하는 동안 받은 평균 합계다. 종료한 에피소드의 평균과 다르다. 두 방향이 합산돼 있다. 마지막 세 줄은 joint_pos_limits의 구성 항목이다. 다리 접촉은 매 물리 틱이 아니라 왼쪽·오른쪽 다리마다 비접촉 0.1초가 지난 후 다시 발생한 사건으로 센다.\n')
table(['항목']+labels,totals(runs[0]['current']['reward'],lambda x:x['reward'])+
      totals(runs[0]['current']['joint_cost'],lambda x:x['joint_cost']))
print('## 29개 관절의 적용 설정\n')
print('PhysX 순서와 Actor 순번은 0부터 센다. 좌표계 부호는 Actor에서 PhysX 방향이다. 기본각과 범위, 행동 배율은 rad, 최대 속도는 rad/s, 토크는 N·m다. Kp는 N·m/rad, Kd는 N·m·s/rad다. GPU 0은 기본값에서 게인을 무작위화한다. 이 표는 명령과 시뮬레이션에 적용된 한계이며 실기 허용 오차를 제안하지 않는다.\n')
rows=[]
for j,n in enumerate(h['order_physx']):
    rows.append([j,name(n),h['actor_indices'][j],int(h['actor_to_physx_sign'][j]),bounds(*h['position_trip_urdf_bounds_rad'][j]),
        bounds(h['position_lower_rad'][j],h['position_upper_rad'][j]),*[f'{h[k][j]:.5g}' for k in
        ('q_default_rad','action_scale_rad','max_speed_rad_s','max_motor_torque_nm','kp_nm_per_rad','kd_nm_per_rad_s')]])
table(['물리','관절','Actor','부호','URDF','EDU','기본각','배율','속도','토크','Kp','Kd'],rows)
print('## 관절별 위반 및 탐색 표준편차\n')
print('현재 50회에 관측한 URDF 각도 초과 관절 틱 수 / 최대 초과량(도) / 로그상 최장 연속 초과(ms)다. 500 Hz와 200 Hz는 노출 횟수가 다르다. 표준편차는 마지막 체크포인트의 log_std를 지수 변환하고 관절 순서를 맞춘 값이다.\n')
rows=[]
for j,n in enumerate(h['order_physx']):
    values=[]
    for v in runs:
        x=v['current']['joints'][n]
        values.append(f"{x['ticks']} / {degrees(x['peak_rad']):.3f} / {x['streak_ms']:.0f}")
    rows.append([name(n),*values,*[f"{v['actor_order_std'][h['actor_indices'][j]]:.4f}"for v in runs]])
table(['관절',*labels,*[l+' σ' for l in labels]],rows)
print('## 학습 가중치 및 복원\n')
print('공개 ONNX를 읽은 기준 텐서와의 상대 L2 거리다. 각 모듈의 전체 텐서 차이 노름을 공개 텐서 노름으로 나눴다. 보정기 자체와 출력 이력의 영향은 포함하지 않는다. 값의 크기는 보행 성능 순위가 아니다.\n')
rows=[]
for l,v in zip(labels,runs):
    r=v['restore']
    rows.append([l,*[f"{100*v['relative_to_release'][k]:.4f}%"for k in ['actor','encoder']],
      *[r['groups'][k]['step'] for k in ('actor_encoder','critic','log_std')],
      fmt(v['last_four_critic_norm']),fmt(max(k['max_abs']for k in r['groups'].values()))])
table(['실행','Actor','Encoder','Adam 정책','Adam Critic','Adam 표준편차','Critic 끝 4열 노름','복원 후 시험 갱신 최대 오차'],rows)
print('CPU에서 복사본에만 0 기울기 Adam 한 단계를 적용해 독립 계산과 대조했다. CUDA 난수의 실제 재개와 다음 환경 궤적의 동일성은 시험하지 않았다. [상세 집계](three_runs_20261229.json)에 전체 29축과 게인·관성·한계, 레이어별 텐서 형상·해시·노름, 학습 설정과 고정 시험 접촉 부위 및 초과량을 보존했다.\n')
print('## 고정 정책에서의 판정과 실패\n')
print('분모는 행마다 100이다. 일반 완주 안에서만 비발 접촉과 한계 초과를 집계했다. 두 항목은 중복 가능하다. 마지막 열은 각 단을 같은 발로 연속 지지한 누적 시행 수다.\n')
rows=[]
for k,v in data['fixed'].items():
    for di,q in v.items():
        a=q['complete']
        rows.append([k.removeprefix('gpu1_'),di,a['n'],a['safe'],q['confirmed'] if q['confirmed'] is not None else '미기록',
                     a['nonfoot'],a['actual_limits'],*[q['outcomes'].get(b,0)for b in ('guard','exit','fall')],
                     ' · '.join(map(str,q['treads']))])
table(['정책','방향','일반','기본 안전','추가 확인','비발','관절','보호','이탈','전도','지지 1~10단'],rows)
print('## 첫 지지 발과 출발 거리\n')
print('조건별 시도 / 일반 완주 / 추가 확인 통과 건수다. 미기록은 –로 표시한다. 첫 발은 1단에서 지지가 성립한 발이다. 최초 지지가 없으면 미성립이다. 거리 경계는 왼쪽 포함이며 70 cm도 포함한다.\n')
def cell(triple):
    return ' / '.join(str(x) if x is not None else '–' for x in triple)
rows=[]
for k,v in data['fixed'].items():
    for di,q in v.items():
        rows.append([k.removeprefix('gpu1_'),di,*[cell(q['confirmed_first'][f]) for f in ('L','R','B','')],
                    *map(cell,q['confirmed_distance'])])
table(['정책','방향','왼발','오른발','동시','미성립','40~50 cm','50~60 cm','60~70 cm'],rows)
print('## 지지와 이동의 교차 검산\n')
print('재확인은 일반 완주 중 같은 발 연속 지지와 도착 보행을 법선력으로 다시 확인한 수다. 누락 후 지지는 지지 순서가 끊긴 뒤 후속 단에서 하중 조건이 검출된 시행 수다. 경계 전도는 직전 지면 높이를 적용하면 해당 틱에 전도가 아닌 경우다. 무접촉은 출발과 종료를 포함한 전 구간에서 양발의 지형 접촉이 없는 최장 시간이다. 공중 동작의 종류는 구분하지 않는다. 미끄러짐은 접촉 법선력으로 가중한 수평 접촉점 속도다.\n')
rows=[]
for k,v in data['fixed'].items():
    for di,q in v.items():
        rows.append([k.removeprefix('gpu1_'),di,*[fmt(q[t]) if q[t] is not None else '–' for t in
             ('same_foot_and_landing','skip','edge_fall','max_air_ms','knee_negative','mean_vx','mean_flat_vx','mean_slip')]])
table(['정책','방향','재확인','누락 후 지지','경계 전도','무접촉 ms','무릎 음각','전진 m/s','평지 m/s','미끄러짐 m/s'],rows)
print('## 출발점을 짝지은 추가 검산 결과\n')
rows=[]
for k,d in data['paired'].items():
    for di,r in d.items():
        rows.append([k.replace('gpu1_','').replace(' to ',' → '),di,*[r.get(cat,0)for cat in
                     ('True to True','True to False','False to True','False to False')]])
table(['변경','방향','유지','잃음','새 통과','둘 다 실패'],rows,last=True)
