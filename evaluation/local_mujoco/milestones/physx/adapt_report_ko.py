"""Render one verified local milestone in Korean. Arguments are index, JSON remarks, and source status."""
from pathlib import Path
import sys,json
n=int(sys.argv[1])
d=Path('reports')/f'gpu1_f200b_{n}.json'
x=json.loads(d.read_text())
fixed=x['weights']['fixed']
train=x['training']
before=x['previous_training']
s=x['scale']
p=x['actor_inputs']
out=[]
def line(t=''):
    out.append(t)
def label(side):
    return {'up':'상행','down':'하행'}[side.lower()]
def stat(i):
    return ' / '.join(str(v) for v in i)
def rate(a):
    return f"{a['completed']}/{a['episodes']} ({100*a['rate']:.2f}%)"
def pct(a,b):
    return f'{100*(a-b):+.2f}%p'
def training():
    line('## 로컬 학습 중 집계')
    line()
    line('|방향|직전 50회 일반 완주|이번 50회 일반 완주|변화|처음 10회|마지막 10회|전도|이탈|')
    line('|---|---:|---:|---:|---:|---:|---:|---:|')
    for side,v in train['directions'].items():
        old=before['directions'][side] if before else None
        a,b=[rate(x[t]['directions'][side])for t in ('first_ten','last_ten')]
        prior=rate(old) if old else '학습 시작'
        diff=pct(v['rate'],old['rate']) if old else '–'
        line(f"|{label(side)}|{prior}|{rate(v)}|{diff}|{a}|{b}|{v['failures'].get('fall',0)}|{v['failures'].get('course_exit',0)}|")
    line()
    line('탐색이 켜져 있고 에피소드는 갱신 경계를 넘어 이어진다. 안전 완주율은 0.50m/s 고정 가중치 자료에서 별도로 계산한다.')
    line()
    for side,v in train['directions'].items():
        line(f"- {label(side)} 종료 {v['episodes']:,}개 중 1~10단 순차 통과 건수는 {stat(v['tread_pass'])}였다.")
    m=train['mean']
    line()
    line(f"총 {train['transitions']:,}개 결정과 {train['physics_ticks']:,}개 물리 샘플을 처리했다. 갱신당 {m['seconds']:.2f}초, 초당 {m['transitions_per_second']:.1f}개 결정이다. Actor 손실 평균 {m['policy_loss']:.6f}, Critic 손실 {m['value_loss']:.5f}, 설명분산 {m['explained_variance']:.4f}, 엔트로피 {m['entropy']:.3f}, 클리핑 비율 {100*m['ratio_clip_fraction']:.4f}%였다.")
    line()
    line(f"직전 정책 대비 전체 데이터 KL은 평균 {m['post_update_exact_kl']:.6f}, 최대 {train['max_kl']:.6f}였다. 공개 가중치 기준 KL은 평균 {m['anchor_kl']:.3f}다. Actor와 Critic의 평균 학습률은 각각 {m['learning_rate']:.3g}, {m['critic_lr']:.3g}이다. 로그확률 재생 최대 차이는 {train['max_likelihood_error']:.7f}다.")
    line()
    line(f"탐색 표준편차는 {train['std_before']:.6f}에서 {train['std_after']:.6f}로 변했다. {train['std_increased']}/50회 증가했다. 29축 Adam 상태로 역산한 log_std 기울기 평균에서 정책 항은 {s['policy']:+.6f}, 엔트로피 항은 −0.006이었다. 이 분해는 현재 수집한 행동을 고정한다. 계수를 바꿨을 때의 성능을 예측하는 값으로 해석할 수 없다.")
    line()
    a,b=train['leg_events']
    line(f"왼쪽·오른쪽 다리 이벤트는 {a:,}건과 {b:,}건이며 합계 감점은 {-.5*(a+b):,.1f}다. 다리별 20틱 이탈 후 재감점하고 계수는 −0.5다.")
    line()
    line('|보상 항목|이번 합계|직전 50회 대비 차이|')
    line('|---|---:|---:|')
    for name,value in train['reward_sums'].items():
        change=f"{value-before['reward_sums'][name]:+,.2f}" if before else '–'
        line(f'|{name}|{value:,.2f}|{change}|')
    line()

def fixed_eval():
    line('## 고정 가중치 · MuJoCo 0.50m/s')
    line()
    line('|방향|일반 완주|안전 완주|추가 검산 통과|직전 추가 검산|새로 통과|통과 후 실패|')
    line('|---|---:|---:|---:|---:|---:|---:|')
    for side,v in fixed.items():
        c=x['paired'][side]['confirmed']
        a,b,f=v['counts']
        assert a==100
        line(f"|{label(side)}|{b}/100|{f}/100|{c['gained']+c['both']}/100|{c['lost']+c['both']}/100|{c['gained']}|{c['lost']}|")
    line()
    line('안전 완주는 10단 순차 지지, 각 단 동일 발 체중 35% 이상 40ms 연속 하중, 관절·토크·속도 한계, 비발 접촉·이탈·전도 금지, 도착 후 양발 지지와 직립 전진 1m를 모두 검사한다. 추가 검산은 접촉점이 계단 윗면 안에 있는지, 착지면에서 두 발이 지지하는지, 다른 링크가 닿지 않았는지를 다시 확인한다. 연속 합격 판정에는 두 검사를 모두 통과한 건수만 쓴다.')
    line()
    line('|방향|1단|2단|3단|4단|5단|6단|7단|8단|9단|10단|')
    line('|---|'+'---:|'*10)
    for side,v in fixed.items():
        line('|'+label(side)+'|'+'|'.join(str(t) for t in v['treads'])+'|')
    line()
    line('각 방향 100회 중 순차 지지가 끝난 횟수다. 초기 거리는 0.40~0.70m, 좌우 위치는 ±0.10m, 초기 yaw는 0이다. 출발 평지 1m, 높이 18cm·디딤 깊이 29cm·폭 1.3m의 계단 10단, 도착 평지 2.5m를 사용했다.')
    line()
    for side,v in fixed.items():
        g=x['quality'][side]
        events=sum(t['events'] for t in v['contacts'].values())
        line(f"### {label(side)}")
        line()
        line(f"완주 {v['counts'][1]}건, 전도 {v['outcomes'].get('fall',0)}건, 이탈 {v['outcomes'].get('exit',0)}건, 보호 정지 {v['outcomes'].get('guard',0)}건이다. 비발 접촉 사건은 링크별 합계 {events}건이다.")
        if g['confirmed']:
            line()
            line(f"추가 검산 통과군의 도착 이후 최소 전진 거리는 {g['min_post_arrival_m']:.5f}m, 최소 수직 지지력은 체중의 {100*g['min_vertical_load_bw']:.2f}%다.")
        line()
        if v['contacts']:
            line('|링크|접촉한 시행|사건|물리 틱|최대 힘 N|')
            line('|---|---:|---:|---:|---:|')
            for k,i in v['contacts'].items():
                line(f"|{k}|{i['episodes']}|{i['events']}|{i['ticks']}|{i['peak_n']:.2f}|")
            line()
        line('|한계|관절|초과한 시행|초과 틱|최대 초과량|최장 연속 ms|')
        line('|---|---|---:|---:|---:|---:|')
        for key,title in [('urdf','URDF'),('edu','EDU'),('velocity','속도'),('torque','토크')]:
            if not v['axis'][key]:
                line(f'|{title}|없음|0|0|0|0|')
            for k,(e,t,m,h) in v['axis'][key].items():
                line(f'|{title}|{k}|{e}|{t}|{m:.6f}|{h:.1f}|')
        line()
    line('각도는 rad, 속도는 rad/s, 토크는 N·m 기준이다. 표에 없는 관절의 초과 횟수는 0이다. 방향별 원인과 관절 표는 한 시행에 여러 항목이 중복될 수 있다.')
    line()

def sensor_summary():
    v=json.loads(Path(f'reports/gpu1_f200b_{n}_drift.json').read_text())
    assert v['checkpoint']==p['checkpoint'] and v['old_logp_error']<.0003
    line('## 같은 센서 입력에서의 누적 변화')
    line()
    line('새 학습에 쓰지 않은 두 시드의 고정 관측 4,704개를 사용했다. 학습 시작 시점 B0과 비교했다. [모듈 분리 방법](gpu1_f200b_50_drift.md)과 관측은 같다. 아래 KL은 같은 입력에서 B0 행동 분포를 지금의 분포와 비교한 값이다.')
    line()
    line('|입력|평균 목표각 변화 RMS, mrad|Actor 기여 RMS|깊이 인코더 기여 RMS|누적 KL|분산 기여 KL|목표 제한 예상률|')
    line('|---|---:|---:|---:|---:|---:|---:|')
    for key,k in [('up','상행'),('down','하행'),('stand','대기')]:
        z=v[key]
        rate=z['clamp_expectation']['new_mean_new_std']['any_pct']
        line(f"|{k}|{z['rms_mrad']:.3f}|{z['head_mrad']:.3f}|{z['encoder_mrad']:.3f}|{z['kl']:.4f}|{z['width_kl']:.4f}|{rate:.2f}%|")
    line()
    line('목표 제한 예상률은 현재 탐색 분포에서 한 축이라도 EDU 위치 범위를 벗어난 명령을 낼 확률이다. 실제 관절의 한계 초과는 물리 틱에서 별도로 계산한다. 같은 관측에서 계산한 증분만으로 이후 넘어짐이나 미끄러짐의 원인을 확정할 수 없다.')
    line()

def physical_control():
    key=f'gpu1_f200b_{n}'
    def output(kind):
        return json.loads(Path('reports',key+'_'+kind+'.json').read_text())
    load,phase,anchor=output('load'),output('phase'),output('alignment')[str(n)]
    line('## 관절 제어와 전달 여유')
    line()
    line(f'[29축 제어 검산]({key}_load.json)과 [명령 시점 분석]({key}_phase.json)은 이동 명령이 활성화된 구간을 다룬다. 각 5ms 구간 시작의 각도·속도와 유지한 목표로 계산한 PD 요구량을 원래 한도로 제한하면 기록된 각 축의 실제 적용 토크와 0.00002N·m 안에서 일치한다. 아래의 포화는 제한 전 요구량이 한도 위인 경우다. 적용 토크 초과 여부는 고정 가중치 평가에서 전 구간에 걸쳐 별도로 검사했다.')
    line()
    line('|방향|이동 명령 중 물리 틱|포화 발생 시행|추가 검산 통과 중 포화 없는 시행|평균 양의 관절 일 J|평균 흡수한 일의 크기 J|')
    line('|---|---:|---:|---:|---:|---:|')
    for di in ('UP','DOWN'):
        data=load[di]
        row=phase[di]
        f=phase[di+'_confirmed']
        assert row['episodes']==100 and f['episodes']==x['quality'][di]['confirmed']
        ticks={v['ticks'] for v in data['joints'].values()}
        assert len(ticks)==1
        assert all(v['active_count']==row['axes'].get('demand_'+name,{}).get('episodes',0) for name,v in data['joints'].items())
        ok=str(f['no_saturation'])+'/'+str(f['episodes']) if f['episodes'] else '통과 없음'
        line(f"|{label(di)}|{ticks.pop():,}|{100-row['no_saturation']}|{ok}|{data['positive_j_mean']:.2f}|{data['absorbed_j_mean']:.2f}|")
    line()
    line('관절 일은 적용 토크와 한 틱의 관절 변위의 곱을 부호별로 더해 시행 수로 나눴다. 종료 시점에 따라 이동 시간이 다르며 전력 소모나 발열을 측정한 값은 아니다.')
    line()
    for di in ('UP','DOWN'):
        axes=[(k,v)for k,v in phase[di]['axes'].items() if k.startswith('demand_')]
        if not axes:
            continue
        k,v=max(axes,key=lambda kv:kv[1]['episodes'])
        line(f"- {label(di)}에서 포화가 가장 많았던 축은 {k[7:]}이다. {v['episodes']}건 중 {v['at_issue']}건은 새 명령을 적용하는 첫 틱에 시작했다. 첫 연속 포화 시간 중앙값은 {v['pulse_ms']:g}ms였다. 최대 요구량은 한도의 {v['peak_max']:.3f}배였다.")
    line()
    line(f"[공개 정책 방향과 비교]({key}_alignment.json)에서 보행 관측에 대한 B0 이후 평균 행동 변화와 공개 가중치 쪽으로 이동하는 방향의 코사인은 상행 {anchor['up']['anchor']['cosine']:+.3f}, 하행 {anchor['down']['anchor']['cosine']:+.3f}이었다. 고정한 관측에서의 방향 일치도를 측정했다. 이 값으로 개별 손실 항의 인과효과까지 확정하지 않는다.")
    line()

def report(notes,status):
    cur=x['history'][-1]
    best=x['best_before']
    line(f'# GPU 1 계통 · 별도 로컬 PPO B{n}')
    line()
    line(f"**0.50m/s 상행과 하행**  일반 완주는 {stat(cur['ordinary'])}%, 안전 완주는 {stat(cur['safe'])}%, 접촉 위치까지 재검산한 비율은 {stat(cur['confirmed'])}%였다. 같은 B{n} 가중치로 각 방향 100회씩 평가했다. 두 방향이 함께 80% 이상인 연속 구간은 {x['qualifying_run']}회다.")
    line()
    line('## 학습 상태와 변경 범위')
    line()
    line(status)
    line()
    line(f"로컬 B번호는 U346의 Actor·Depth Encoder, Critic, 탐색 분산, Adam을 복원한 뒤 추가한 PPO 갱신 횟수다. 이번 구간은 B{n-49}~B{n}이다. 기준점 B0은 같은 U346과 이전의 F200 보정 계수를 결합한 모델이다. 기존 최고점은 두 방향 중 낮은 추가 검산 통과율로 골랐다. B{best['B']}에서 {stat(best['confirmed'])}%였다.")
    line()
    line('원격 GPU 1에서 확인한 수집기와 보상으로 56개 레인을 학습한다. 상하행 각 28개, 갱신당 420결정, 진입 자세·마찰·지연 무작위화, 0.45~0.55m/s 명령이다. 물리·PD 200Hz, 정책·깊이 50Hz, 깊이 지연 20ms를 사용한다. 원격과 다른 부분은 레인 수, 기하 기반 스테레오 렌더링, 관절각 관측의 균일 오차 ±0.01rad, 제어 관측만 사용하는 고정 F200 보정이다. 보정한 평균에서 행동을 추출하고 같은 평균으로 PPO 우도를 다시 계산한다. 공개 정책 기준점은 고정했고 관절 한계와 보상은 유지했다.')
    line()
    line('## 관찰과 판단')
    line()
    for s in notes:
        line(s)
        line()
    fixed_eval()
    training()
    if n>=100:
        sensor_summary()
    if n>=150:
        physical_control()
    line('## 검증과 저장')
    line()
    v=x['weights']['verified']
    line(f"물리 {v['physics_ticks']:,}틱, 행동 {v['control_ticks']:,}개, 지형 접촉 {v['terrain_contact_rows']:,}행을 검산했다. 배포 그래프에 들어갔던 {p['probe_count']:,}개 관측에 원본 Actor와 보정을 다시 적용한 최대 출력 차이는 {p['full']:.8f}였다. 고정 보정 그래프와 원본 보정 함수의 최대 차이는 {p['feedback']:.8f}였다.")
    line()
    line(f"가중치 SHA-256은 `{p['checkpoint']}`이다. 개별 시행은 [집계 JSON](gpu1_f200b_{n}.json)에서 제외했다. 학습 구간의 중간 가중치와 Adam, 매 갱신 JSON은 GPU 1 Drive의 5회 묶음에 저장한다. 고정 평가 원자료와 제어 입력은 `gpu1_f200b_{n}_fixed` 파일 묶음에 보관한다.")
    line()
    line('UPLOAD_PROOF')
    line()
    line('실제 로봇의 센서 오차 분포와 동작 기록은 확보되지 않았다. 모든 수치는 로컬 시뮬레이션과 학습 로그에 한정한다.')
    line()
    print(chr(10).join(out).rstrip())
report(json.loads(sys.argv[2]),sys.argv[3])
