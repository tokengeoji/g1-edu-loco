<!-- Author: Codex (IIC) -->
# 10 · G1 계단 정책 환경 명세 · 서버 학습, 로컬 테스트, Unitree 공식 기준 (2026-12-17)

**학습 백업 확인 2026-12-17 20:20 KST** · [09번 평가 보고서](https://github.com/tokengeoji/g1-edu-loco/blob/dac4b0b5d19960c893cf78609c4fe81c638891de/evaluation/local_mujoco/results/2026-12-17-unitree-official/README.md) · [로컬 평가 자료](../evaluation/local_mujoco/README.md)

GPU 0은 17×33 단일 4단 기준선을 유지합니다. GPU 1은 GPU 0 U100에서 시작해 계단 3종을 섞고 관절 한계 보상과 관절 마찰·감쇠 무작위화를 추가했습니다. **24×28은 학습에 넣지 않고 일반화 평가에만 사용합니다.**

## 1. 서버 학습 환경

Isaac Lab과 PhysX에서 계단 정책을 PPO로 학습합니다. 계단 치수는 높이 × 디딤면 깊이(cm), U는 학습 업데이트 번호입니다. 서버 운영 조건은 15:40 KST 기록을 따르고 진행 상황과 실측값은 20:20 KST에 확인한 학습 백업을 따릅니다.

| 항목 | GPU 0 · 기준선 유지 | GPU 1 · 신규 혼합 학습 |
| --- | --- | --- |
| 실행 이름 | `g1-stair-17x33-gpu0` | `g1-stair-17x33-mix-gpu1-sim2real` |
| 최신 평가 백업 | U225 완료 · 180/288 · 서버 최고 정책 갱신 | 15:25 KST 시작 · U25 정규 평가 167/288 · 24×28 별도 평가 10/24 |
| 15:40 KST 당시 기록 | U200 완료, U225 진행 중 | U0 기준선 업로드, Update 1 체크포인트 자동 백업 확인 |
| 학습 계단 | 17×33 단일 4단, 상행·하행 | 17×33, 14×30, 19×29를 288레인에 배정 |
| 보상 | 기존 9항 | 기존 9항과 관절 한계 페널티 1항으로 총 10항 |
| 도메인 무작위화(DR) | 6종과 별도 관측 노이즈 | 기존 6종에 관절 마찰·감쇠를 추가해 7종, 관측 노이즈 유지 |

### 서버 평가 결과 · 20:20 KST 백업 확인

**서버 평가 백업에서 GPU 0 U225와 신규 GPU 1 U25를 확인했습니다.** GPU 0은 U200보다 3건 늘어 180/288건을 완주했습니다. 신규 GPU 1은 U0보다 5건 줄어 167/288건을 완주했고 안전 기준을 통과하지 못했습니다.

GPU 0은 17×33 단일 치수, 신규 GPU 1은 세 치수 혼합으로 평가했습니다. **같은 GPU 안에서 업데이트 전후를 비교**합니다. 이 집계는 09번의 로컬 8개 시나리오와 별개입니다.

| 실행 | 상행 | 하행 | 전체 완주 | 낙상 | 이탈 | 시간 초과 | 평균 보상 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GPU 0 U200 | 66/144 | 111/144 | 177/288 (61.46%) | 45 | 56 | 10 | 3.488 |
| GPU 0 U225 | 69/144 | 111/144 | 180/288 (62.50%) | 35 | 60 | 13 | 3.974 |
| GPU 1 U0 기준선 D | 60/144 | 112/144 | 172/288 (59.72%) | 60 | 54 | 2 | 2.571 |
| GPU 1 U4 조기 진단 | 68/144 | 108/144 | 176/288 (61.11%) | 56 | 54 | 2 | 2.647 |
| GPU 1 U25 정규 평가 | 59/144 | 108/144 | 167/288 (57.99%) | 61 | 58 | 2 | 2.233 |

- **GPU 0**은 U225에서 상행 완주가 3건 늘고 하행은 같았습니다. 평가 기록의 최고 정책이 U125에서 U225로 바뀌었습니다. U225의 상행은 47.92%, 하행은 77.08%로 양방향 80% 조건에 미달했습니다. [GPU 0의 정책 선정 규칙](https://github.com/tokengeoji/g1-edu-loco/blob/76a7c8fc0b772917400e1333384505e822b8e8e9/simulation/isaaclab/stair_sequential_train.py#L268-L286)
- **신규 GPU 1**은 U0에서 U4까지 4건 늘었으나 U25에서는 U4보다 9건 줄었습니다. 감소한 9건은 모두 상행입니다. U25의 낙상 61건도 전부 상행에서 발생했습니다. 정규 평가의 `passed`와 `best.safety_passed`는 모두 `false`입니다.

### 신규 GPU 1 · 치수와 방향별 완주

U0은 `baseline.json`의 조건 D를 사용했습니다. U0·U4·U25 모두 평가 식별자 `[31001, 0]`이며, 288레인 전체에서 마찰 0.2와 점성 감쇠 0.05를 고정했습니다. 학습 시의 무작위화 분포와 구분합니다.

| 계단 (cm) | U0 | U4 | U25 | U0 대비 U25 증감 (건) |
| --- | --- | --- | --- | --- |
| 17×33 상행 | 27/58 | 30/58 | 25/58 | -2 |
| 17×33 하행 | 41/58 | 40/58 | 39/58 | -2 |
| 14×30 상행 | 17/43 | 20/43 | 18/43 | +1 |
| 14×30 하행 | 36/43 | 35/43 | 33/43 | -3 |
| 19×29 상행 | 16/43 | 18/43 | 16/43 | 0 |
| 19×29 하행 | 35/43 | 33/43 | 36/43 | +1 |

**별도 24×28 일반화 평가**에서는 U0의 11/24에서 U25의 10/24로 줄었습니다. 상행은 두 번 모두 0/12, 하행은 11/12에서 10/12로 바뀌었습니다. 이 24레인은 위 288레인 집계에서 제외했습니다.

### 신규 GPU 1 · 혼합 평가의 관절 안전

| 지표 | U0 조건 D | U4 | U25 |
| --- | --- | --- | --- |
| 관절각 이탈 합계 / 물리 1,000틱 | 2.875 | 2.770 | 3.096 |
| 발목 피치 최대 초과폭 | 0.511° | 0.454° | 0.522° |
| 발목 피치 이탈 합계 (관절별 틱) | 1,452 | 1,258 | 1,329 |
| 무릎 0° 미만 틱 (왼쪽 / 오른쪽) | 731 / 201 | 655 / 239 | 782 / 358 |
| 최소 무릎 각도 (왼쪽 / 오른쪽) | −5.00° / −2.62° | −4.35° / −1.89° | −5.00° / −2.71° |
| 관절 한계로 강제 종료 (건) | 0 | 0 | 0 |

U25에서 관절 한계 강제 종료는 0건이었지만 좌우 무릎의 0° 미만 기록은 합계 1,140틱으로 U0보다 208틱 늘었습니다. 위 표는 같은 시점에 여러 관절이 이탈하면 각각 셉니다. 09번의 `limit_touch_ticks`는 같은 시점을 한 번만 셉니다.

**확인 범위** · GPU 0 U225 평가 파일은 17:16 KST, 신규 GPU 1 U25 정규·일반화 평가 파일은 20:18 KST에 백업됐습니다. GPU 0의 `best.pt`와 `latest.pt`는 SHA-256이 일치하며 내부 업데이트 번호가 225입니다. GPU 1의 U25 체크포인트와 두 평가의 Actor 해시도 일치했습니다. 백업 시각은 서버 프로세스의 실시간 상태를 나타내지 않습니다.

[서버 평가 집계 CSV](./experiments/2026-12-17-stair-training/server-evaluations.csv) · 단일 계단, 혼합 계단, 24×28 일반화 평가를 구별했습니다. 빈칸은 원본에 해당 지표가 없는 경우입니다.

### GPU 1 전환과 시작 가중치

기존 GPU 1의 **Stage 1(14×30)은 U225를 보존한 뒤 종료**했습니다. 09번의 GPU 1 U100·U200은 이 이전 학습의 결과입니다. 새 실행의 U0는 **GPU 0 U100**에서 시작했습니다. 이 가중치는 [09번의 5개 정책 비교](https://github.com/tokengeoji/g1-edu-loco/blob/dac4b0b5d19960c893cf78609c4fe81c638891de/evaluation/local_mujoco/results/2026-12-17-unitree-official/README.md)에서 로컬 Isaac 7/8, MuJoCo Unitree 기준 7/8을 기록해 MuJoCo 1위였습니다.

- GPU 0 U100의 복사본을 동결한 참조 정책(Anchor)으로 유지합니다.
- 시작 계획은 Critic 단독 학습 2~3회와 Actor 학습률 `2e-6`~`3.7e-6`였습니다. 체크포인트에서 U1·U2는 Critic만 학습했고, U3부터 Actor 가중치가 바뀐 것을 확인했습니다. 동결 Anchor는 U25까지 GPU 0 U100과 동일했습니다.
- 실제 Actor 학습률은 U3 `3e-6`, U4 `1.5e-6`, U25 `5.859375e-7`입니다. 기록된 상한은 `3.7e-6`이며 U4와 U25는 초기 계획의 하단보다 낮습니다.

### 신규 GPU 1의 계단 배정

| 계단 (cm) | 상행 | 하행 | 총 레인 | 목표 비중 | 실제 비중 |
| --- | --- | --- | --- | --- | --- |
| 17×33 | 58 | 58 | 116 | 40% | 40.28% |
| 14×30 | 43 | 43 | 86 | 30% | 29.86% |
| 19×29 | 43 | 43 | 86 | 30% | 29.86% |
| **합계** | **144** | **144** | **288** | **100%** | **100%** |

**24×28은 학습에서 제외**하고 미학습 치수에 대한 일반화 평가에만 사용합니다. 실제 비중은 각 치수의 레인 수를 288로 나눈 값입니다.

### 보상과 도메인 무작위화

**공통 9항**은 계단 진행(`step`), 목적지 도달(`destination`), 정지 유지(`standing`), 실패(`failure`), 시간(`time`), 미완료(`unfinished`), 모서리 침범(`edge_penetration`), 발 미끄러짐(`feet_slide`), 행동 변화율(`action_rate`)입니다. [GPU 0의 9항 정의](https://github.com/tokengeoji/g1-edu-loco/blob/76a7c8fc0b772917400e1333384505e822b8e8e9/simulation/isaaclab/stair_sequential.py#L14-L27)

**GPU 1의 10번째 항**인 `joint_pos_limits`는 매 물리 틱(500 Hz, 2 ms) 적분합니다. 관절 가동 범위의 90%를 소프트 한계로 두고 초과량에 −5.0을 적용합니다. 좌우 무릎이 0 rad 미만으로 과신전되면 해당 초과량에 −10.0을 추가합니다. 두 페널티를 한 항으로 집계하며 무릎 추가 페널티는 이 프로젝트의 설정입니다.

**공통 DR 6종**은 지면 마찰, 링크 질량, 질량중심(CoM), PD 게인 ±10%, 진입 자세, 횡방향 외력입니다. 관측 노이즈는 6종과 별도로 적용합니다. [GPU 0의 DR 정의](https://github.com/tokengeoji/g1-edu-loco/blob/76a7c8fc0b772917400e1333384505e822b8e8e9/simulation/isaaclab/stair_domain.py#L12-L20)

**GPU 1의 7번째 DR**은 `joint-friction-damping-v1`입니다. PhysX의 `set_dof_friction_properties`로 관절별 마찰과 점성 감쇠를 설정합니다.

| 비중 | 조건 | 정지·동마찰 | 점성 감쇠 |
| --- | --- | --- | --- |
| 20% | 기존 무마찰 | 0 | 0 |
| 20% | MuJoCo 기준점 | 0.2 | 0.05 |
| 60% | 범위 내 균등분포 | static과 dynamic 각각 U[0, 0.25] | viscous U[0, 0.08] |

여기서 0.2와 0.05는 MuJoCo 하체 관절 설정을 참고한 값입니다. 엔진 간 마찰 모델과 접촉 응답의 동등성은 별도 검증 대상입니다.

### 신규 GPU 1 검증 기록

| 확인 항목 | 결과 |
| --- | --- |
| 자동 검사 | CPU 53개, CUDA 4개 통과 |
| 물리 응답 | 12레인 검사 통과 |
| CPU ↔ GPU 동등성 | 35,423틱 통과, 오차 1.67e-16 |
| 체크포인트 | U0 기준선, U1~U4와 U25의 백업 확인. U25 정규·일반화 평가와 가중치 일치 |

동등성 검사는 CPU와 GPU 계산을 비교한 것입니다. 신규 GPU 1의 고정 8개 시나리오 완주율은 이 검증 수치와 구분합니다.

## 2. 로컬 테스트 환경

로컬 작업 경로는 `~/g1-local-eval`입니다. 두 엔진은 같은 고정 시나리오와 시드를 사용합니다. 정책은 물리 10틱마다 한 번 실행되며, 깊이 영상은 별도의 30 Hz 주기로 갱신됩니다.

| 항목 | 로컬 Isaac | 로컬 MuJoCo |
| --- | --- | --- |
| 버전과 엔진 | Isaac Sim 5.1.0 · Isaac Lab 2.3.0 · PhysX | MuJoCo 3.2.3 |
| 물리·PD / 정책 | 500 Hz / 50 Hz | 500 Hz / 50 Hz |
| 양안 깊이 | Warp 광선 투사, 30 Hz | 기하 기반 양안 깊이, 30 Hz |
| 모델 | G1 29축 USD, 관절 감시는 URDF 기준 | G1 29축 XML, 하체 `damping=0.05` · `frictionloss=0.2` 유지 |
| 관절 한계 | 순차 평가의 `hardware_trip` 적용 | `strict` · `aligned` · `official` 중 선택 |

[Isaac 양안 깊이 구현](https://github.com/tokengeoji/g1-edu-loco/blob/dac4b0b5d19960c893cf78609c4fe81c638891de/evaluation/local_mujoco/isaac_stereo.py#L1-L16) · [관절 한계 판정 코드](https://github.com/tokengeoji/g1-edu-loco/blob/76a7c8fc0b772917400e1333384505e822b8e8e9/simulation/isaaclab/stair_sequential.py#L243-L255) · [고정 시나리오 목록](https://github.com/tokengeoji/g1-edu-loco/blob/dac4b0b5d19960c893cf78609c4fe81c638891de/evaluation/local_mujoco/isaac_comparison.py#L10-L16) · [시드와 환경 설정](https://github.com/tokengeoji/g1-edu-loco/blob/dac4b0b5d19960c893cf78609c4fe81c638891de/evaluation/local_mujoco/eval_matrix.json)

### 고정 시나리오 8개

| 구분 | 계단 (cm) | 방향·조건 | 단수 | 시드 |
| --- | --- | --- | --- | --- |
| A | 17×33 | 중앙 상행 | 4 | 1001 |
| A | 17×33 | 중앙 하행 | 4 | 1006 |
| B | 14×30 | 상행 | 4 | 2001 |
| B | 19×29 | 상행 | 4 | 2004 |
| B | 24×28 | 상행 · 미학습 일반화 | 4 | 2007 |
| B | 14×30 | 상행과 하행 연속 | 8 | 2003 |
| C2 | 17×33 | 저마찰 하행 · 지면 마찰계수 0.5 | 4 | 4002 |
| C2 | 17×33 | 상행 · 깊이 영상 1프레임 지연(약 33.3 ms) | 4 | 4011 |

### MuJoCo의 세 가지 판정 방식

로컬 실행기 `./run_aligned.sh`에서 `--limit-mode`로 선택합니다. **기본값은 aligned**입니다. 아래는 추가 옵션으로 변경하기 전의 설정입니다. 09번의 5개 정책은 public_stair와 GPU 0·기존 GPU 1의 U100·U200입니다.

| 모드 | 관절 한계 초과 처리 | 무릎 하한(물리 / 목표) | 목표각 변화율 제한 / 속도 한계 구동 토크 차단 | 09번 완주 |
| --- | --- | --- | --- | --- |
| `strict` · 참고/보존 | 각도·속도·토크 중 하나라도 1틱 초과하면 종료 | 0° / 0° | 켬 / 켬 | 10/40 |
| `aligned` · 참고/보존 | 로컬 Isaac의 관절 종료 기준 적용 | −5° / 0° | 끔 / 끔 | 21/40 |
| `official` | 관절 초과는 기록하고 낙상·시간 제한·코스 이탈로 실패 판정 | −5° / −5° | 끔 / 끔 | 27/40 |

**Isaac과 aligned**는 관절각이 URDF 경계에서 0.05 rad보다 더 벗어나면 즉시 종료합니다. 그 이내의 초과도 같은 관절에서 150틱(300 ms) 연속 지속하면 종료합니다. 속도 또는 토크는 50틱(100 ms) 연속 초과가 기준입니다. 한계 안으로 복귀하면 해당 카운터를 초기화합니다.

**official**은 50 Hz마다 골반 기울기 0.8 rad 초과 또는 골반 월드 높이 0.2 m 미만을 낙상으로 판정합니다. 계단 코스 이탈과 시간 제한(단일 12초, 연속 24초)은 로컬 평가 규칙입니다. 원본 XML의 무릎 토크 한계 ±139 N·m를 유지하며 Isaac 대비 초과 통계에는 ±120 N·m를 씁니다.

**완주와 안전은 별도로 확인합니다.** 09번에서 로컬 Isaac과 MuJoCo official은 각각 27/40회 완주했지만 10개 조합에서 성공 여부가 달랐습니다. GPU 0 U100은 17×33 중앙 하행을 완주하면서 오른쪽 발목 피치 하한을 9.25° 초과했습니다. 전체 40회 중 무릎 0° 미만 진입은 10회, 최저각은 −7.06°였습니다. `would_trip_isaac_005`는 official 궤적에서 Isaac 통일 기준을 충족한 경우를 표시합니다. [09번 상세 비교표](https://github.com/tokengeoji/g1-edu-loco/blob/dac4b0b5d19960c893cf78609c4fe81c638891de/evaluation/local_mujoco/results/2026-12-17-unitree-official/README.md) · [40회 안전 지표](https://github.com/tokengeoji/g1-edu-loco/blob/dac4b0b5d19960c893cf78609c4fe81c638891de/evaluation/local_mujoco/results/2026-12-17-unitree-official/episodes.csv)

## 3. 유니트리 공식 환경 및 출처 대조표

공식 예제의 과제는 G1 29축 속도 추종입니다. 프로젝트에서는 해당 모델과 규칙 중 아래 항목을 계단 학습·평가에 적용했습니다.

| 공식 출처 | 원본에서 확인한 값 | 이 프로젝트에서 쓰는 곳 |
| --- | --- | --- |
| [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) · [G1 종료 조건](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py#L341-L346) | Isaac Lab의 `velocity_env_cfg.py`에서 `time_out`, `base_height` 0.2 m 미만, `bad_orientation` 0.8 rad 초과 | MuJoCo official의 자세·높이 판정. 시간과 코스 이탈 규칙은 계단 과제에 맞춤 |
| [관절 보상](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py#L255-L262) · [소프트 한계](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py#L25-L31) | `dof_pos_limits`가 `mdp.joint_pos_limits`를 호출하며 `weight=-5.0`. 소프트 한계 계수 0.9 | GPU 1의 10번째 보상에 반영. 무릎 0 rad 미만 −10.0과 500 Hz 적분은 프로젝트에서 지정 |
| [공식 시뮬레이션 주기](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py#L374-L380) | 물리 0.005초(200 Hz), decimation 4, 정책 50 Hz, 시간 제한 20초 | 로컬 계단 평가의 물리는 0.002초(500 Hz), decimation 10, 정책 50 Hz |
| [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) · [g1_29dof.xml 기본값](https://github.com/unitreerobotics/unitree_mujoco/blob/ab03eec53238487c4a7c7f61dd8e29a2f66abc04/unitree_robots/g1/g1_29dof.xml#L4-L19) | 다리·발목 관절에 `damping=0.05`, `frictionloss=0.2`, `armature=0.01` 적용. 손목은 `frictionloss=0.1` | MuJoCo official에서 원본 유지. GPU 1의 관절 마찰·감쇠 분포를 정할 때 하체 값 참조 |
| [모터별 제어 범위](https://github.com/unitreerobotics/unitree_mujoco/blob/ab03eec53238487c4a7c7f61dd8e29a2f66abc04/unitree_robots/g1/g1_29dof.xml#L388-L400) · [하지 관절 범위](https://github.com/unitreerobotics/unitree_mujoco/blob/ab03eec53238487c4a7c7f61dd8e29a2f66abc04/unitree_robots/g1/g1_29dof.xml#L103-L122) | 좌우 발목 피치·롤 각각 ±50 N·m, 무릎 ±139 N·m. 무릎 하한 −0.087267 rad(약 −5°) | official의 물리 모델과 구동 토크 한계. EDU 무릎 0° 경고는 따로 기록 |
| [unitree_model](https://huggingface.co/datasets/unitreerobotics/unitree_model) · [G1 29축 모델 선택](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py#L397-L405) | Unitree가 배포한 로봇 모델 데이터셋. G1 29축 구성에서 `g1_29dof_rev_1_0.usd` 사용 | 로컬 Isaac의 로봇 자산 |
| [unitree_ros](https://github.com/unitreerobotics/unitree_ros) · [G1 29축 URDF](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/g1_29dof.urdf) | 관절 구조와 위치·속도·구동 한계의 공식 모델 자료 | URDF 관절 범위와 로컬 감시 설정을 대조하는 기준 |

**출처와 검증 범위** · Unitree 학습 설정은 `4960b847`, MuJoCo XML은 `ab03eec5` 리비전을 기준으로 대조했습니다. 로컬 MuJoCo 컨테이너의 원본 XML과 위 공식 파일의 SHA-256은 동일합니다.

`423e28bd718b19f7a65cda539b6f794ddbb268b4b9bdbd85f4bd982b30729617`

09번의 완주율은 로컬 계단 시뮬레이션 측정값입니다. 실기체에서의 보행 성능과 안전성은 별도 검증이 필요합니다.
