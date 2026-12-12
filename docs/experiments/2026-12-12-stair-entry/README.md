<!-- Author: Codex (IIC) -->
# Unitree 평지 접근과 G1 Stair 정책 전환

**지정 Linux Sim PC 검증 대기.** MuJoCo 보행과 카메라 렌더링은 별도 Sim PC에서만 실행한다. A6000에서는 기존 Isaac Lab PPO 학습을 계속한다. 두 장비가 공유하는 실험 코드·설정·결과의 기준은 GitHub `jsj` 브랜치다.

## PPO 210에서 확인한 왼쪽 편차

Isaac 고정 정책의 75개 조건에서 첫 계단 접촉 바로 전 2 ms의 몸통 위치와 방향을 복원했다. 75/75 모두 왼쪽으로 밀리고 왼쪽을 향했다. 중앙값은 14.52 cm와 8.37°였고, 전체 범위는 10.89–21.73 cm와 7.07–12.56°였다. 첫 접촉에서 충돌한 주행은 55/75, 안전 완주는 0/75였다. 이 자료로 확인한 것은 편차의 존재다. 정렬이 충돌을 얼마나 예방하는지는 제어 조건을 바꾼 비교가 필요하다. [시행별 위치·방향](isaac-210-approach.csv) · [접촉 원본과 분모](../2026-12-11-official-stair-finetune/plateau-0205/native-210.json)

## 접근과 전환을 어떻게 바꿨는가

동일한 PPO 210과 고정 Unitree G1 29축 `velocity/v0` 정책을 사용한다. 지형의 실제 앞 모서리와 중앙선은 **시뮬레이터 정답으로 정렬 효과를 시험하는 평지 제어기**에만 준다. 네 조건은 무보정·방향만·위치만·두 항목 모두다. 모든 조건에서 같은 종방향 정지 위치를 목표로 하고, 위치 보정 때는 세계 좌표의 목표 속도를 몸통 좌표로 회전한다. 조건별로 보정할 축이 허용 범위에 들어오면 정지 지령을 준다. 시험의 임시 설정은 몸통 기준 모서리까지 42 cm, 종방향 허용 오차 6.5 cm, 횡방향 4 cm, 방향 3°다.

전환 전 0.10초 동안 2 ms마다 양발 각각 체중의 10% 이상, 몸통 수평 속도 0.08 m/s 이하, 회전 속도 0.15 rad/s 이하를 확인한다. 안전 기준을 먼저 위반하면 기본 실행은 그 자리에서 끝난다. 전환 때는 관절·기체 상태를 이어 쓰고, Unitree 제어 중 실제로 관측한 몸 상태와 깊이 영상, 적용했던 관절 목표를 Stair 좌표로 변환한 행동 이력을 사용한다. Stair 정책에는 몸 상태·명령·깊이만 입력한다. 전환 시점과 직전 명령은 이 실험에서 정답 형상에 의존하므로, 이 시험만으로 카메라 자율 정렬을 입증할 수 없다. [평지 제어 코드](../../../simulation/mujoco/entry_alignment.py) · [정책 전환 코드](../../../simulation/mujoco/stair_entry_panel.py) · [충돌·지지·미끄럼 판정](../../../simulation/mujoco/stair_entry_score.py)

## A6000에 남은 예비 기록

아래 수치는 실행 위치를 명확히 하기 전에 A6000에서 마친 예비 시험이다. 지정 Sim PC의 측정값과 분리해 보존한다. 고정 초기 자세에 왼쪽 15 cm·10° 편차를 부여했고, 디딤 깊이 27.5 cm에서 단높이 5종과 코스 3종을 조합했다. 각 셀은 결정론적 시행 1회다. **네 조건 모두 15/15가 평지 지지 발 미끄럼으로 먼저 실패**했다. 표의 첫 접촉과 지지는 실패 뒤 시뮬레이션을 이어서 관찰한 값이다. 조건별 노출 수가 달라 실제 첫 접촉이 있었던 횟수를 충돌 분모로 사용했다.

| Unitree 접근 조건 | 시도 | 진단 전환 시 횡오차 중앙값 | 방향 오차 중앙값 | 진단 첫 접촉 충돌 / 접촉 관측 | 첫 단 40 ms 지지 / 시도 | 안전 완주 |
|---|---:|---:|---:|---:|---:|---:|
| 무보정 | 15 | 21.43 cm | 8.70° | 6/14 | 8/15 | 0/15 |
| 방향만 | 15 | 16.49 cm | 1.02° | 6/14 | 8/15 | 0/15 |
| 위치만 | 15 | 1.07 cm | 8.39° | 1/15 | 14/15 | 0/15 |
| 방향과 위치 | 15 | 1.77 cm | 0.69° | 2/15 | 10/15 | 0/15 |

같은 편차를 준 Stair 단독 대조군은 총 15회 중 안전 기준 위반 전에 9회가 계단에 닿았고 그 첫 접촉에서 3회 충돌했다. 안전 완주는 0/15였다. 이 대조군과 Isaac의 원래 75조건은 시작 자세와 물리 엔진이 다르다. [75개 예비 시행](a6000-exploratory-cases.csv) · [집계](a6000-exploratory-summary.json)

두 항목 보정의 대표 상승 시험에서 Stair 전환 전 0.868초에 오른발 하중 209 N, 연속 미끄럼 9.32 mm로 기존 9 mm 허용치를 넘었다. 별도로 10 cm 상승에서 Unitree 명령 크기만 바꾼 24회 중 10회는 미끄러졌고 14회는 정해진 시간 안에 전환점에 도달하지 못했다. 정렬된 자세를 얻어도 그 자세까지 가는 동안 실패한 주행은 안전한 학습 시작 상태로 채택할 수 없다. 기존 PPO에는 이 전환 상태를 적용하지 않았다. [속도 시험 24회](a6000-exploratory-unitree-speeds.csv) · [조건과 원본 해시](a6000-exploratory-unitree-speeds.json)

## 깊이 영상에서 앞 모서리와 중앙 찾기

정지 촬영 영상에서는 기존 측정기가 같은 상승 20장 중 첫 모서리를 0장, 새 진단 추정기가 20장 검출했다. 하지만 실제 전환 자세에 가까운 저장 영상에서는 다음 단을 첫 단으로 잡아 한 단만큼 멀게 보는 오류가 드러났다. 지지 발 관절 자세·양발 하중·중력 방향으로 발이 서 있는 평면을 구하고 그 평면에서 시작하는 영상 경계만 허용하도록 수정했다. 저장된 60장을 다시 읽었을 때 잘못된 단 선택은 28/60에서 0/60이었고, 횡방향 중앙을 판별할 수 있던 영상은 54/60이었다. 나머지 6장은 중앙값을 비워 둔다. 이 수치는 같은 영상에 대한 수정 전후 비교다. 지정 Sim PC의 새 장면과 주행 중 폐루프 제어는 검증 대기다. [영상별 결과와 재채점 근거](perception/README.md) · [지지면·모서리 판별 코드](../../../src/g1stairs/geometry/entry_edge.py)

## 지정 Sim PC 재현

지정 Sim PC의 `jsj` 체크아웃과 기존 MuJoCo 3.2.3 환경을 사용한다. PPO 210의 비공개 체크포인트 이름은 `g1-official-stair-ppo-0210-seq-210.pt`이며 크기는 18,612,297 바이트다. 아래 환경 변수의 값은 해당 PC의 체크포인트 파일 및 Unitree RL Lab 체크아웃 경로다. 실행 기록에는 두 정책의 출처, 체크포인트와 소스 해시, 시작 자세, 전환 시각과 전후 상태 해시, 실패 시점과 원인을 남긴다. [체크포인트 검증 영수증](../2026-12-11-official-stair-finetune/plateau-0205/periodic-backup-0210.json)

**지정 Sim PC의 시뮬레이션 환경 · 저장소 루트**

```bash
: "${G1_STAIR_CHECKPOINT:?PPO 210 체크포인트 파일 경로}" "${UNITREE_RL_LAB:?Unitree RL Lab 체크아웃 경로}"
printf '%s  %s\n' e22a5a5ffeb27dc5cc035cc9c8eda13eef654bdc642530eaa5f3ca6db29f1426 "$G1_STAIR_CHECKPOINT" | sha256sum --check --status &&
python -m simulation.mujoco.stair_entry_panel \
  --checkpoint "$G1_STAIR_CHECKPOINT" --config simulation/vendor/hiking_stair \
  --unitree "$UNITREE_RL_LAB" --xml simulation/vendor/unitree_mujoco/unitree_robots/g1/g1_29dof.xml \
  --urdf simulation/vendor/unitree_rl_gym/resources/robots/g1_description/g1_29dof.urdf \
  --depths .25 .26 .275 .29 .30 --record-poses --workers 4 \
  --output "$HOME/g1-hiking-verification/runs/ppo210-flat-entry-strict"
```

이 명령은 75개 계단 조건 각각에 네 보정 조건과 Stair 단독 대조군을 적용한다(375회). 신규 출력 디렉터리를 사용한다. 안전 판정은 출발 때부터 적용한다. `--diagnostic-after-slip`은 실패 후 발동작을 조사할 때만 별도 출력 디렉터리에서 지정한다. 기존 Stair 출발 자세의 별도 대조군은 `--modes stair_only --stair-release-pose --y 0 --yaw 0`로 선택한다. 검증용 디딤 깊이 26.5·28.5 cm와 반대편으로 편향된 시작 자세는 학습에 섞지 않고 따로 기록한다. 결과를 올릴 때는 각 조건의 시도 수, 안전한 전환 수, 첫 접촉 관측 수, 충돌 수, 첫 단 안정 지지와 안전 완주 수를 함께 기록한다.

**저장된 결과 분석 · Sim PC 또는 분석 환경**

```bash
python -m simulation.mujoco.summarize_stair_entry "$HOME/g1-hiking-verification/runs/ppo210-flat-entry-strict"
```

집계에는 누락된 조건과 안전 기준 위반 전의 접촉 수가 별도로 표시된다. `complete`는 계획한 시행 기록이 모두 있는지 뜻하고, `safe_complete`는 로봇이 안전 완주한 횟수다.
