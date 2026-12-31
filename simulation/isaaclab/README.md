<!-- Author: Codex (IIC) -->
# Isaac Lab 계단 학습과 검증

[학습 코드](stair_sequential_train.py) · [환경](stair_vector_env.py) · [관측·깊이](stair_vector_depth.py) · [환경별 버전](../../docs/sim/README.md#sim-versions)

<a id="gpu0-status"></a>

## 실험 범위

아래 보상표는 **2026년 12월 15일의 4단 실험**에 적용했다. 18 cm 10단 평가에서는 도착 후 평지 보행 등 다른 기준을 쓴다. [4단 학습 기록](../../docs/experiments/2026-12-15-gpu0-17x33/README.md) · [10단 검증 조건](../../docs/sim/README.md#stairs)

<a id="cpu-contact-check"></a>

### 로컬 CPU 접촉 검산 · 2026-12-30

두 환경 모두 Isaac Lab의 `ContactSensor`를 만들지 않고 PhysX 접촉 배열을 직접 읽는다. CPU에서는 시뮬레이션 컨텍스트를 만든 직후 [접촉 보고](stair_contacts.py)를 켠다. 기본 설정의 배경은 [Isaac Lab 릴리스 노트](https://isaac-sim.github.io/IsaacLab/v2.3.1/source/refs/release_notes.html)에 있다. 이 변경은 CUDA 경로에 설정을 쓰지 않는다.

4단·500 Hz 벡터 환경의 상하행 두 레인에서 정지 상태 25틱을 비교했다. 수정 전에는 두 레인 모두 발 하중이 0이었다. 수정 후에는 각 23틱에서 평지 윗면 하중이 검출됐다. 관절 궤적의 SHA-256은 전후 동일했다. 이전 CPU 평가에서 접촉이 계속 0인 경우 해당 결과로 무접촉이나 지지 실패를 판정할 수 없다. 과거 GPU 학습에서 같은 현상이 발생했는지는 확인되지 않았다.

<a id="gpu0-runtime"></a>

## 재현에 사용한 버전과 입력

| 항목 | 고정값과 확인 범위 |
| --- | --- |
| 엔진·학습 라이브러리 | Isaac Sim 5.1.0, Isaac Lab 릴리스 2.3.0, RSL-RL 3.0.1. Isaac Lab 소스의 릴리스 VERSION과 Python 확장의 패키지 버전은 서로 다른 값이다. [Isaac Lab 릴리스](https://github.com/isaac-sim/IsaacLab/releases/tag/v2.3.0) |
| Unitree RL Lab | `4960b84732b0c2ec593dccbfe963fda1bcd7b1e3`. 컨테이너에 설치하고 계단 실험에서 29축 자산 경로를 명시적으로 지정한다. [공식 코드](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3) |
| G1 USD | Unitree 모델 저장소 `323e350252b9c3aee9c40acbfdad84f6ce46a5ac`의 G1 29축 rev 1.0. 개발 PC에서 본체·기본·물리·센서 레이어 4개를 받아 SHA-256을 확인했다. [모델](https://huggingface.co/datasets/unitreerobotics/unitree_model/tree/323e350252b9c3aee9c40acbfdad84f6ce46a5ac/G1/29dof/usd/g1_29dof_rev_1_0) · [파일별 해시](prepare_usd.py) |
| 기준 정책 | 저자 Stair ONNX 두 개와 환경 YAML을 원본 ZIP과 개별 파일 SHA로 검증한다. 본체·깊이 입력과 29축 행동을 보존한다. [다운로더](../policy/prepare.py) · [공개 모델 분석](../../docs/experiments/2026-12-09-hiking-reproduction/model-audit.md) |
| 모의 재생 입력 | 교정된 MuJoCo `down-h150-s1000`, 153번 추론, 3.060 s, 깊이 프레임 70·73·76·79·82·85·88·91. 원본 `runs/stair-optics-scalar-1210/down/down-h150-s1000/policy_steps.npz` SHA-256 `40896518d7322051350b7f9ad2e9f8de3a480c1a91d4599937b3c89076ff9ca3`. 마지막 행의 신체·깊이 이력, 특징, 행동, 프레임 ID·시각을 추출했다. 개발 PC의 PyTorch 2.5.1+cu121에서 CPU 및 RTX 3080으로 재생한 최대 행동 오차는 각각 1.1921×10⁻⁶, 7.1526×10⁻⁷. 고정 기준은 절대오차 10⁻⁵. [입력 NPZ](mujoco-reference.npz) |

<a id="sequential-stair-ppo"></a>

## 4단 오르기와 내려가기 PPO

한 번의 업데이트에서 **상행 144개와 하행 144개**를 420틱씩 진행한다. 짝수 레인은 상행, 홀수 레인은 하행으로 고정하며 리셋과 평가에도 같은 배치를 쓴다. 한 단은 0.17 m × 0.33 m, 네 단 합계는 0.68 m × 1.32 m다. 한 에피소드의 기한은 10초다. PPO의 공개 정책 앵커 계수는 0.005다. Actor는 기존 신체 이력 768개와 깊이 이력 8 × 18 × 32를 받아 행동 29개를 출력한다. Critic 전용 입력은 792개다.

### 보상과 지표

[CPU 판정](stair_sequential.py)과 [GPU 판정](stair_gpu_judge.py)은 계수를 공유한다. 물리는 500 Hz, 정책은 50 Hz다. 통과와 정지 판정은 물리 스텝마다 검사한다. 시간 비용과 정규화 세 항목은 20 ms 구간의 첫 물리 스텝에서 한 번만 계산한다. 표의 정규화 계수에는 이미 `dt = 0.02`를 곱했다.

| 항목 | 보상 | 판정 |
| --- | ---: | --- |
| step | +1.5 | 다음 디딤판에서 한 발의 하중이 체중의 35% 이상인 상태가 40 ms 연속 유지되면 단별 최초 1회 |
| destination | +4.0 | 네 단 통과 후 도착 평지에 도달해 지지하면 최초 1회 |
| standing | +0.5 | 출발·도착 평지에서 양발로 1초 정지할 때 각각 1회. 도착 정지까지 마쳐야 완주 |
| time | −0.004 | 정책 틱마다 부과하므로 초당 −0.2 |
| failure | −10.0 | 낙상, 코스 이탈, 몸통 충돌 또는 하드웨어 한계로 종료 |
| unfinished | −2.0 | 도착 평지 도달 전에 시간 만료 |
| edge_penetration | −0.08 × 발 수 | 디딤판의 네 변에서 15 mm 안쪽으로 설정한 영역을 벗어난 지지발 |
| feet_slide | −0.008 × 속도 합 | 평지를 포함한 접촉 지지발의 수평 미끄러짐 속도 합(m/s) |
| action_rate | −0.0001 × 제곱합 | 직전 정책 행동과 현재 행동의 29축 차이 제곱합. 에피소드 첫 틱은 제외하고 부분 리셋한 레인의 이력만 초기화 |

모서리 비용은 **논문 수식을 단순화한 버전**이다. 위쪽 면에서 기존 지지 기준인 체중의 10% 이상이 실렸을 때 디딤판별 접촉점의 하중 가중 중심을 검사한다. 같은 발이 여러 모서리를 위반해도 한 번만 센다. 미끄러짐은 발별 상면 접촉 하중이 같은 기준 이상일 때 접촉점 XY 속력의 하중 가중 평균을 쓴다. 두 비용 모두 공중에 있는 발은 제외한다. 하드웨어 한계로 거부한 물리 상태의 접촉은 보상에 넣지 않는다. 기존 URDF 위치·속도·토크 판정과 Actor 입력, ONNX 입출력을 유지한다.

`update-*.json`과 `eval-*.json`의 [지표 집계 코드](stair_sequential_metrics.py)는 9개 항목을 원시 측정값으로 다시 계산한다. `reward_means`는 정책 전이당 평균, `regularization_to_positive`는 정규화 비용 절댓값 합계를 양의 보상 합계로 나눈 값이다. 항목별 비율은 `regularization_ratios`다. `directions`의 단별 도달은 해당 단 상면에서 양의 하중을 관측한 경우, 통과는 위 40 ms 조건을 충족한 경우다. 도달률·통과율·완주율은 해당 구간에 종료된 에피소드 기준이다. 모서리 위반율은 위반한 발 수를 디딤판 지지발 수로 나눈다. 분모가 0이면 `null`로 기록한다. `failures`는 원인별 횟수다.

학습 손실, 엔트로피, KL과 설명분산은 해당 업데이트의 값이다. 설명분산은 갱신 전 Critic 예측과 GAE 반환값으로 계산한다. 평균 행동 평가에서는 옵티마이저를 갱신하지 않고 직전 업데이트 지표를 `loss_source`와 함께 표시한다. GPU 사용률과 장치 메모리는 기록 시점의 표본이다. `peak_torch_mib`는 업데이트 중 PyTorch 할당량의 최댓값이다.

### 검증과 학습 기록

[CPU와 GPU 판정 비교](stair_sequential_parity.py)에서 같은 상태에 대한 통과·실패·보상이 일치하는지 확인한다. 이후 [병렬 스모크 시험](../../docs/experiments/2026-12-14-sequential-stairs/vector-smoke.json)에서 전이 수, 손실의 유한성, 보상 오차와 종료 후 초기화를 점검한다.

[학습 프로세스](stair_sequential_train.py)는 PPO 50 이후 추가 업데이트를 1부터 센다. 25회마다 288레인의 평균 행동을 평가하고 `latest.pt`와 `best.pt`를 원자적으로 갱신한다. 두 파일은 해당 `update-*.pt`를 가리키는 상대 경로 링크다. 두 완주율의 최솟값, 평균 순으로 비교하며 둘 다 같으면 이전 최고 기록을 유지한다. 양방향 모두 80% 이상(각 144개 중 116개 이상)을 연속 두 번 달성하면 최고 정책을 `final-onnx`로 내보낸다. 결합형·분리형 ONNX를 저장된 288레인 입력에서 PyTorch와 GPU 행동에 대조하고 최대 절대오차가 1e-5 이하여야 `target_met`으로 기록한다. 500번째에도 기준을 만족하지 못하면 `stage-1-complete.json`에 `target_not_met`을 기록하고 종료한다.

### 상태 조회

[학습 기록 판독 도구](stair_gpu0_status.py)는 기준선, 최신 업데이트와 평가, 체크포인트와 종료 상태를 요약한다. 훈련 중 수집한 표본과 고정 정책의 평가 표본을 따로 비교한다.

## GPU 1의 과거 실험 기록

2026년 12월 10일에는 상승 8·하강 8·연속 4개 환경에서 PPO 14회를 실행했다. 280개 에피소드가 모두 하드웨어 한계로 종료됐다. [학습 기록](../../docs/experiments/2026-12-10-isaaclab-ppo/README.md) · [MuJoCo 연속 코스 기준선](../../docs/experiments/2026-12-10-continuous-stairs/README.md) · [정책 선발 설계](../../docs/experiments/2026-12-10-stair-rl-prep/policy-comparison/README.md)

계획은 같은 단일 A6000에서 공동 정책과 상승·하강 전문가+전환기를 순차 실행하는 방식이다. 각 후보에 동일한 환경 전이 예산과 시드를 쓴다. 초기 배치는 상승 40%, 하강 40%, 연속 20%의 슬롯으로 5·6.5·10·15 cm를 포함한다. GPU 메모리에 맞춰 동시 환경 수를 정하고 총 전이 수를 맞춘다. 수집 시 각 Actor의 원시 29축 Gaussian 샘플과 로그확률을 저장한다. 성공·하드 한계·코스 이탈·유한 기한은 terminal, 수집 배치 경계는 실제 다음 상태에서 bootstrap, 행동 없는 초기화 실패는 손실과 정규화에서 제외한다. GAE와 로그확률 모듈은 분석용 단위시험을 통과했다. 가중치 업데이트에는 이후 Isaac에서 수집할 새 rollout을 사용한다. [PPO 수집 수식](../policy/training_prep/ppo_rollout.py) · [단위시험](../policy/training_prep/test_ppo_rollout.py) · [코스 배분](../../docs/experiments/2026-12-10-stair-rl-prep/bidirectional-pilot.md)

### 75개 병렬 코스에서 시작 방향을 바꾸는 검증

새 평가에서 시작 위치와 방향을 함께 바꿀 때는 프로세스 환경 변수 `G1_STAIR_LANE_LAYOUT=centered`로 코스를 월드 원점 양쪽에 배치할 수 있다. 75개 코스의 중심은 0, +8, −8, …, +296, −296 m이며 가장 가까운 중심 사이 거리는 8 m다. 로봇, 지면, 계단, 카메라 복제 코스가 같은 좌표 규칙을 쓴다. 평가 및 재현용 작업 프로세스에도 같은 값을 전달한다. 기존 실험을 재현할 때는 해당 실험의 배치(`legacy` 또는 `centered`)를 선택한다. 배치를 기록하기 전 자료는 `legacy`다.

동일 정책의 좌표 정밀도 비교에는 `G1_STAIR_LANE_LAYOUT=compact-yz-v1`을 사용할 수 있다. 75개 코스가 Y ±56 m, Z ±16 m 안에 위치하도록 8 m 간격으로 층을 배치한다. 물리 및 영상은 스테이지 좌표를 사용한다. 궤적의 몸통·발·접촉 Z는 해당 층 기준이고, 스테이지 Z를 복원할 때는 `course_geometry.collider_geometry.lane_world_z_m`을 더한다. [GPU 하중·중력·복제 영상 검증](../../docs/experiments/2026-12-12-isaac-plateau-recovery/incident-285/precision/README.md)

기존 양의 Y 배치에서는 75개 중 슬롯 64의 중심이 512 m였고, 시작 위치 −8 cm·방향 −0.008 rad를 지정했을 때 PhysX가 읽어낸 몸통 Y 오차가 0.09155 mm였다. 중앙 배치로 같은 75개 위치·방향을 재실행했을 때 최대 Y 오차는 0.00763 mm였다. 위치 허용오차 0.05 mm와 방향 허용오차 0.00005 rad를 두 실험에 동일하게 적용했다. 개별 에피소드의 `lane_world_y_m`에 실제 코스 중심 Y가 저장된다.

**시뮬레이션 컨테이너 내부**에서 저장소 루트를 현재 디렉터리로 사용한다.

```bash
G1_STAIR_LANE_LAYOUT=centered /isaac-sim/python.sh -m simulation.isaaclab.stair_layout_readback /tmp/stair-75-reset.json
G1_STAIR_LANE_LAYOUT=centered /isaac-sim/python.sh -m simulation.isaaclab.stair_layout_readback --render-probe /tmp/stair-render-copies.json
```

## 안정 지지 보상으로 공개 Stair 정책 추가학습

**Isaac Lab 컨테이너 내부.** 저장소 루트에서 실행한다. `--updates`는 해당 실행의 누적 목표다. 기본 설정은 공개 ONNX, 792차원 Critic 전용 20업데이트, 행동 앵커 계수 0.02다. 10 cm 단계부터 계수를 줄일 때는 시작 시 `--high-rise-anchor-coef 0.005`를 추가한다. 동일 설정과 출력 경로에 `--resume`을 주면 마지막 원자적 체크포인트부터 재개한다.

```bash
/isaac-sim/python.sh simulation/isaaclab/stair_train.py --stable-step --official-init \
  --headless --enable_cameras --num-envs 75 --updates 100 \
  --output /workspace/runs/g1-stable-step-100
```

동일 발·디딤판에서 150 ms 동안 수직 하중이 체중의 35% 이상이고 압력 중심이 모든 모서리에서 15 mm 이상 안쪽이어야 한다. 그 구간의 모든 20 ms 평균 접선속도가 0.06 m/s 이하이고 이동거리 적분이 5 mm 이하여야 한다. 마지막 40 ms에는 해당 발이 양발 상면 수직 하중의 절반 이상을 받아야 한다. 진행 순서와 교대 지지를 만족한 단에 최초 한 번 +1.0을 지급한다. 완주 보너스는 마지막 평지 도달 시 +1.25이며 정지 지령 추종은 별도 항목이다.

학습 레인은 상행·하행·연속을 균등 배분하고 단방향 레인 약 1/4을 12단으로 구성한다. 25업데이트마다 별도 장면에서 현재 높이의 세 코스 × 다섯 디딤면 깊이 × 다섯 출발 위치를 평가한다. 코스 유형별 첫 단 안정 통과율 80%, 예정 단수 대비 통과율 65%, 엄격 완주율 40%를 연속 두 번 달성하면 5 → 6.5 → 10 → 15 → 20 cm 순서로 승급한다. 높이별 경미한 접촉 유예는 40·30·20·0·0 ms이다. 매 50업데이트에 기존 고정 75조건과 별도의 10단 상·하행 패널도 기록한다.

`update-*.json`에 레인별 보상과 종료 원인, 실제 transition 수, 평균 정책과 Critic의 해시, 앵커 손실 및 PPO 손실 대비 비율을 저장한다. `official_anchor_to_abs_policy_loss`의 분모는 보고된 평균 `policy_loss`의 절댓값이다. 미니배치 간 부호 상쇄를 확인할 때는 각 미니배치의 손실 절댓값을 표본 수로 가중 평균한 분모를 쓰는 `official_anchor_to_policy_abs`도 함께 본다. Critic 전용 기간에는 앵커 손실을 관측값으로 기록한다.

**Isaac Lab 컨테이너 내부.** 동결과 해제를 두 업데이트 안에 검증하는 스모크 명령이다.

```bash
/isaac-sim/python.sh simulation/isaaclab/stair_train.py --stable-step --official-init \
  --headless --enable_cameras --num-envs 12 --updates 2 --critic-warmup-updates 1 \
  --output /workspace/runs/g1-stable-step-new-smoke
```

[기준선·캘리브레이션·스모크 결과](../../docs/experiments/2026-12-13-stable-step/README.md) · [75레인 PPO 50·100 결과와 ONNX 내보내기](../../docs/experiments/2026-12-13-stable-100/README.md)
