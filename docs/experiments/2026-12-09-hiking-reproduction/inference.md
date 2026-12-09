<!-- Author: Codex (IIC) -->
# 입력·출력 회귀와 동일 입력 비교

| 데이터 | 입력 단위·순서와 검사 |
|---|---|
| Policy 카메라 | 몸통에 고정된 64×36 좌우 가시성 모형의 광축 거리(m). 매 2 ms 중 촬영 기한에 도달한 첫 물리 시각에 갱신한다. 30 Hz 영상의 실제 시각은 0, .034, .068, .100 s 등이다. 50 Hz 추론은 같은 영상을 재사용한다. |
| 전처리 | 상단 18행과 좌우 16열을 자르고 NaN 및 2.5 m 초과를 2.5 m로 대체. 반사 경계 Gaussian 3×3, σ=1을 적용하고 2.5로 나눈다. 알려진 두 단 수직면에서 중심 열의 두 ray가 각각 1.000 m, 1.400 m를 읽었다. 별도로 직접 계산한 2D convolution과 구현의 최대 절대차는 2.98×10⁻⁸ 미만. |
| 깊이 이력 | 20 ms tick에서 최신 영상을 기록하고 5 tick 간격으로 8장, 오래된 순서로 [1,8,18,32]. 기본 지연 0, 최초 영상 반복 padding. 명목 .7 s 이력. 진단용 1 tick 지연 시 시작 전 시점도 최초 영상으로 채운다. |
| 신체 이력 | 1 tick당 torso 좌표계 각속도 3(rad/s, ×.25), 같은 좌표계의 중력 방향 3, 몸체 속도 지령 3(m/s, m/s, rad/s), 정책 부호에서 기본 자세를 뺀 관절각 29(rad), 각속도 29(rad/s, ×.05), 이전 raw action 29. 최초 행동 이력 0. 신호별로 8 tick을 쌓아 768차원, 가장 오래된 입력은 140 ms 전이다. |
| 추론 및 제어 | 인코더 특징 128을 몸 이력 768 뒤에 붙여 896을 생성한다. 29개 raw action은 무차원. YAML 기준각과 배율로 변환한 뒤 저자 joint order의 관절명으로 MJCF 축에 매핑. 허리 3축 부호 반전. 목표각·변화율 제한 후 매 2 ms에 요청 토크 Kp(q_target−q)−Kd·dq 계산, 속도 방향/effort/ctrlrange 제한, 실제 q/dq/qfrc_actuator 검사. |
| 독립 좌표·매핑 검사 | 저자 robot_cfgs의 29개 열 이름·SDK 인덱스·부호를 고정 해시로 읽었다. 축별 다른 작은 변위를 주어 관측과 목표의 양방향 매핑을 비교했다. wxyz root roll +45° 시 torso 중력은 (0, −0.707107, −0.707107). 기존 회귀는 관성 주축이 돌아간 경우에도 torso 각속도 축을 확인한다. |

42개 합성 입력은 8시점 고유감각 창과 35 tick 깊이 창을 모두 채우고 지나도록 구성했다. 각 tick에서 직접 계산한 이력/시간과 연구실 정책 입력이 일치했다. 동일 입력을 고정 SHA의 원본 함수에 전달하고 두 ORT 세션 경계에서 값을 읽었다. 인코더 특징, actor 전체 입력, raw action 각각의 최대 절대차는 0이었다(절대 허용오차 1e-5, 상대 허용오차 0). 별도 실제 5 cm 궤적에서는 원본이 구동한 255회 추론·7,395개 행동 성분이 연구실 출력과 일치하고 5.10초에 상단에 도달했다. 테스트가 설명하는 범위는 주어진 입력에서의 추론·이력 일치이며 실제 센서 시각 및 기체 제어 지연은 UNKNOWN이다. [합성 입력 결과](a1-fixture.json) · [5 cm 궤적 비교](a1-original.json)

시뮬레이션 분석 컨테이너 내부, 저장소 루트에서 다음을 실행한다. 먼저 [저자 매핑](https://raw.githubusercontent.com/project-instinct/instinct_onboard/b6965a4202d8dceaf163dd95edb7742ed5d65e38/instinct_onboard/robot_cfgs.py)과 [원본 추론 함수](https://raw.githubusercontent.com/project-instinct/InstinctLab/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/source/instinctlab/instinctlab/tasks/parkour/scripts/onnxer.py)를 아래 경로에 두고 Stair ONNX를 준비한다. 합성 입력을 검사하는 코드는 물리 스텝을 진행하지 않는다.

```bash
python docs/experiments/2026-12-09-hiking-reproduction/check_inputs.py \
  runs/instinctlab-original/onnxer.py runs/instinctlab-original/robot_cfgs.py
python -m unittest simulation.policy.test_rollout simulation.mujoco.test_g1_model_check simulation.mujoco.test_g1_hardware
python simulation/policy/upstream/check_paper_onnx.py runs/instinctlab-original/onnxer.py \
  --recorded-run docs/experiments/2026-12-07-stair-policy/policy-sample/result.json
```

위 unittest 명령으로 12개 테스트를 통과했다. 전체 시계열이 있는 실행은 아래 명령에 실제 고유 디렉터리를 지정한다. 내부에서 직전 행동, 고유감각 정규화·시간 순서, 촬영 시각과 frame ID, encoder 입력 영상을 독립적으로 재조립한 뒤 기록된 세 출력을 대조한다. 원본 함수·모델을 그대로 사용하고 세션당 ORT 계산 스레드를 1개로 설정한다. 결과 JSON의 observations는 실제 비교 횟수다.

```bash
python simulation/policy/upstream/replay_trace.py runs/instinctlab-original/onnxer.py \
  /path/to/episode-directories
```

## 기록한 모든 입력을 원본에 재생한 결과

별도 원본 환경의 초기화 진단 후 연구실 167개 실행의 28,964개 기록을 전부 대조했다. M0/M1/M2/M4/M5 순으로 9,282 / 8,326 / 8,841 / 1,570 / 945회다. M3는 이미 검사한 M0 실행 42개를 참조한다. 접두어와 동일 조건의 반복·시드를 기준으로 42개 조건군에서 encoder 출력, actor 입력 및 행동의 최대 절대차는 각각 0이었다. A2 검사에 쓴 성공·제한 정지 두 실행의 403개 기록은 별도로 비교했다. [행렬 전체 및 조건별 오차](matrix-replay.json) · [A2 재생](a2-replay.json)

시뮬레이션 분석 컨테이너 `jsj-hiking-20261209-lab`의 `/tmp/hiking`에서 실행한 명령이다.

```bash
OPENBLAS_NUM_THREADS=1 python simulation/policy/upstream/replay_trace.py \
  runs/instinctlab-original/onnxer.py runs/matrix-1209
```
