<!-- Author: Codex (IIC) -->
# 계단 보행 기록의 데이터 출처와 독립 검산

**옛 가상 카메라는 특정 각도에서 가까운 물체를 건너뛰었다.** MuJoCo 3.2.3의 일괄 광선 질의로 저장한 실제 SIM 영상을 같은 관절각과 몸통 자세에서 다시 만들면 일치한다. 같은 자세에서 개별 광선으로 가장 가까운 표면을 찾으면 일부 화소의 깊이와 가림이 달라진다. 공개 정책이 입력받은 옛 영상과 결과는 원본으로 보존했다. 현재 카메라는 두 눈의 유효 시야, 거리·가림·양자화 기준을 유지하며 광선마다 MuJoCo의 mj_ray를 사용한다. 센서 입력을 바꾸고 정책을 실제로 다시 구동한 결과는 별도 짝 비교에 있다. [깊이 영상 비교 그림](depth-comparison.png) · [새 센서의 폐루프 비교](../optics-comparison/README.md) · [카메라 구현](../../../../simulation/policy/stair_depth.py)

## 근접 가림과 정책 행동

15 cm 하강 시드 1000에서 첫 발목 한계에 이르기 전 세 시점을 확인했다. 두 눈에서 광선 하나씩 독립 질의해 reset 및 접촉 접근 시점의 3개 이력에 필요한 고유 노출 10개를 재구성했다. 새 연구실 카메라가 내놓은 깊이·결측 마스크·물체 ID는 이 독립 결과와 10장 전체에서 화소별로 같았다. 자세를 구성한 후 촬영만 할 때 시뮬레이션 시각·관절 상태·제어 신호도 유지됐다. [재구성 스크립트](raycast.py) · [프레임별 검산 수치](raycast.json)

| 기준 노출 | 저장 원본과 개별 광선의 물체 ID 차이 / 2,304화소 | 정책 crop에서 달라진 화소 / 576 | 해당 추론의 최대 행동 차이 |
|---|---:|---:|---:|
| 0초, 처음 | 20 | 19 | 0.07546 |
| 2.334초, 첫 모서리 통과를 제어한 마지막 노출 | 69 | 60 | 0.20471 |
| 2.434초, 발목 상한 접근 중 | 92 | 91 | 0.29464 |

행동은 0·2.340·2.440초의 기록된 신체 이력을 그대로 넣고 해당 8장 깊이 이력만 교체해 계산한 무차원 29축 출력이다. 세 이력 모두 원본 ONNX를 사용했다. 2.334초 프레임에서 두 질의가 공통으로 유효하다고 본 화소의 깊이 차이는 최대 1.194 m였다. 한 단의 실제 높이가 그만큼 틀렸다는 의미로 환산할 수 없다. 더 가까운 물체가 가리는지에 따라 같은 픽셀이 서로 다른 물체를 본 경우도 포함한다. [고정 입력 재생과 세부 수치](raycast.json)

저장 당시의 일괄 광선 질의를 다시 실행해 세 프레임의 원본 깊이와 물체 ID를 완전히 재생했다. 거리 차단값만 4.189 m에서 1,000,000 m로 바꿨을 때는 세 프레임 모두 변화가 없었다. 별도 진단용 모델에서 일괄 질의가 사용하는 몸체·물체의 경계 검사만 우회하면 세 프레임 모두 개별 광선 질의와 일치했다. 수정 코드에서는 실제 모델과 충돌 검사에 쓰이는 자료를 변경하지 않는다. 분석표의 약 7천만 광선 검산은 **이미 기록된 물체**까지의 거리만 검사하므로, 그 앞의 다른 물체를 건너뛴 경우는 이 별도 가림 검사가 필요했다. [MuJoCo 3.2.3 광선 엔진](https://github.com/google-deepmind/mujoco/blob/3.2.3/src/engine/engine_ray.c) · [가림 분리 실험](raycast.py)

## 원자료·센서·제어·상태 검산

원래 일괄 질의 카메라로 생성된 기본 하강 90회, 지연 하강 20회, 확장 하강 240회, 별도 접근 거리 대조 14회에서 364개 실행 모두 80개 NPZ 필드와 시각 연결을 검산했다. 접근 거리 대조는 상승·하강 각 7회이고 각 방향에 이전 기준선과 같은 조건 1회를 포함한다. 아래 합계는 처리한 실행 수이며 독립적인 성공률을 추정하는 분모로 쓰지 않는다. 각 실행 폴더의 원파일 총 5,589개에 대해 카탈로그의 SHA-256·크기와 일치하고, 누락·추가 파일이 없는지 확인했다. [364개 실행 검산표](episodes.csv)

| 검증 범위 | 수량과 판정 |
|---|---|
| 원본 깊이와 전처리 | 49,532회 촬영, 유효 71,173,724화소, 결측 42,948,004화소. 결측 마스크, 0.3~3.0 m 범위·1 mm 양자화, crop, 2.5 m 대체, 반사 경계 Gaussian 필터, 정규화된 encoder 입력을 독립 재계산했다. |
| 영상과 실제 입력의 시각 | 30 Hz의 예정 노출을 2 ms 물리 시각에 맞춰 검산했다. 82,371회 추론에서 8개씩의 실제 프레임 ID·노출·경과 시간·초기 패딩, 20 ms 지연 대조의 선택을 대조했다. |
| 광축 깊이와 월드 기하 | 유효 픽셀 중 바닥·상부면·단·도착면 70,773,937개에 대해 카메라 자세에서 바닥 평면 또는 상자와 광선이 만나는 깊이를 독립 계산했다. 기록된 물체까지의 최대 오차는 **0.500117 mm**. 나머지 유효 399,787개는 움직이는 로봇 형상 등 이 전수 교차 검사 범위 밖이다. |
| 신체와 행동 | 실제 관절 q/dq에서 정책 순서·부호·기본각을 적용해 96개 원시 신체값의 관절 항을 대조했다. 시간별 몸통 회전 및 각속도로 local gravity·angular velocity를 대조하고, 8개 신체 이력·128개 깊이 특징·896개 Actor 입력·직전과 현재 Action의 연결을 다시 확인했다. 저자 함수로 원본 하강 3군의 20,448+4,783+52,840회 추론도 재생됐다. |
| 목표와 토크 | 822,659개 물리 후보마다 원시 행동의 29축 목표 변환, 위치·목표 변화율 제한, PD 요청, 토크·속도 제한을 지난 적용값과 모의 구동 토크를 검산했다. 거부된 199개 후보는 마지막 허용 상태, 위반 축·방향·한계와 비교했다. |
| 발과 상태 | 4,128,552개 solver 접촉에 대해 위치·면 ID·normal·접촉/윗면 하중, 수락된 접촉 구간과 CSV를 대조했다. 10 Hz 상태 스트림의 487,983개 관절 표본에서 q·dq·모의 토크를 500 Hz 물리 스텝과 이름·시각으로 대응시켰다. 전압·온도·BMS는 제공되지 않아 null인지 확인했다. |

카메라가 보지 못한 값을 실제 관측처럼 채운 자료는 이 시험에서 사용하지 않았다. 정책이 결측을 2.5 m로 채우는 전처리는 저장된 원본 NaN·마스크와 구분된다. 물체 ID, 계단 치수와 접촉력은 시뮬레이터의 평가용 정답이다. 수락된 822,460개 스텝은 시뮬레이터에서 계산한 값이다. SHA-256은 보존된 파일의 변경 여부를, 수치 재계산은 기록끼리의 일관성을 검사한다. 직접적인 물리 재현은 실제로 다시 구동한 대조군과 위 광선·접촉 계산의 범위다. [검산 코드](audit.py) · [기존 상승 167회 전수 감사](../../2026-12-09-hiking-data-collection/lab-audit.md) · [원본 확장 하강 정책 재생](../expanded/replay.json)

## 교정된 센서로 새로 수집한 데이터

교정 카메라 382회 전부에 동일한 무결성 검사를 적용했다. 기본 140회에는 정면 하강 90회, 15 cm·0.60 m 접근 하강 10회, 상승 40회가 들어간다. 추가 242회는 나머지 확장 하강 230회와 양방향 접근 대조 각 6회다. 기존 카메라로 재실행한 상승 대조 40회는 별도 집계했다. [기본·상승 대조별 검산](optics-main.csv) · [확장·접근 대조별 검산](optics-extension.csv)

| 카메라·목적 | 실행 | 실행 폴더 내 파일 SHA-256 확인 | 촬영 | 정책 추론 | 수락 물리 스텝 | 거부 후보 | 접촉점 | 완료 manifest에 실제 촬영 횟수 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 기존 일괄 질의 실험 | 364 | 5,589 | 49,532 | 82,371 | 822,460 | 199 | 4,128,552 | 0/364 |
| 기존 일괄 질의 상승 재현 대조 | 40 | 622 | 5,568 | 9,255 | 92,423 | 22 | 465,754 | 0/40 |
| 교정된 개별 광선 | 382 | 5,865 | 59,629 | 99,124 | 990,286 | 155 | 5,021,265 | 382/382 |

교정 데이터에서 바닥·단·도착면으로 식별된 유효 광선 86,184,467개의 깊이를 해당 물체의 기하와 대조했다. 최대 오차는 0.500118 mm였다. 매 추론마다 실제 8장 이력 선택을 대조했고, 10 Hz 상태 스트림이 제공한 584,872개 관절 표본 각각의 q·dq·모의 토크도 500 Hz 스텝과 일치했다. 이 검사는 각 기록의 내부 일관성을 평가한다. 달라진 성공·실패는 같은 조건에서 다시 구동한 결과로 보고했다. [같은 조건 폐루프 결과](../optics-comparison/README.md)

## 카메라 메타데이터와 오류 탐지 대조

위 364회 모두 종료 manifest.camera의 frames_captured가 0이고 last_consumed_frame_time_s가 null이었다. 기록기가 실행 시작 때의 카메라 보고서를 종료 시 갱신하지 않았기 때문이다. 회차별 **실제 노출 수는 manifest.frames, depth_frames.npz의 프레임 수 및 result.policy_depth_sensor.frames_captured** 세 값이 일치했다. 마지막 센서 노출과 중복 사용 횟수도 실제 촬영·정책 시각으로 재계산했다. 20 ms 지연 조건에서 결과 보고서의 마지막 센서 노출은 해당 추론이 선택한 지연 영상과 구분된다. 과거 manifest는 그대로 보존했다. 새 기록기는 완료 때 최종 카메라 보고서를 저장한다. 기록기만 바꿔 재실행한 각도 한계·완주 두 사례에서는 수치 필드 80개, 궤적·접촉·상태 스트림이 각각 일치했고 종료 manifest의 촬영 수는 원래의 0 대신 84·219로 기록됐다. [기록기 변경 전후 두 실행](metadata.json) · [기록기](../../../../simulation/policy/episode_trace.py) · [기록 회귀시험](../../../../simulation/policy/test_episode_trace.py)

임시 복사본에서 원본 깊이 한 화소(+2 mm, encoder crop 밖), 물리 관절각 하나(+0.01 rad), 행동 하나(+0.05), 10 Hz 상태 관절각 하나(+0.01 rad)를 각각 바꾸는 진단을 실시했다. 바뀐 파일의 해시를 임시 카탈로그에 맞춰 주어도 4개 모두 각각 광선 거리, 인접 상태 연속성, 목표 변환, 타임스탬프별 상태 대조에서 검출됐다. 실제 실험의 원자료와 횟수에는 진단 복사본이 들어가지 않는다. 경사진 광선이 실제로 계단 윗면 전방과 만나는 단위시험에서 기존 일괄 질의는 해당 물체를 놓쳤고 새 카메라는 예상 물체와 광축 깊이를 반환했다. MuJoCo 3.2.3에서 카메라·하강·기록기 회귀 16개를 모두 통과했다. 세 시점의 단발 촬영 시간은 기존 1.55~2.87 ms, 수정 후 8.37~10.76 ms였다. 한 개발 PC의 CPU 측정이며 30 Hz 실시간 성능의 보장값은 아니다. [변조 검출 수치](challenge.json) · [진단 재현](challenge.py) · [카메라 회귀시험](../../../../simulation/policy/test_rollout.py)

## 검산 재현

**개발 PC 저장소 루트**에서 원자료와 ZIP의 체크섬 카탈로그가 있는 상태로 실행한다. 파일명은 기존 결과와 겹치지 않게 지정한다.

```bash
d=docs/experiments/2026-12-10-stair-descent/data-integrity
OPENBLAS_NUM_THREADS=1 python3 -s "$d/audit.py" runs /tmp/new-historical-audit.csv \
  --cohorts base delay expanded approach-up approach-down --workers 10
cmp /tmp/new-historical-audit.csv "$d/episodes.csv"
OPENBLAS_NUM_THREADS=1 python3 -s "$d/audit.py" runs /tmp/new-optics-main.csv \
  --cohorts scalar-down scalar-down60 scalar-up scalar-uphold bridge-up bridge-uphold --workers 10
OPENBLAS_NUM_THREADS=1 python3 -s "$d/audit.py" runs /tmp/new-optics-extension.csv \
  --cohorts scalar-expanded scalar-phaseup scalar-phasedown --workers 10
cmp /tmp/new-optics-main.csv "$d/optics-main.csv"
cmp /tmp/new-optics-extension.csv "$d/optics-extension.csv"
python3 -s "$d/metadata_check.py" runs /tmp/new-recorder-proof.json
OPENBLAS_NUM_THREADS=1 python3 -s "$d/challenge.py" runs /tmp/new-scratch-checks.json
```

**MuJoCo 3.2.3 SIM 컨테이너 내부**에서 새 카메라 코드, d780f75의 카메라 소스, 가중치, 저장된 15 cm 실패를 사용한 명령이다. 과거 카메라 소스의 SHA-256을 manifest와 대조한다.

```bash
cd /tmp/hiking/lead-schema-check-1210
d=docs/experiments/2026-12-10-stair-descent/data-integrity
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python "$d/raycast.py" \
  /tmp/hiking/runs/stair-descent-1210/descent/down-h150-s1000 \
  /tmp/hiking/simulation/vendor/hiking_stair /tmp/new-scalar-ray-checks.json \
  --legacy-camera /tmp/hiking/lead-source-1210/simulation/policy/stair_depth.py --frames 0 70 73
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python -m unittest \
  simulation.policy.test_rollout simulation.policy.test_descent simulation.policy.test_episode_trace
```
