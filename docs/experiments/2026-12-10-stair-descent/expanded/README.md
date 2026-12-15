<!-- Author: Codex (IIC) -->
# 디딤 깊이·접근 거리·속도·단수를 바꾼 하강 240회

같은 공개 Stair ONNX와 29축 한계를 적용한 MuJoCo 3.2.3에서 조건을 하나씩 바꾼 240회를 추가했다. 86회가 모든 단을 교대 지지하고 하단에서 1초 정지했다. 130회는 관절 한계, 22회는 코스 왼쪽 이탈, 2회는 단별 교대 지지 부족으로 끝났다. 낙상·시간 초과·무효는 각각 0회였다. 5 cm의 4단 계단에서는 접근 거리 하나만 바꿔 **첫 단을 오른발로 지지한 10/10 완주와 왼발로 지지한 10/10 완주를 모두 관측**했다. 15 cm의 4단에도 완주 1건이 생겼다. [실행별 결과](trials.csv) · [조건별 결과](conditions.csv)

## 같은 출발 시드에서의 비교

시드 1000~1009의 같은 좌우 출발 위치를 각 칸에 사용했다. 행의 조건만 기준에서 바꿨다. 기준은 4단, 디딤 깊이 35 cm, 접근 거리 85 cm, 속도 0.50 m/s다. 기존 기본 실험의 세 높이 30회를 참조했으며 아래 표에서 기준 시행은 한 번씩만 센다. 3개 단높이 × 8개 변화 × 10개 출발 위치가 추가 240회다. 2단과 6단은 완주에 필요한 지지 횟수·경로 길이·초기 상부면 높이도 함께 달라진다. 12초 제한, 1초 정지, 폭 1.30 m, 카메라, 마찰, 기체 자세와 지지면에 대한 초기 높이는 고정했다. 모든 실행의 최초 관절 제한 초과 후보는 2 ms 단위로 폐기했다. [실행 전 등록표](plan.json) · [검증된 실행 환경](provenance.json) · [기존 높이별 기준](../physics/conditions.csv)

| 바꾼 조건 | 5 cm 완주 | 10 cm 완주 | 15 cm 완주 |
|---|---:|---:|---:|
| 기존 기준 | 10/10 | 2/10 | 0/10 |
| 디딤 깊이 25 cm | 9/10 | 0/10 | 0/10 |
| 디딤 깊이 30 cm | 10/10 | 0/10 | 0/10 |
| 접근 거리 60 cm | 10/10 | 0/10 | 1/10 |
| 접근 거리 110 cm | 10/10 | 3/10 | 0/10 |
| 전진 지령 0.35 m/s | 7/10 | 0/10 | 0/10 |
| 전진 지령 0.65 m/s | 10/10 | 10/10 | 0/10 |
| 2단 | 9/10 | 5/10 | 0/10 |
| 6단 | 2/10 | 0/10 | 0/10 |

10 cm에서 0.65 m/s가 된 경우 기준에서 실패한 여덟 시드가 모두 완주했고, 기존 성공 둘도 완주했다. 15 cm에서는 같은 속도 변화에 10회 모두 한계에서 종료됐다. 5 cm 6단의 이탈 8회 중 네 번은 다섯 단을 순서대로 지지한 뒤, 나머지 네 번은 여섯 단을 지지한 뒤 왼쪽 바닥을 밟았다. 성공은 단별 교대 지지뿐 아니라 지정면 정지까지 요구한다.

15 cm에서 유일하게 완주한 시행은 접근 60 cm, 시드 1000이다. 오른발의 첫 낮은 단 접촉은 2.778초였다. 첫 40 ms의 최대 정상력은 모의 체중의 1.718배, 충격량은 7.474 N·s였다. 네 단의 교대 지지 성립 시각은 2.840, 3.316, 3.798, 4.308초이며 6.900초에 하단 정지가 완료됐다. 그 마지막 1초에 500개 물리 구간 모두 양발 하중이 있었고 몸통 수평 속도 최댓값은 0.10085 m/s였다. 정지 통과는 사전 지정된 50 Hz 기준이다. 같은 셀의 나머지 아홉 번은 발목 한계에서 종료됐다. 따라서 15 cm는 **특정 출발·접근에서 완주가 관측된 높이**다. [첫 접촉 771건의 속도·정상력·충격량](contacts.csv) · [한계 종료 130건의 행동·목표·토크·관절](violations.csv)

## 어느 발이 먼저 나왔나

| 사건 | 왼발 | 오른발 | 미관측 | 합계 |
|---|---:|---:|---:|---:|
| 전진 지령 이후 20 ms 이상 발을 뗌 | 209 | 31 | 0 | 240 |
| 착지까지 발목 링크가 5 cm 이상 전진한 첫 스윙 | 2 | 238 | 0 | 240 |
| 발의 앞쪽 충돌 구가 첫 모서리 x를 통과 | 70 | 170 | 0 | 240 |
| 첫 낮은 디딤면에 처음 양의 하중을 실음 | 42 | 80 | 118 | 240 |
| 같은 면에 체중의 10% 이상을 40 ms 연속 지지 | 42 | 71 | 127 | 240 |

동시 사건은 이 표에서 0회였다. 앞의 두 지표는 정지 후 첫 동작을 구분한다. 짧게 발을 뗐다 제자리에 내려놓는 경우에는 5 cm 전진을 충족하지 않을 수 있다. 첫 전진 스윙이 왼발인 두 시행은 15 cm, 0.65 m/s의 시드 1006·1009였다. 둘 다 모서리를 먼저 넘은 발은 오른발이었고 첫 단 지지 전에 종료됐다. 첫 단 지속 지지로 나누면 왼발 42회 중 30회가 완주했고, 오른발 71회 중 56회가 완주했다. 이 분모에는 단높이·단수·접근·속도가 서로 다른 실행이 들어 있으며, 첫 단을 지지하기 전의 종료도 빠져 있다. 발 선택 자체가 성공률 차이를 만들었다는 인과 추정은 할 수 없다. [사건 정의와 시간 기준](../../2026-12-10-stair-rl-prep/lead-foot/analyze.py) · [시각별 측정](trials.csv)

기준 하강의 첫 착지 전 한계 종료 27회는 전부 오른발목이었다. 이번에는 첫 낮은 면에 하중을 싣기 전 한계 종료 117회 중 오른발목 pitch가 83회, 왼발목 pitch가 34회였다. 궤적별 종료 시각과 제한 방향, 실제 작용 토크는 위반 CSV로 확인할 수 있다. 앞으로 양방향 PPO 평가는 출발 스윙, 첫 모서리, 첫 단 지지, 이후 지지 전환, 도착면 정지를 분리하고 각 사건에서 왼발·오른발 및 미관측 분모를 유지한다.

조건별 CSV의 완주 비율과 같은 시드에서의 짝 차이는 이 열 개 위치에서 관측한 값이다. 한 시드를 뺀 나머지 아홉 위치에서의 최솟값과 최댓값도 기록했다. 10 cm에서 0.65 m/s가 된 조건의 기준 대비 완주율 차이 +80%p는 한 시드를 빼면 +77.8~+88.9%p, 15 cm 접근 60 cm의 +10%p는 0~+11.1%p다. 이는 고정된 출발 위치에 대한 민감도이며, 임의 환경·실제 로봇의 모집단 신뢰구간은 측정할 수 없다. [짝별 원래 결과·변경 결과](trials.csv) · [조건별 시드 제외 민감도](conditions.csv)

## 재현 및 검산

개발 PC와 네트워크가 차단된 전용 CPU SIM 컨테이너에서 수행했다. 전체 31,780개의 깊이 노출, 52,840회의 추론, 527,693개의 물리 후보를 기록했다. 수락 후보는 527,563개다. 저자 함수에서 전체 관측으로 데이터를 다시 계산했으며 encoder 출력, Actor 입력, 29개 Action의 최대 절대차는 모두 0이었다. 기준과의 코드·모델·PD 경로, 중력·제어 주기·구속 솔버 설정과 모든 실행의 원래 명령, SHA는 아래에 있다. [전체 추론 재생](replay.json) · [출처·명령](provenance.json) · [원자료 파일별 SHA-256](bundle-files.csv.gz) · [ZIP 검증 기록](bundle.json)

**SIM 컨테이너 내부**에서 동일한 정책 소스와 기준 자료를 준비하고 새 출력 경로에서 실행한다. 소스는 d780f750703718fd7f133812bf0cddb47ae23197의 simulation·src와 이번 expanded 디렉터리다. 원래 실행기는 기준 자료의 Python 소스별 SHA까지 다시 확인한다.

```bash
cd /tmp/hiking/expanded-source-1210
d=docs/experiments/2026-12-10-stair-descent/expanded
python "$d/matrix.py" run /tmp/hiking/runs/stair-descent-1210 \
  --output /tmp/hiking/runs/new-expanded --checkpoint /tmp/hiking/simulation/vendor/hiking_stair --workers 14
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python simulation/policy/upstream/replay_trace.py \
  /tmp/hiking/runs/instinctlab-original/onnxer.py /tmp/hiking/runs/new-expanded/expanded \
  --model /tmp/hiking/simulation/vendor/hiking_stair
```

**개발 PC 저장소 루트**에서 정식 출력을 재집계하고 저장한 원자료의 SHA를 검증한다. 이전 240회는 `runs/stair-descent-expanded-1210/expanded/<실행ID>/`에 있다. 각 시행의 명령·검산 로그는 `expanded/_records/`에 있다. 개발 PC의 ZIP에는 4,151개 원자료와 파일별 카탈로그가 있다.

```bash
d=docs/experiments/2026-12-10-stair-descent/expanded
out=$(mktemp -d)
OPENBLAS_NUM_THREADS=1 python3 -s "$d/analyze.py" runs/stair-descent-expanded-1210 \
  runs/stair-descent-1210 "$out" --workers 8
for file in trials conditions contacts violations; do cmp "$out/$file.csv" "$d/$file.csv"; done
python3 docs/experiments/2026-12-09-hiking-data-collection/bundle.py verify \
  runs/stair-descent-expanded-1210.zip --receipt "$d/bundle.json"
```

## 동일한 초기 상태에서 새로 계산한 검사

본시험 뒤 완주·관절 제한·코스 이탈에서 각 1건을 선정해 별도 경로에서 MuJoCo의 적분과 저자 ONNX 추론을 처음부터 다시 실행했다. 선정 시각, 시드, 종료 유형을 재실행 전에 저장했다. 원래 코드는 완료된 manifest의 `camera.frames_captured`에 초기 스냅샷의 0을 남겼다. 올바른 수치는 원본 `depth_frames.npz`의 노출 수, `manifest.frames`, `result.policy_depth_sensor.frames_captured`에 남았다. 새 기록기는 완료 시점 센서 통계를 manifest에도 저장한다. 물리·추론 소스와 모델 SHA는 원래 실행과 같았다. [선정 기록](regeneration-selection.json) · [전체 배열·설정·파일 해시](regeneration.json) · [검산 실행기](regenerate.py)

| 다시 계산한 시행 | 결과 | 깊이 프레임 | 정책 추론 | 물리 후보 |
|---|---|---:|---:|---:|
| 15 cm, 접근 60 cm, 시드 1000 | 네 단 하강과 정지 | 208 | 345 | 3,450 |
| 10 cm, 디딤 깊이 25 cm, 시드 1000 | 관절각 한계 | 74 | 123 | 1,224 |
| 5 cm, 6단, 시드 1001 | 코스 이탈 | 166 | 276 | 2,754 |

각 시행에서 4개 NPZ의 80개 필드가 원소별로 같고, 세 시행 12개 NPZ 파일 각각의 SHA-256도 원본과 일치했다. 궤적 CSV와 접촉 CSV, 제한에서 폐기한 상태 JSON도 바이트 단위로 같았다. 시행 시작 UTC를 제외한 모든 결과 JSON 필드가 일치했다. 이 확인은 동일 MuJoCo·ONNX·물리 모델로 재현했을 때의 결과이며 실기체 관측 및 시뮬레이터 자체의 물리적 정확도는 별개다. 재실행 3회는 240회의 실험 분모에서 제외했다. 원자료는 `runs/stair-descent-expanded-regeneration-1210/`와 같은 이름의 ZIP에 보존했다. [재실행 원자료 57개와 ZIP 검증 기록](regeneration/bundle.json)

**SIM 컨테이너 내부**에서 수정된 기록기를 사용해 동일하게 재실행한다. 기존 출력과 겹치지 않는 경로를 지정한다.

```bash
cd /tmp/hiking/expanded-regeneration-source-1210
python docs/experiments/2026-12-10-stair-descent/expanded/regenerate.py \
  /tmp/hiking/runs/stair-descent-expanded-1210 /tmp/hiking/runs/new-expanded-regeneration \
  --checkpoint /tmp/hiking/simulation/vendor/hiking_stair
```
