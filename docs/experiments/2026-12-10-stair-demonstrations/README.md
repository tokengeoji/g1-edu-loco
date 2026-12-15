<!-- Author: Codex (IIC) -->
# G1-EDU 계단 모방학습 데이터와 지형 치수

2026-12-10 시뮬레이션 모방학습에 사용한 13개 기록의 관측·원시 행동 3,167쌍이다. 3,102쌍은 학습, 별도 그룹의 65쌍은 검증에 사용했다. 관측 하나마다 신체 이력 768개, 깊이 영상 8장, 행동 29개가 있다. [실행별 파일·치수·분할·종료 결과](episodes.csv) · [배열 파일과 원기록의 SHA-256](provenance.json) · [모방 오차와 PPO 평가 시점 수치](metrics.json)

| 데이터 출처 | 학습에 사용한 쌍 | 검증에 사용한 쌍 |
|---|---:|---:|
| Isaac Lab 기록 | 1,815 | 65 |
| MuJoCo 재실행 3회 | 1,286 | 0 |
| Git에 보존된 MuJoCo 5 cm 단일 추론 | 1 | 0 |

MuJoCo 재실행은 5 cm 상승·하강·연속 코스에서 각각 391·336·559쌍을 수집했다. 정지 완료 시각은 각각 7.820·6.720·11.172초다. 모델과 기구 자산 해시는 개발 PC의 실험과 일치했으며, 재실행의 추적 파일 해시와 종료 시각은 달랐다. 실패 시행에서는 거부된 행동과 마지막 0.30초 구간을 제외했다. CSV의 종료 사유와 종료 시각은 원 시행 전체에 대한 값이다. 반복 조건은 같은 분할 그룹에 유지했다. 개발 PC에 보관한 전체 MuJoCo 원자료 ZIP의 위치와 해시는 별도로 기록되어 있다. [원자료 보관 안내](../2026-12-09-hiking-data-collection/dataset.md)

## 디딤면의 앞뒤 길이

디딤면은 발을 올리는 단의 윗면이다. `rise_m`은 인접한 두 윗면의 높이 차, `going_m`은 진행 방향으로 인접한 단 모서리 사이의 수평거리, `width_m`은 좌우 폭이다. 이 NPZ 표본의 디딤 깊이는 모두 0.35 m이고 폭은 1.30 m다. 현재 Isaac PPO의 코스 배정에는 5·6.5·10·15 cm가 들어간다. NPZ에 실제로 포함된 높이는 5·6.5·15 cm다. 별도 MuJoCo 단독 하강에서 디딤 깊이 25·30·35 cm를 시험했고, 연속 코스에서는 15 cm 단높이에서 디딤 깊이 30 cm와 35 cm를 비교했다. [하강 치수별 결과](../2026-12-10-stair-descent/expanded/README.md) · [연속 코스 조건별 수치](../2026-12-10-continuous-stairs/conditions.csv)

## 관측과 행동 읽기

모방학습 시드는 31001이며 Adam 학습률 0.0003, 배치 128, Huber 손실 β=0.2로 120 epoch를 실행했다. 검증 오차로 115번째 epoch를 선택했다. 이어진 PPO와 보행 교사 보조 손실을 쓰는 연속 PPO의 초기 체크포인트는 서로 다르다. 연속 PPO는 GPU 한 장에서 20대(상승 8, 하강 8, 연속 4)를 사용하고 5회 갱신마다 학생의 평균 행동으로 평가한다. 같은 가중치가 세 코스 × 네 높이의 12개 조건을 두 평가에서 모두 완주해야 성공 종료한다. [시드·실행 명령·초기 가중치 해시·학습률 이력·보상 계수·단계별 학습 조건](training-conditions.json)

**데이터를 내려받은 PC**, 이 디렉터리에서 NumPy로 실행한다.

```python
import csv
from pathlib import Path
import numpy as np

with Path("episodes.csv").open() as stream:
    episode = next(row for row in csv.DictReader(stream) if row["split"] == "training")
with np.load(episode["file"], allow_pickle=False) as data:
    body = data["body_history"]                         # (N, 768)
    depth = data["depth_frames"][data["depth_indices"]] # (N, 8, 18, 32)
    action = data["raw_action"]                         # (N, 29)
    inference_id = data["inference_id"]
```

깊이 배열에는 정책이 실제로 받은 정규화 영상을 저장했다. 프레임의 중복을 제거하고 행별 인덱스를 저장했으며, 모든 행을 복원해 모방학습 입력과 원소별로 대조했다. `inference_id`는 원 에피소드에서의 50 Hz 정책 호출 번호다. `raw_action`은 관절별 배율·부호 변환과 목표 변화율 제한 전 값이다. [행동의 29축 순서와 물리 관절 매핑](joint-order.json)

별도 카메라 측정에서 유효 깊이 픽셀을 내부 보정값으로 3차원에 역투영하고, 시뮬레이션 카메라 자세로 월드 좌표에 옮긴 다음 25 mm XY 셀마다 높이 중앙값을 기록했다. 관측되지 않은 셀은 결측으로 둔다. 640×480 진단 6프레임에서 24개 단·프레임 중 20개의 디딤면 고도를 찾았고, 양쪽 경계를 확인해 앞뒤 디딤 깊이를 산출한 경우는 0/18이었다. [높이 지도와 프레임별 검산](../2026-12-09-hiking-reproduction/front-depth.md)

실제 보행 Actor는 깊이 이력에서 얻은 128개 특징과 신체 이력 768개를 결합해 50 Hz로 29축 행동을 출력한다. 목표각 변환과 PD·한계 검사는 500 Hz 물리에 연결한다. 진단용 높이 지도와 정답 치수는 Actor 입력에서 제외한다. 모방학습의 검증 오차와 계단 완주는 다른 측정이다. 평가 스냅숏에는 체크포인트 해시와 실제 완주한 코스·높이 조합을 담았다. [보행 입력과 제어 순서](../../sim/stair-data.md) · [평가 수치](metrics.json)
