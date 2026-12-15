<!-- Author: Codex (IIC) -->
# 독립 640×480 카메라에서 확인한 계단 형상

기존 연구실 `front_rgbd` 가상 스테레오 카메라로 M0의 기본 5 cm·15 cm 시험 각 3시점을 다시 촬영했다. 초기 자세, 몸통이 첫 모서리 0.20 m 전을 처음 지난 수락 스텝, 마지막 수락 스텝을 사용했다. 기록한 29축 각도와 torso 위치·회전으로 자세를 복원하고 월드 좌표가 일치하는지 확인했다. 정지 장면에서 좌·우 스테레오 깊이를 렌더했다. 이 촬영은 actor 입력과 분리된 진단이고 동역학을 재적분하지 않았다. [촬영·평가 코드](measure_front.py) · [광학 모델](../../../simulation/mujoco/official/g1_sensors.py)

| 단높이 | 촬영 시각(s) | 전체 유효 픽셀 | 설계 디딤영역의 높이 지도 관측률 | 관측 셀 높이 MAE(mm) | 확인된 면 높이 / 4 |
|---|---:|---:|---:|---:|---:|
| 5 cm | 0.000 | 276,724 | 100.0% | 1.30 | 4 |
| 5 cm | 2.328 | 272,176 | 88.7% | 2.95 | 4 |
| 5 cm | 5.100 | 247,261 | 0.0% | null | 1* |
| 15 cm | 0.000 | 282,485 | 96.4% | 6.31 | 4 |
| 15 cm | 2.304 | 287,538 | 92.4% | 6.73 | 4 |
| 15 cm | 2.944 | 290,243 | 55.8% | 8.68 | 3 |

각 영상은 307,200픽셀이다. 깊이→월드 변환 후 25 mm 격자 안의 관측점 높이 중앙값을 구했다. 높이 지도 평가 범위는 디딤면 4개의 설계 XY 직사각형(총 2,912셀)으로 고정했다. 수직면·기체 가림·경계셀도 포함하고 보간하지 않았다. *5 cm 마지막 영상에서는 디딤면 4개가 카메라 뒤로 넘어갔고, 전방 상부 평탄면의 수평 패치에서만 마지막 단과 이어지는 높이를 확인했다. 높이맵 오차를 계산할 셀이 0개다.

기존 측정기의 수평면 패치를 각 단의 XY 구간에 대응시켰다. 관측 셀 과반이 해당 단에 있어야 하며 목적 높이를 매칭에 사용하지 않았다. 최상단의 상부 평탄면은 마지막 단과 이어진다. 24개 단·프레임 중 면 높이 20개를 계산했다(검출된 패치의 z 절대오차 평균 0.0135 mm). **단높이 0/24, 앞 모서리 위치 0/24, 독립 디딤 깊이 0/18, 폭 3/24, 연속 계단열 0/6**이었다. 마지막 단의 뒤쪽과 상부 평탄면 사이에는 경계가 없어 going 평가에서 제외했다. 폭 3개의 절대오차는 0.57~1.28 mm였다. 확인 못한 항목은 null로 남겼다. 면 높이는 다수 픽셀의 중앙값과 정확한 SIM 카메라 자세를 사용하므로 이 오차로 실제 D435i의 정확도나 신뢰구간을 추정할 수 없다. [프레임별 추정값·오차](front-measurements.json) · [경계 판정](../../../src/g1stairs/geometry/surfaces.py)

![상단 두 행은 5 cm, 아래 두 행은 15 cm의 VGA 광축 깊이와 디딤면 XY 높이 지도. 회색은 결측이고 점선은 평가용 설계 경계다.](front-depth.png)

## 원자료와 재현

개발 PC 원자료는 `/home/jsj/g1-hiking-verification/runs/front-1209/<M0 run ID>/<initial|approach|last_accepted>/`에 있다. 각 폴더에 depth_m.npy, 광학 파라미터·시각의 frame.json, 실측 패치·경계 증거 surfaces.json, 가시성 마스크·평가 정답을 분리한 height_map.npz가 있다. [원자료 SHA-256](front-sha256.txt)

SIM 렌더 컨테이너 `jsj-g1-mujoco-official`, `/tmp/hiking-front-1209` 셸에서 실행했다. 입력 폴더마다 M0 해당 실행의 manifest.json, terrain.json, physics_steps.npz가 필요하다. 데이터 처리 경로는 이번 브랜치의 코드와 해시가 일치했다.

```bash
OPENBLAS_NUM_THREADS=1 python docs/experiments/2026-12-09-hiking-reproduction/measure_front.py \
  captures runs/M0-stairs05-v050-r1 runs/M0-stairs15-v050-r1
```

개발 PC에서 captures를 runs/front-1209로 복사한 후 저장소 루트에서 그림을 생성했다.

```bash
python3 -s docs/experiments/2026-12-09-hiking-reproduction/plot_front.py \
  runs/front-1209 docs/experiments/2026-12-09-hiking-reproduction/front-depth.png
```
