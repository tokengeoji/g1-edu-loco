<!-- Author: Codex (IIC) -->
# MuJoCo에서 계단 깊이를 얻고 보행에 사용하는 과정

정책 카메라의 광선 계산은 MuJoCo 3.2.3에서 정면 계단 모서리를 다시 측정한 뒤 수정했다. 연구실의 현재 구현은 양안에서 각 광선과 처음 교차한 물체를 `mj_ray`로 구한다. 예전 배치 계산에서 더 가까운 물체가 후보에서 빠진 사례가 있었고, 그 기록에는 당시 정책이 받은 영상이 보존돼 있다. [같은 자세의 기존·교정 깊이](../experiments/2026-12-10-stair-descent/data-integrity/README.md) · [교정 후 보행 대조](../experiments/2026-12-10-stair-descent/optics-comparison/README.md)

**단높이를 재는 실험**에서는 전방 카메라의 깊이를 3차원 점으로 바꾸고 수평면 사이의 높이를 측정한다. **계단을 오르는 실험**에서는 정책용 카메라의 깊이 이력과 기체 상태를 신경망에 넣어 다음 29개 관절 목표를 계산한다. 두 실험은 같은 컨테이너에서 각자의 MuJoCo 장면을 연다. [실행 방법](README.md#stairs) · [실기체 D435i 데이터 수집](../real/stair-data.md)

| 실험 | 데이터가 들어오는 곳 | 결과가 쓰이는 곳 |
| --- | --- | --- |
| `g1-sim --terrain stairs`에서 `g1 camera start` | MuJoCo의 몸통 전방 카메라에서 640×480 RGB와 깊이를 최대 30 Hz로 렌더링 | ROS 영상 보기, 파일 저장, `g1 stairs measure`로 계단 치수 추정 |
| 같은 장면의 `g1 teleop` | 키보드의 속도 요청과 시뮬레이션의 관절·몸체 상태 | Unitree의 평지 보행 제어기 `g1_ctrl`에 전달한다. 이 제어기의 입력에 카메라나 계단 치수는 없다. |
| `g1 stairs run` | 30 Hz 정책용 카메라의 최근 깊이와 매 20 ms의 몸통 각속도·중력 방향, 관절각·속도, 속도 지령과 직전 행동을 읽음 | 논문 저자의 깊이 인코더와 행동 정책에서 관절 목표 생성. 독립 실행하므로 전방 ROS 카메라, LiDAR, 텔레옵을 따로 켤 필요가 없다. |

## 1. 전방 카메라 한 장에서 단높이 구하기

1. **촬영 자세를 받는다.** 카메라 모듈은 컨테이너 내부 소켓으로 실행 중인 장면의 관절·기체 자세와 시뮬레이션 시각을 받는다. 같은 모델 복사본에 그 자세를 적용하고 `front_rgbd` 시점에서 컬러와 깊이를 렌더링한다. 가상 카메라의 왼쪽 기준 RGB와 정류 깊이를 같은 화소 격자에 놓는다. 깊이는 50 mm 떨어진 두 시점의 공통 시야와 가림을 검사한다. [센서 수신·발행 루프](../../simulation/mujoco/official/sensor_module.py) · [카메라 투영과 유효 범위](../../simulation/mujoco/official/g1_sensors.py)
2. **영상을 발행하거나 저장한다.** `/g1/head/depth/image_rect_raw`는 `16UC1`, 1단위 = 1 mm, 결측 = 0이다. `/g1/head/color/image_raw`는 BGR8이다. 각 영상의 `camera_info`와 광학 좌표계의 `/tf`에는 같은 시각이 붙는다. ROS 시각은 세션의 기준 시각에 시뮬레이션 경과 시간을 더한 값이다. `g1 camera capture`는 최근 프레임의 `rgb.png`, `depth_m.npy`(행×열, float32, m), `frame.json`(시각·보정·카메라 자세)을 저장한다. 파일의 깊이는 광축 방향 0.30~3.00 m 범위에서 1 mm 단위로 양자화되며 결측은 `NaN`이다. [ROS 변환과 토픽](../../simulation/mujoco/official/ros_sensors.py)
3. **각 픽셀을 바닥 기준으로 옮긴다.** 열 `u`, 행 `v`, 깊이 `Z`에서 카메라 기준 점은 `[(u−cx)Z/fx, (v−cy)Z/fy, Z]`다. 이 점에 촬영 시점의 카메라 회전과 위치를 적용해 월드 좌표를 구한다. 기본 계단 장면의 바닥은 월드 높이 0 m다. [캡처 역투영](../../simulation/mujoco/official/measure_capture.py)
4. **점들을 디딤면으로 묶는다.** 가로·세로 이웃을 비교해 거의 수평인 점을 고른다. 비슷한 높이의 연결된 점을 묶고, 2.5 cm 격자에서 경계 양쪽의 관측을 검사한다. 밑바닥 또는 이웃 면과 공유하는 경계가 보일 때 단높이를, 양쪽 끝이 보일 때 해당 축의 깊이·폭을 낸다. 관측이 부족한 치수는 `null`이다. [실기체와 공유하는 측정 함수](../../src/g1stairs/geometry/surfaces.py)

**15 cm 계단 장면의 실제 저장 예시.** 시뮬레이션 시각 94.330초에 중앙 픽셀 `depth[240,320]`은 **1.499 m**였다. 보정값과 자세를 적용한 월드 좌표는 `(1.063161, 0.015799, 0.149960) m`다. 유효 픽셀은 307,200개 중 287,556개였다. 바닥에서 약 15·30·45·60 cm 높이의 수평면을 관측했다. 이 프레임에서 면의 모서리가 충분히 확인되지 않아 단높이·디딤 깊이·폭은 `null`, 확인된 연속 계단열은 0개다. [원본 컬러](../experiments/2026-12-07-stair-policy/front-rgb.png) · [깊이 배열과 보정값](../experiments/2026-12-07-stair-policy/camera-sample) · [측정 JSON](../experiments/2026-12-07-stair-policy/camera-measurement.json)

**시뮬레이션 컨테이너 내부 · 저장한 한 프레임 읽기**. 아래 경로의 깊이 배열과 보정값은 이 저장소에 포함되어 있다. 새 실험에서는 `g1 camera capture`가 출력한 경로를 `FRAME`에 넣는다.

```bash
FRAME=/workspace/docs/experiments/2026-12-07-stair-policy/camera-sample
python - "$FRAME" <<'PY'
from pathlib import Path
import json, sys
import numpy as np

folder = Path(sys.argv[1])
meta = json.loads((folder / "frame.json").read_text())
c = meta["camera"]
depth = np.load(folder / "depth_m.npy", allow_pickle=False)
v, u = depth.shape[0] // 2, depth.shape[1] // 2
z = depth[v, u]
optical = np.array([(u-c["cx_px"])*z/c["fx_px"], (v-c["cy_px"])*z/c["fy_px"], z])
world = np.array(c["rotation_to_world"]) @ optical + c["translation_world_m"]
print("촬영 시각(s), 유효 픽셀 수", meta["sim_time_s"], np.isfinite(depth).sum())
print("광축 깊이(m), 월드 좌표(m)", z, world)
PY
g1 stairs measure "$FRAME"
```

## 2. 깊이와 기체 상태에서 다음 관절 동작 구하기

| 순서 | 입력과 처리 | 다음 단계로 전달하는 값 |
| --- | --- | --- |
| ① 깊이 촬영 | 정책 설정의 몸통 장착 위치·각도로 64×36개 광선을 쏜다. 각 광선의 교차 거리(m)에 광축 방향 성분을 곱해 광축 깊이로 바꾼다. 좌우 시점 사이의 간격은 50 mm다. 두 눈에서 보이고 광축 깊이가 0.30~3.00 m인 점만 1 mm 단위로 남긴다. 사각지대·가림·범위 밖은 원시 배열에서 `NaN`이다. | 현재 시뮬레이션 시각의 36행×64열 깊이(m) |
| ② 전처리 | 정책에 넣을 복사본에서 결측은 2.5 m로 대체하고 유효 깊이도 인코더의 2.5 m 상한에서 포화시킨다. 위 18행과 좌우 각각 16열을 자르고, 3×3 가우시안 필터(σ=1)를 적용한다. 2.5 m로 나눈 뒤 0~1로 제한한다. | 18행×32열 `float32`. 1은 정규화 상한이며 원래 결측이었는지 구별할 수 없다. |
| ③ 시간 이력 | 30 Hz 촬영 시점에 도달한 첫 2 ms 물리 스텝에서 노출한다. 50 Hz 제어기는 가장 최근에 노출한 영상을 사용하며 새 영상이 없으면 직전 장을 재사용한다. 최근 제어 이력에서 100 ms 간격으로 8장을 오래된 순서로 뽑는다. 처음에는 첫 프레임을 반복해 이력을 채운다. | `[1,8,18,32]` → `0-depth_encoder.onnx` → 특징 128개 |
| ④ 몸 상태와 지령 | 몸통 링크 기준 각속도 3개(rad/s, ×0.25), 같은 축의 중력 방향 3개, 전후·좌우·회전 속도 지령 3개, 기본 자세 대비 관절각 29개(rad), 관절속도 29개(rad/s, ×0.05), 직전 행동 29개를 사용한다. 허리 3축은 학습 모델의 부호로 맞춘다. | 96개 값의 최근 8개 **연속 제어 시점**을 항목별로 묶은 768개. 깊이 이력 8장과 시간 간격이 다르다. |
| ⑤ 정책 추론 | 몸 상태·지령 이력 768개 뒤에 깊이 특징 128개를 붙인다. `actor.onnx`가 29개 행동을 출력한다. | `[1,896]` → 행동 29개 → 관절별 배율과 기본 자세를 적용하고 MuJoCo 관절 부호로 변환한 목표각(rad) |
| ⑥ 구동·피드백 | 관절 목표를 각도 범위와 직전 목표 대비 변화율로 제한한다. 2 ms마다 현재 관절각·각속도로 PD 토크를 계산하고 방향·토크 한계를 적용한다. 10개 스텝을 모두 수락하면 다음 제어 주기로 넘어간다. | 실제 계산된 관절각·각속도·액추에이터 토크가 한도를 벗어난 스텝은 되돌리고 마지막으로 수락한 상태에서 종료한다. 발 접촉과 계단 치수는 결과 평가에 쓴다. |

전처리와 관절 제어는 연구실 이식 코드가 수행하고, 깊이 인코더와 행동 신경망에는 저자가 배포한 가중치를 사용한다. [추론·물리 실행 코드](../../simulation/policy/rollout.py) · [정책용 스테레오 카메라](../../simulation/policy/stair_depth.py) · [관절 한도 검사](hardware-limits.md) · [배포 파일 해시](../../simulation/policy/prepare.py) · [저자 정책과 학습 설정](../../simulation/policy/README.md)

**입력 텐서를 실제 파일에서 확인한 예시.** 관절 한도 검사를 적용한 5 cm 4단 기록 `20261207-sensor-limited-stairs/stairs05-v050`에서 접근 시점은 **2.34초**다. 저장된 8장은 1.634~2.334초, 몸통 위치는 `(0.658, 0.032, 0.828) m`, 전진 지령은 0.50 m/s였다. 최신 장의 가운데 `frames[-1,9,16]`은 정규화 값 **0.54211**이다. 이는 잘라내기와 필터를 거친 정책 입력이다. [해당 정책 입력 8장](../experiments/2026-12-07-stair-policy/policy-depth.png) · [원본 입력 배열과 보행 판정](../experiments/2026-12-07-stair-policy/policy-sample)

## 3. 어떤 값이 파일에 남나

| `g1 stairs run` 기록 파일 | 내용과 시각 |
| --- | --- |
| `depth_approach.npz`, `depth_last8.npz` | 접근 시점과 마지막 추론 직전 입력을 각각 저장한다. 키 `frames`는 배치 축을 뺀 `[8,18,32]`, `frame_times_s`는 8장의 촬영 시각이다. `sim_time_s`, `torso_xyz_m`, `cmd_vx_m_s`로 해당 추론 시점을 찾는다. 첫 단 20 cm 앞까지 접근한 실행에만 `depth_approach`가 생긴다. 같은 이름의 PNG는 보기용이다. |
| `trajectory.csv` | 수락한 물리 스텝이 있는 제어 주기당 한 행. `sim_time_s`와 몸통 위치·기울기·발의 상단 접촉은 그 주기의 마지막 수락 시점 값이고, `depth_norm_min/max`는 직전 입력 장의 최솟값·최댓값이다. `depth_exposure_s`, `depth_age_at_inference_s`, `depth_valid_pixels`는 해당 깊이의 노출 시각, 추론 시점까지의 경과 시간, 유효 픽셀 수다. |
| `state/samples.jsonl` | 목표 10 Hz의 29축 실제 시뮬레이션 관절각(rad), 관절속도(rad/s), 액추에이터 토크(N·m). 한도 초과로 종료하면 마지막으로 수락한 상태도 저장한다. 온도·배터리는 `null`이다. |
| `result.json` | 종료 판정·시각, 최대 전진 거리, 좌우 발별 단 윗면 첫 접촉 시각과 상단 접촉 여부, 장면 설계값. `hardware_limits`에는 명령 제한 횟수와 거부한 물리 스텝의 초과량이 남는다. 영상에서 측정한 치수는 별도 `g1 stairs measure` 출력에서 확인한다. |

정책용 원시 36×64 깊이와 매 주기의 896개 입력·29개 행동은 계산 중에 사용한다. 두 시점의 NPZ에는 전처리 이력과 함께 마지막에 소비한 36×64 원시 광축 깊이(m, 결측 NaN) `latest_raw_axial_m`와 그 노출 시각 `latest_exposure_s`가 들어간다. 5 cm 접근 시점에는 2,304픽셀 중 1,561개가 유효했다. [정책 기록 코드](../../simulation/policy/rollout.py) · [관절 상태 기록 코드](../../simulation/monitoring/sim_state.py)

**시뮬레이션 컨테이너 내부 · 저장 결과 읽기**. 새 실행에서는 터미널 첫 줄 `Recording`의 경로를 `RUN`에 넣는다.

```bash
RUN=/workspace/docs/experiments/2026-12-07-stair-policy/policy-sample
python - "$RUN" <<'PY'
import json, sys
from pathlib import Path
import numpy as np

folder = Path(sys.argv[1])
with np.load(folder / "depth_approach.npz", allow_pickle=False) as sample:
    frames = sample["frames"]
    print("시각(s)", sample["frame_times_s"].round(2))
    print("입력 크기, 자료형, 최신 장 가운데 픽셀", frames.shape, frames.dtype, frames[-1, 9, 16])
result = json.loads((folder / "result.json").read_text())
print("종료 판정, 시각(s)", result["outcome"], result["sim_time_s"])
print("단별 첫 발 접촉(s)", result["first_tread_top_contact_s"])
PY
```

**2026년 12월 9일 전체 기록.** SIM 실행기에 `--full-trace`와 새 `--output` 경로를 주면 모든 노출, 추론, 물리 적분 후보를 연결할 수 있다. 실행기 기본 기록은 위 표와 같다. [전체 필드·재현 명령](../experiments/2026-12-09-hiking-reproduction/recording.md) · [물리 스텝·발 접촉 자료 해석](../experiments/2026-12-09-hiking-reproduction/physics-data.md)
