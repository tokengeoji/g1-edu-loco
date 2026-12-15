<!-- Author: Codex (IIC) -->
# MuJoCo에서 G1과 계단·언덕 장면 열기

별도 Ubuntu 22.04 시뮬레이션 PC에서 [공통 설치](../README.md)를 마치고 저장소 루트에서 실행한다. 먼저 장면의 치수와 카메라 시야를 확인한다. 계단 단높이·디딤 깊이·단수와 언덕 경사각은 사용자가 정하는 **환경 입력값**이다.

## 1. 장면과 시야 확인

**시뮬레이션 PC · 그래픽 데스크톱 터미널**

```bash
source simulation/.venv/bin/activate
python simulation/mujoco/terrain_depth.py --preview --terrain stairs --step-height 0.15 --step-depth 0.35 --steps 4
```

위 명령은 단높이 15 cm, 디딤 깊이 35 cm인 4단을 구성하고 그 앞에 Unitree 29자유도 모델을 초기 자세로 고정한다. 이 창에서 자유롭게 장면을 둘러볼 수 있다. `Q`를 누르거나 창을 닫으면 기록 파일을 만들지 않고 종료한다. 언덕도 새 창에서 열 수 있다.

**시뮬레이션 PC · 언덕 장면**

```bash
python simulation/mujoco/terrain_depth.py --preview --terrain ramp --slope-deg 12
```

| 창에서 사용할 조작 | 동작 |
| --- | --- |
| 마우스 왼쪽 드래그, 휠 | 전체 장면에서 시점을 회전·확대 |
| `H` | 전체 장면과 로봇의 머리 카메라 RGB 시점 사이를 전환 |
| `D` | 현재 머리 위치에서 렌더링한 깊이 영상을 왼쪽 아래에 표시. 다시 누르면 숨김. 밝을수록 가깝고 검정은 유효 거리 범위 밖 |
| 창 닫기 | 장면 확인 종료 |

`--step-height`와 `--step-depth`의 단위는 m, `--steps`는 양의 정수다. `--slope-deg`는 0°와 90° 사이의 오르막 각도다. 언덕의 수평 길이는 1.40 m, 지형 폭은 1.30 m다. 정지 장면에서 가상 로봇은 물리 스텝을 진행하지 않는다. 움직이는 로봇으로 같은 코스를 시험하려면 동일한 지형 옵션을 [정책 보행 실험](../policy/README.md)에 전달한다.

## 2. 직접 깊이에서 치수 측정하기

`--run`을 지정해 실행하면 해당 장면을 새로 렌더링해 한 프레임을 저장·분석한다. 먼저 본 장면과 같게 하려면 지형 옵션을 똑같이 입력한다. 계단은 저장소의 `g1 stairs measure`와 같은 코드로 연결된 디딤면을 찾는다. 경사면은 복원한 깊이 점의 중앙 종단면에서 기울기를 추정한다.

**시뮬레이션 PC · 저장소 루트**

```bash
MUJOCO_GL=egl python simulation/mujoco/terrain_depth.py --terrain stairs --step-height 0.15 --step-depth 0.35 --steps 4 --run stairs-001
MUJOCO_GL=egl python simulation/mujoco/terrain_depth.py --terrain ramp --slope-deg 12 --run ramp-001
```

각 명령은 `simulation/runs/<run>/depth/`에 저장하고 측정값, 기준값, 허용 오차, `passed`를 출력한다. 허용 오차를 벗어나거나 관측 증거가 부족하면 종료 코드가 1이다. 재실행할 때는 새 `--run`을 지정한다. `--runs-dir`과 `--model`로 저장 위치와 공식 XML 경로를 지정할 수도 있다.

**Ubuntu 시뮬레이션 PC · 저장한 영상과 계단 측정값 확인**

```bash
xdg-open simulation/runs/stairs-001/depth/rgb.png
xdg-open simulation/runs/stairs-001/depth/depth_preview.png
PYTHONPATH=src python -m g1stairs.camera replay --runs-dir simulation/runs --run stairs-001
PYTHONPATH=src python -m g1stairs.geometry view --runs-dir simulation/runs --run stairs-001 --map
cat simulation/runs/ramp-001/depth/comparison.json
```

| 출력 | 내용 |
|---|---|
| `depth/rgb.png` | 머리 시점 원본 RGB. 화면 아래쪽에 G1의 손이 보일 수 있다. |
| `depth/frames/000000.npy` | 424 × 240 광축 깊이. uint16, 1단위는 1 mm, 0은 무효. |
| `depth/depth_preview.png` | 같은 깊이를 0.2~5 m 고정 범위로 표현한 8비트 영상. 밝을수록 가깝고 검은색은 무효다. |
| `depth/manifest.json`, `calibration.json` | 핀홀 내부 파라미터와 MuJoCo 자세에서 계산한 광학 좌표 → 가상 세계 좌표 변환. |
| `depth/scene_truth.json`, `comparison.json` | 설계 치수와 관측 결과를 각각 저장한다. |
| `geometry/stairs.jsonl` | 계단 실험의 디딤면 후보, 관측 경계, 연결된 계단 구간. `null`은 해당 경계를 확인할 수 없었다는 뜻이다. |

## 관측값을 검증하는 기준

| 장면 | 기본 설계값 | 깊이에서 산출하는 값 | 통과 조건 |
|---|---|---|---|
| 계단 | 4단. 단높이 15 cm, 인접한 앞 모서리 간 수평 거리 35 cm, 폭 130 cm. 마지막 단 뒤에 평탄한 계단참이 이어진다. | 보이는 수평면 중 경계를 확인한 연속 오름 구간의 단높이와 모서리 간 거리 중앙값 | 둘 이상의 인접 단차를 연결하고 단높이 오차 ≤ 2 cm, 모서리 간 거리 오차 ≤ 3 cm |
| 경사 | 12° 오르막. 수평 길이 1.4 m, 폭 1.3 m | 중앙 좌우 25 cm 범위의 점을 진행 방향 5 cm 구간별로 모은다. 각 구간 높이의 중앙값으로 연속 오르막을 찾고 해당 종단면에 직선을 맞춘다. | 관측 길이 ≥ 45 cm, 경사각 오차 ≤ 1°, 높이 잔차의 RMS ≤ 1 cm |

실험 후 `observed`를 읽을 때 계단은 `riser_sample_count`와 `going_sample_count`, 경사로는 `visible_fit_span_m`도 함께 확인한다. 손처럼 영상에 들어온 기체 표면도 수평면 후보가 될 수 있다. 설계한 모든 단차가 한 프레임에 담기거나 하나의 연속 계단으로 연결될지는 시야와 가림에 따라 달라진다. 경사 검출기는 중앙 종단면에서 국소 경사각이 3°~35°인 연속 구간을 찾으므로, 그 범위를 벗어난 장면도 구성할 수 있지만 관측값이 없을 수 있다.

기존 개발 환경에서 따로 수행한 검증은 [개발 확인 기록](../docs/development-check.md)에 있다.

## 머리 카메라와 적용 범위

공식 XML의 머리 메시 `head_link`는 `torso_link`에 고정되어 있다. 이 실험은 같은 몸체에 가상의 카메라를 붙인다. 실험에서 정한 장착 위치는 몸체 좌표 기준 `(0.095, 0, 0.39) m`, 아래쪽 기울기 28°, 수직 시야각 62°다. 정지 기본 자세에서 광학 중심의 가상 바닥 기준 높이는 1.237 m다. 광학축은 오른쪽·아래·앞, 세계축은 앞·왼쪽·위다. MuJoCo가 렌더링한 미터 단위 광축 깊이를 Z16으로 저장하고 기존 계단 코드가 RealSense SDK로 픽셀을 역투영한다.

이 장착값과 왜곡 없는 투영은 가상 실험 설정이다. 실기체 D435i의 장착 실측값, 적외선 반사와 결측, 진동, 보행 중 카메라 자세 변화는 별도 검증 대상이다. 이 모듈의 통과 조건은 지정한 장면에서 치수를 복원하는 능력까지다. 발 디딜 위치와 보행 정책의 완주 여부는 움직이는 모델에서 따로 평가해야 한다.

[Unitree G1 29DOF 원본 XML](https://github.com/unitreerobotics/unitree_mujoco/blob/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/g1/g1_29dof.xml) · [MuJoCo 카메라 좌표계](https://mujoco.readthedocs.io/en/3.3.7/XMLreference.html#body-camera) · [MuJoCo Python Renderer](https://github.com/google-deepmind/mujoco/blob/3.3.7/python/mujoco/renderer.py) · [프로젝트 계단 측정](../../src/g1stairs/geometry/)
