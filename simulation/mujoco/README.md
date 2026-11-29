<!-- Author: Codex (IIC) -->
# G1 머리 깊이 영상으로 계단·경사 측정

Ubuntu 22.04 시뮬레이션 PC에서 [공통 설치](../README.md)를 마친 뒤 실행한다. Unitree 공식 29자유도 G1 모델을 기본 자세에서 고정하고 머리 위치에 달린 가상 카메라로 RGB 한 장과 깊이 한 장을 렌더링한다. 계단 실험은 저장소의 `g1 stairs measure`와 동일한 측정 코드를 사용한다. 경사 실험은 깊이에서 복원한 중앙 종단면의 기울기를 구한다. 모델이 실제로 올라가는지는 별도의 정책 보행 실험에서 관찰한다.

**Ubuntu 시뮬레이션 PC · 저장소 최상위 디렉터리**

```bash
source simulation/.venv/bin/activate
MUJOCO_GL=egl python simulation/mujoco/terrain_depth.py --terrain stairs --run stairs-001
MUJOCO_GL=egl python simulation/mujoco/terrain_depth.py --terrain ramp --run ramp-001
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

| 장면 | 설계 | 깊이에서 산출하는 값 | 통과 조건 |
|---|---|---|---|
| 계단 | 4단. 단높이 15 cm, 인접한 앞 모서리 간 수평 거리 35 cm, 폭 130 cm. 마지막 단 뒤에 평탄한 계단참이 이어진다. | 보이는 수평면 중 경계를 확인한 연속 오름 구간의 단높이와 모서리 간 거리 중앙값 | 둘 이상의 인접 단차를 연결하고 단높이 오차 ≤ 2 cm, 모서리 간 거리 오차 ≤ 3 cm |
| 경사 | 12° 오르막. 수평 길이 1.4 m, 폭 1.3 m | 중앙 좌우 25 cm 범위의 점을 진행 방향 5 cm 구간별로 모은다. 각 구간 높이의 중앙값으로 연속 오르막을 찾고 해당 종단면에 직선을 맞춘다. | 관측 길이 ≥ 45 cm, 경사각 오차 ≤ 1°, 높이 잔차의 RMS ≤ 1 cm |

Python 3.10, MuJoCo 3.3.7, EGL로 렌더링한 고정 장면에서 단높이 **15.00 cm**, 모서리 간 거리 **34.77 cm**, 경사각 **11.95°**가 나왔다. 계단 4개의 높이에서 각각 디딤면 후보가 보였고 그중 3개 면 사이의 두 단차가 한 구간으로 연결됐다. 모서리 간 거리 표본은 1개였다. 손처럼 영상에 들어온 기체 표면도 수평면 후보로 분류될 수 있어서 계단 수를 해석할 때는 연결된 면과 확인된 단차의 수를 함께 봐야 한다. 경사각 계산에는 약 1.43 m의 관측 구간을 사용했다.

## 머리 카메라와 적용 범위

공식 XML의 머리 메시 `head_link`는 `torso_link`에 고정되어 있다. 이 실험은 같은 몸체에 가상의 카메라를 붙인다. 실험에서 정한 장착 위치는 몸체 좌표 기준 `(0.095, 0, 0.39) m`, 아래쪽 기울기 28°, 수직 시야각 62°다. 정지 기본 자세에서 광학 중심의 가상 바닥 기준 높이는 1.237 m다. 광학축은 오른쪽·아래·앞, 세계축은 앞·왼쪽·위다. MuJoCo가 렌더링한 미터 단위 광축 깊이를 Z16으로 저장하고 기존 계단 코드가 RealSense SDK로 픽셀을 역투영한다.

이 장착값과 왜곡 없는 투영은 가상 실험 설정이다. 실기체 D435i의 장착 실측값, 적외선 반사와 결측, 진동, 보행 중 카메라 자세 변화는 별도 검증 대상이다. 이 모듈의 통과 조건은 지정한 장면에서 치수를 복원하는 능력까지다. 발 디딜 위치와 보행 정책의 완주 여부는 움직이는 모델에서 따로 평가해야 한다.

[Unitree G1 29DOF 원본 XML](https://github.com/unitreerobotics/unitree_mujoco/blob/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/g1/g1_29dof.xml) · [MuJoCo 카메라 좌표계](https://mujoco.readthedocs.io/en/3.3.7/XMLreference.html#body-camera) · [MuJoCo Python Renderer](https://github.com/google-deepmind/mujoco/blob/3.3.7/python/mujoco/renderer.py) · [프로젝트 계단 측정](../../src/g1stairs/geometry/)
