<!-- Author: Codex (IIC) -->
# Ubuntu 22.04 시뮬레이션 PC에서 G1 보행과 머리 깊이 카메라 시험하기

**시작할 때의 상태**는 G1과 지형을 띄워 관찰하는 것이다. 계단·언덕의 치수는 실험자가 정하고, 보행과 측정은 원하는 시점에 시작한다. 아래 명령의 치수와 속도는 변경할 수 있는 예시 입력값이다.

모든 명령은 **별도 Ubuntu 22.04 x86_64 시뮬레이션 PC (RAM 64 GB, RTX 3080)**에서 실행한다. 로봇 전원을 끈 상태에서도 실험할 수 있다. MuJoCo가 물리와 센서를 계산하고, Unitree의 공개 모델과 보행 정책을 사용한다. ROS 2·DDS·Docker·실물 카메라 연결은 설치 과정에 필요하지 않다.

| 해볼 실험 | 사용하는 모델·입력 | 화면이나 기록에서 볼 항목 |
| --- | --- | --- |
| [키보드 보행](teleop/README.md) | Unitree 공개 12관절 평지 정책에 기존 텔레옵과 같은 키로 목표 속도 입력 | 전진·후진 변위, 정지, 키 입력 만료, Ctrl+C 종료 |
| [실시간 모니터와 로그 재생](monitoring/README.md) | 모의 관절 각도·각속도·토크를 기존 웹 화면에 표시 | 모의 기록 저장·표시. 실측 온도 표시를 시험하려면 기존 PC2 온도 기록을 재생 |
| [고정 자세에서 계단·언덕 측정](mujoco/README.md) | 29관절 G1 머리 위치에서 렌더링한 깊이 → 3차원 점 → 계단 치수 또는 경사각 | 터미널의 측정값, RGB·깊이 영상, 장면 설계값과의 오차 |
| [움직이는 로봇에서 논문 정책 평가](policy/README.md) | 머리와 함께 움직이는 가상 카메라의 깊이 이력과 몸 상태 → 공개 Stair ONNX → 29개 관절 목표 | 평지 이동, 경사로 상단 접촉, 계단 등반 또는 낙상. 정책이 본 깊이 8장, 궤적과 종료 원인을 기록 |
| [논문 저자들의 공식 MuJoCo 포팅](policy/instinctmj-ko.md) | InstinctMJ 전용 체크포인트·환경·GPU | 저자가 구성한 장면에서 GPU로 별도 재생 |

## 1. 처음 한 번 설치

**Ubuntu 시뮬레이션 PC · 터미널**

```bash
uname -m
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
sudo apt-get update
sudo apt-get install -y git ca-certificates python3.10-venv libgl1 libegl1 libglfw3 libosmesa6
git clone --branch jsj --single-branch https://github.com/tokengeoji/g1-edu-loco.git
cd g1-edu-loco
bash simulation/setup.sh
source simulation/.venv/bin/activate
```

`uname -m` 출력은 `x86_64`다. 설치 스크립트는 저장소 안의 `simulation/.venv`에 MuJoCo 3.3.7, CPU PyTorch, ONNX Runtime과 깊이 처리 의존성을 설치하고 `simulation/vendor/`에 버전을 고정한 Unitree 모델을 받는다. 이미 복제해 둔 경우 저장소에서 `git pull --ff-only origin jsj` 후 같은 설치 명령을 실행한다. 다른 터미널을 열 때도 저장소 루트로 이동하고 `source simulation/.venv/bin/activate`를 실행한다.

RTX 3080에서는 MuJoCo를 기본으로 사용한다. 논문 저자의 InstinctLab 설치 조합은 Isaac Sim 5.1을 사용하며 NVIDIA가 명시한 최소 GPU는 RTX 4080, VRAM 16 GB다. 이 가이드의 기본 실험은 CPU에서 물리·보행 추론을 수행한다. 화면은 OpenGL, 창 없는 깊이 렌더링은 EGL을 사용한다. [NVIDIA 요구 사양](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html) · [InstinctLab](https://github.com/project-instinct/InstinctLab) · [Unitree RL Gym](https://github.com/unitreerobotics/unitree_rl_gym) · [Unitree MuJoCo](https://github.com/unitreerobotics/unitree_mujoco)

**Ubuntu 시뮬레이션 PC · 새로 설치한 데스크톱에서 NVIDIA 드라이버가 없을 때만**

```bash
sudo apt-get install -y ubuntu-drivers-common
ubuntu-drivers list
sudo ubuntu-drivers install
```

작업을 저장하고 시뮬레이션 PC를 재부팅한 뒤 위의 `nvidia-smi`로 RTX 3080과 드라이버가 표시되는지 확인한다. 이미 정상 동작하는 NVIDIA 드라이버는 그대로 사용한다. [Ubuntu 공식 그래픽 드라이버 설치](https://documentation.ubuntu.com/server/how-to/graphics/install-nvidia-drivers/)

## 2. 장면부터 열기

**Ubuntu 시뮬레이션 PC · 그래픽 데스크톱 터미널 · 저장소 루트**

```bash
python simulation/mujoco/terrain_depth.py --preview --terrain stairs \
  --steps 4 --step-height 0.15 --step-depth 0.35
```

MuJoCo 창에 29관절 G1과 설정한 계단이 나타난다. 처음에는 바깥에서 G1과 계단의 상대 위치를 볼 수 있다. **MuJoCo 창을 클릭하고 `H`**를 누르면 머리 카메라 시점으로 전환되고, 다시 누르면 바깥 시점으로 돌아간다. **D**로 깊이 영상을 켜거나 끄고, 바깥 시점에서는 마우스를 드래그해 장면을 돌리거나 휠로 확대한다. 정지 미리보기에서는 로봇이 걷지 않으며 측정 파일도 생성되지 않는다. `Q`로 창을 닫고 아래 명령으로 경사면도 확인할 수 있다.

```bash
python simulation/mujoco/terrain_depth.py --preview --terrain ramp --slope-deg 12
```

| 설정 | 단위와 의미 |
| --- | --- |
| `--steps 4` | 계단 단수 |
| `--step-height 0.15` | 한 단의 수직 높이(m) |
| `--step-depth 0.35` | 한 단의 수평 깊이(m) |
| `--slope-deg 12` | 오르막의 기울기(도) |

미리보기에서 정한 지형 옵션을 **깊이 측정과 보행 명령에도 그대로** 준다. 같은 조건에서 두 과정을 비교할 수 있다.

아래는 조작법을 보여 주려고 단높이 0.11 m, 디딤 깊이 0.29 m, 단수 3으로 바꿔 연 실제 MuJoCo 창이다. 왼쪽 위에 입력한 치수가, 왼쪽 아래에 D로 켠 머리 깊이가 표시된다.

![정지 장면에서 설정한 계단, G1, 머리 깊이 영상을 함께 보는 화면](docs/scene-preview.png)

## 3. 내 키로 평지 보행을 조종하고 상태 보기

**Ubuntu 시뮬레이션 PC · 터미널 1**

```bash
python simulation/teleop/walk.py --run-dir simulation/runs/keyboard-01
```

이 프로그램에서는 **명령을 실행한 터미널에 키를 입력**한다. MuJoCo 창에서 G1을 보면서 터미널에서 `i`로 전진, `,`로 후진, `j/l`로 회전한다. `k` 또는 Space는 정지, Ctrl+C는 정지 명령 후 종료다. 키 입력이 끊기면 마지막 입력 1초 후 목표 속도가 0이 된다. [전체 키 안내](teleop/README.md)

**Ubuntu 시뮬레이션 PC · 터미널 2 · 같은 저장소 루트**

```bash
source simulation/.venv/bin/activate
PYTHONPATH=src python -m simulation.monitoring --run-dir simulation/runs/keyboard-01
```

같은 PC에서 <http://127.0.0.1:8765/>를 열면 걸을 때의 관절 각도·각속도·구동 토크가 표시된다. 웹 서버를 Ctrl+C로 끝낸 뒤 같은 명령에 `--replay`를 붙이면 슬라이더로 기록을 재생한다. 시뮬레이션 보행 모델의 온도는 미제공이다. 실제 온도 화면을 확인할 때는 기존 G1 실측 로그를 불러온다. [모니터 가이드](monitoring/README.md)

## 4. 내 장면에서 머리 깊이 영상을 촬영하고 치수 읽기

**Ubuntu 시뮬레이션 PC · 저장소 루트**

```bash
MUJOCO_GL=egl python simulation/mujoco/terrain_depth.py --terrain stairs \
  --steps 4 --step-height 0.15 --step-depth 0.35 --run stairs-01
xdg-open simulation/runs/stairs-01/depth/depth_preview.png
PYTHONPATH=src python -m g1stairs.geometry view --runs-dir simulation/runs --run stairs-01 --map

MUJOCO_GL=egl python simulation/mujoco/terrain_depth.py --terrain ramp --slope-deg 12 --run ramp-01
cat simulation/runs/ramp-01/depth/comparison.json
```

`depth/scene_truth.json`은 장면을 **어떤 치수로 만들었는지**, `depth/comparison.json`의 `observed`는 **카메라가 본 깊이에서 얼마로 측정됐는지** 보여준다. 원본은 `depth/frames/000000.npy`이며, `depth/rgb.png`와 비교해 영상 속 손이나 가려진 단도 확인할 수 있다. 측정용 미리보기에서 밝을수록 가깝다. [깊이 영상과 측정값 읽는 방법](mujoco/README.md)

## 5. 논문 보행 정책을 직접 시작하고 깊이 입력 함께 보기

**Ubuntu 시뮬레이션 PC · 저장소 루트**

```bash
python simulation/policy/prepare.py
python simulation/policy/rollout.py --terrain stairs --steps 4 --step-height 0.15 --step-depth 0.35 \
  --speed 0.5 --viewer --show-depth --output simulation/runs/policy-stairs-01
```

MuJoCo 창이 **일시정지**로 열린다. 창을 클릭하고 **Space**를 누르면 보행 정책이 시작된다. 다시 Space를 누르면 멈춘다. 멈춘 상태에서 **N**을 눌러 한 제어 주기(0.02초)씩 진행할 수 있다. **Q**로 끝내거나 창을 닫는다. `--show-depth`를 주면 첫 스텝부터 정책에 실제로 들어간 최신 32×18 머리 깊이 영상이 왼쪽 아래에 표시된다. 걷기 시작하기 전에 깊이 입력을 한 장 확인하려면 **N**을 한 번 누른다. 정책의 정규화 영상은 밝을수록 멀다. `--speed`의 단위는 m/s이며 첫 1초는 목표 속도 0으로 자세를 잡는다. 평지 텔레옵의 `i` 같은 이동 키는 3단계에서 사용한다.

아래는 시작 직후 N을 한 번 누르고 멈춘 실제 화면이다. 왼쪽 위 0.020초는 물리를 한 스텝 진행한 시각이고, 왼쪽 아래 0.000초는 그 스텝 직전 정책에 들어간 깊이 영상의 시각이다.

![정책 한 스텝을 실행한 뒤 멈춘 MuJoCo 창과 왼쪽 아래 깊이 입력](docs/policy-viewer.png)

**같은 프로그램으로 언덕을 관찰하는 명령**

```bash
python simulation/policy/rollout.py --terrain ramp --slope-deg 12 \
  --speed 0.5 --viewer --show-depth --output simulation/runs/policy-ramp-01
```

이번 실행의 궤적·접촉은 `trajectory.csv`, 종료 사유는 창을 닫은 뒤 `result.json`에서 확인한다. 시작 전에 닫으면 `cancelled_before_start`, 진행 중 직접 닫으면 `viewer_closed`가 기록된다. 실험이 종료 조건에 도달하면 마지막 자세가 화면에 남아 관찰한 뒤 Q로 닫을 수 있다. 코스 입구 20 cm 앞에 도달하면 당시 정책 입력 8장을 `depth_approach.png`에, 마지막으로 사용한 입력은 `depth_last8.png`에 저장한다. 다음 실험에서는 `--output`에 새 이름을 준다. 카메라로 계단 치수를 측정하는 4단계와 달리, 이 정책은 깊이 영상·관절 상태·속도 명령에서 다음 관절 동작을 계산한다. [정책 옵션·기록·종료 판정](policy/README.md)

위 보행 프로그램은 논문 저자의 공개 ONNX를 Unitree 모델에 연결한 이 저장소의 실험 코드다. 저자가 배포한 공식 MuJoCo 환경과 전용 체크포인트도 별도로 실행할 수 있다. [공식 InstinctMJ 재생 가이드](policy/instinctmj-ko.md)

## 실행 문제

| 증상 | 확인할 항목 |
| --- | --- |
| 창이 열리지 않음 | Ubuntu 그래픽 데스크톱 터미널에서 실행하고 `echo "$DISPLAY"`를 확인한다. SSH 세션에서는 `--smoke`와 창 없는 정책 실험부터 실행한다. |
| 깊이 렌더링에서 EGL 초기화 오류 | `nvidia-smi`와 시스템 EGL 설치를 확인한다. 위 설치 명령의 Mesa 패키지를 갖춘 뒤 해당 측정 명령의 `MUJOCO_GL=egl`을 `MUJOCO_GL=osmesa`로 바꿔 소프트웨어 렌더링을 시험한다. |
| 기존 기록 경로 오류 | 명령의 `--run`, `--run-dir` 또는 `--output`에 새 이름을 준다. 이전 실험의 기록은 보존된다. |
| GUI는 뜨는데 키 입력에 반응하지 않음 | 평지 텔레옵은 터미널에 `i`를 입력한다. 지형 미리보기의 `H`와 정책 재생의 Space·N은 MuJoCo 창에 입력한다. |

설치 코드 자체의 점검 환경과 당시 기록은 [개발 환경 사전 점검](docs/development-check.md)에 따로 보관한다. 사용자 PC의 실험 기록은 해당 PC에서 지정한 실행 디렉터리에 생성된다.
