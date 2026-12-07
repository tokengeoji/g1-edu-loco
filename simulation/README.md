<!-- Author: Codex (IIC) -->
# 연구실 확장 MuJoCo 환경 · 보행과 머리 깊이 카메라

공식 보행 예제를 그대로 띄우려면 [Sim · Unitree 공식 MuJoCo 시작 가이드](../docs/sim/README.md)를 따른다. 아래는 별도 파일 `compose.mujoco.yaml`로 실행하는 연구실 확장 환경이다. 여기에 나오는 키보드 텔레옵, 모의 FSM, 계단·머리 카메라 명령은 이 확장 환경의 기능이다.

**시작할 때의 상태**는 G1과 지형을 띄워 관찰하는 것이다. 계단·언덕의 치수는 실험자가 정하고, 보행과 측정은 원하는 시점에 시작한다. 아래 명령의 치수와 속도는 변경할 수 있는 예시 입력값이다.

모든 명령은 **별도 Ubuntu 22.04 x86_64 시뮬레이션 PC (RAM 64 GB, RTX 3080)**에서 실행한다. 로봇 전원을 끈 상태에서도 실험할 수 있다. MuJoCo가 물리와 가상 카메라를 계산한다. 이 PC에서는 아래 Docker 환경을 사용한다. 호스트의 Python 가상환경에 설치하는 방법은 1절에 있다.

| 해볼 실험 | 사용하는 모델·입력 | 화면이나 기록에서 볼 항목 |
| --- | --- | --- |
| [키보드 보행](teleop/README.md) | Unitree 공개 12관절 평지 정책에 기존 텔레옵과 같은 키로 목표 속도 입력 | 전진·후진 변위, 정지, 키 입력 만료, Ctrl+C 종료 |
| [실시간 모니터와 로그 재생](monitoring/README.md) | 모의 관절 각도·각속도·토크를 기존 웹 화면에 표시 | 모의 기록 저장·표시. 실측 온도 표시를 시험하려면 기존 PC2 온도 기록을 재생 |
| [고정 자세에서 계단·언덕 측정](mujoco/README.md) | 29관절 G1 머리 위치에서 렌더링한 깊이 → 3차원 점 → 계단 치수 또는 경사각 | 터미널의 측정값, RGB·깊이 영상, 장면 설계값과의 오차 |
| [움직이는 로봇에서 논문 정책 평가](policy/README.md) | 머리와 함께 움직이는 가상 카메라의 깊이 이력과 몸 상태 → 공개 Stair ONNX → 29개 관절 목표 | 평지 이동, 경사로 상단 접촉, 계단 등반 또는 낙상. 정책이 본 깊이 8장, 궤적과 종료 원인을 기록 |
| [논문 저자들의 공식 MuJoCo 포팅](policy/instinctmj-ko.md) | InstinctMJ 전용 체크포인트·환경·GPU | 저자가 구성한 장면에서 GPU로 별도 재생 |

<a id="docker-sim"></a>

## Docker 시뮬레이터 시작

**시뮬레이션 PC의 준비 조건.** 이 구성은 Ubuntu 22.04 x86_64의 그래픽 데스크톱에서 검증했다. 호스트에는 Docker Engine과 Compose, NVIDIA 드라이버, NVIDIA Container Toolkit이 필요하다. `docker compose version`과 `nvidia-ctk cdi list`를 실행해 Compose와 `nvidia.com/gpu=0`을 확인한다. 터미널의 `echo "$DISPLAY"`에 현재 X11 디스플레이가 나와야 한다. 이미지의 실행 사용자는 UID 1000이다. 이 PC에서는 같은 UID의 데스크톱 계정이 X11 로컬 연결을 허용하며 Compose가 호스트 네트워크의 로컬 X11 소켓을 사용한다. [Docker 설치](https://docs.docker.com/engine/install/ubuntu/) · [NVIDIA CDI 설정](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html)

**처음 설치할 때** Ubuntu 데스크톱 터미널에서 아래 명령을 실행한다. 빌드는 Python 3.10의 시스템 환경에 MuJoCo 3.3.7, CPU PyTorch, ONNX Runtime, G1 모델, 두 보행 정책, 카메라 분석 도구와 예제를 설치한다. 첫 빌드에는 체크포인트를 받을 인터넷 연결이 필요하다. Compose를 시작하면 컨테이너가 평지의 MuJoCo 창을 열고 502로 기립한다.

```bash
git clone --branch jsj --single-branch https://github.com/tokengeoji/g1-edu-loco.git ~/g1-edu-loco-sim
cd ~/g1-edu-loco-sim
docker compose -f compose.mujoco.yaml up -d --build sim
```

**기존 체크아웃을 업데이트할 때** 실험 기록을 마친 뒤 Ubuntu 터미널에서 다음을 실행한다. `workspace/`는 PC 폴더에 저장되므로 이미지를 다시 빌드한 뒤에도 코드와 측정값을 열 수 있다. 시작 상태는 `g1 status`로, 창이 열리지 않았을 때 시작 오류는 `docker compose -f compose.mujoco.yaml logs sim`으로 확인한다.

```bash
cd ~/g1-edu-loco-sim
git pull --ff-only origin jsj
docker compose -f compose.mujoco.yaml up -d --build sim
docker compose -f compose.mujoco.yaml exec sim g1 status
```

**이미 설치된 PC에서 시뮬레이터 터미널 열기.** 아래는 Ubuntu 터미널에 입력한다. 컨테이너가 실행 중이면 둘째 줄만 입력한다. 새 세션은 평지에서 G1이 선 채로 입력을 기다린다. 창에는 사용자가 지정한 초기 모드 `FSM 502`가 표시된다. 이후에 연 터미널도 같은 창과 로봇 상태에 연결된다.

```bash
docker start jsj-g1-mujoco
docker exec -it jsj-g1-mujoco g1 terminal
```

### 같은 창에서 조작하기

**두 번째 Ubuntu 터미널**에서 다음 명령을 입력하면 현재 열린 로봇에 키보드가 연결된다. 로봇 앞에 창을 띄워 놓고 다른 터미널로 제어하고 싶을 때 쓰는 명령이다. 이미 컨테이너 셸에 들어가 있다면 `g1 teleop`만 입력한다.

```bash
docker exec -it jsj-g1-mujoco g1 teleop
```

| 텔레옵 터미널에 입력 | 동작 |
| --- | --- |
| `f` / `?` | 현재 모드 조회 / 키 메뉴 |
| `v` → `Enter` | 500 요청 수락. 조회값은 이전 FSM에 머문다. |
| `8` → `Enter` | 보행 모드 501 선택. 공개 12관절 보행 정책으로 이동한다. |
| `2` → `Enter` | 802 선택. 방향 입력을 수락하고 기립을 유지한다. |
| `i` / `,` / `j` / `l` | 501에서 전진 / 후진 / 좌회전 / 우회전 |
| `k` 또는 Space | 정지. 마지막 이동 입력이 끊겨도 1초 뒤 정지 |
| `b` → `Enter` | 시뮬레이터 기본 대기 502로 복귀 |
| `Ctrl+C` | 키보드 조작을 끝내고 터미널로 복귀 |

모드 키와 `Enter`는 4초 안에 차례로 누른다. 502는 이 시뮬레이터의 기본 대기 ID다. 12월 7일 실기체 키보드 시험에 맞춰 501에서만 방향 입력을 보행 정책에 전달한다. 실물 501의 허리 3축 제어와 802의 전용 보법은 해당 펌웨어에 있다. [실기체에서 확인한 501·802](../docs/teleop-802-501-comparison.md) · [Unitree SDK의 Start와 StopMove](https://github.com/unitreerobotics/unitree_sdk2/blob/aaf69cb56c9d5ed63d8b284008ec3a8ab999bec1/include/unitree/robot/g1/loco/g1_loco_client.hpp#L214-L240)

12월 7일, 이 12관절 MuJoCo 평지 모델에서 각 방향을 새 기립 자세에서 시험했다. 기본 배율로 2초간 0.1초마다 `i` 또는 쉼표를 반복 입력하고 `k`로 정지했다. 골반의 월드 x 변위는 501에서 각각 +0.501 m와 −0.467 m였다. 802에서는 두 시험 모두 −0.00019 m로 기립 중 미세한 변동만 있었다. 네 시험 모두 `k` 이후 속도 요청이 0이었고 넘어짐이 없었다. [29축 기본 시뮬레이터의 모드 구현](../docs/sim/reference.md#walk-ids) · [실기체에서 관찰한 결과](../docs/teleop-802-501-comparison.md)

**첫 번째 시뮬레이터 터미널**에서는 조종 중에도 현재 상태를 읽을 수 있다.

```bash
g1 fsm
g1 status
g1 health
```

### 무입력 밀림과 정지 응답 실험

첫 번째 시뮬레이터 터미널에서 `g1 record start manual-01`을 입력하고, 두 번째 터미널의 텔레옵으로 모드를 선택해 걷고 멈춘다. 첫 터미널에서 `g1 record stop`을 입력하면 PC의 `~/g1-edu-loco-sim/workspace/runs/manual-01/`에 명령 이벤트, 골반 궤적, 요약이 남는다. 실험마다 새 이름을 사용한다. 지형이나 모델을 바꿨을 때의 시작 자세 변화는 걷기로 이동한 거리에 합산하지 않는다.

같은 실험을 반복하려면 아래 예제를 **시뮬레이터 터미널**에서 실행한다. 매회 평지에서 무입력 5초, 전진 0.20 m/s 명령 3초, 정지 후 5초를 시뮬레이션 시간으로 측정한다. 시험 중에는 두 번째 터미널에서 이동 입력을 보내지 않는다.

```bash
python stand_walk_trial.py
python stand_walk_trial.py --idle policy
```

두 실행의 차이는 속도 입력이 없을 때 사용하는 제어기다. 기본 `stand`는 기립 제어기를, `policy`는 공개 보행 정책에 속도 0을 입력하는 원래 조건을 사용한다. `trial.json`의 `world_dx_m`과 `world_dy_m`는 각 구간의 실제 골반 변위(m)이며 목표 속도와 구분된다. 이 비교로 입력 만료·정지 응답과 무입력 밀림을 평가할 수 있다. 실물 501·802의 보행 성능을 비교하려면 해당 모드에서 얻은 기체 궤적이나 제조사 제어기가 추가로 필요하다.

같은 창에서 경사로나 계단 정책으로 바꿀 수 있다. `g1 terrain stairs`는 기본 4단 계단을 만든다. 치수를 바꾸려면 `g1 terrain stairs 6 0.12 0.30`처럼 단수·높이(m)·깊이(m)를 입력한다. 지형이나 로봇 모델을 바꾸면 시작 자세로 돌아간다. `pause`와 `resume`은 현재 자세에서 멈추고 재개한다.

```bash
g1 terrain ramp 12
g1 policy
g1 resume
g1 pause
```

MuJoCo 창에서 `H`는 머리 시점, `D`는 깊이 영상, `Q`는 창 닫기다. 터미널의 `exit`는 해당 셸을 닫는다. 시뮬레이터까지 종료할 때는 `g1 shutdown`을 사용한다. `g1 console`을 입력하면 `g1>` 프롬프트에서 `terrain flat`, `health`처럼 짧게 명령을 입력할 수 있다.

<a id="camera-inputs"></a>

### 현재 장면에서 카메라 입력 분석하기

**관측용 머리 카메라**는 모든 모드에서 로봇 자세를 따라 움직인다. MuJoCo 창에서 `H`로 RGB 시점, `D`로 깊이 미리보기를 본다. **29관절 계단 정책**은 장착 각도와 해상도가 다른 가상 카메라의 광축 깊이를 사용한다. 502 기립과 12관절 평지 텔레옵은 카메라를 입력으로 사용하지 않는다. 두 카메라 모두 MuJoCo 장면을 측정하며 물리 D435i의 결측·노이즈나 실측 장착 오차를 재현하지 않는다.

| 분석할 데이터 | 캡처할 때 저장하는 값 |
| --- | --- |
| 관측용 RGB와 깊이 | `rgb.png`는 424×240 RGB, `frames/000000.npy`는 같은 자세의 240행×424열 Z16 광축 깊이다. 1은 1 mm, 유효 범위는 0.2~5 m, 0은 무효다. `manifest.json`에 내부 파라미터, `calibration.json`에 광학 좌표에서 세계 좌표로의 변환이 있다. |
| 계단 정책의 전처리 전 깊이 | `policy_depth_m.npy`는 36행×64열의 `float32` 광축 깊이(m)다. 최근 추론 시각의 측정이며 광선과 물체의 교차점을 찾지 못했거나 너무 가까운 픽셀은 `NaN`이다. |
| 계단 정책에 전달한 입력 | `policy_input.npy`는 ONNX 인코더에 전달한 `float32[1,8,18,32]` 배열이다. 각 깊이 영상에서 위 18행·좌우 16열을 잘라내고 가우시안 필터를 적용한 뒤 2.5 m 기준으로 0~1로 정규화한다. 50 Hz로 관측하고 5주기 간격으로 8장을 선택한다. 정상적으로 이력이 쌓이면 0.7초를 담고, 처음에는 가장 오래된 자리를 첫 프레임으로 채운다. |

**컨테이너 실험 터미널**에서 현재 502 자세를 캡처하고 깊이의 유효 픽셀 수와 거리 분포를 확인한다. 한 번의 명령은 스냅숏 한 건을 저장한다. 이후 캡처에는 새 이름을 쓴다.

```bash
g1 camera capture head-01
python inspect_camera.py runs/head-01
```

**같은 터미널에서 계단 정책 입력을 확인할 때** 아래 명령을 순서대로 실행한다. 정책은 `g1 resume`부터 추론한다. 한두 걸음을 관찰한 뒤 `g1 pause`로 멈추면 같은 상태를 반복해 분석할 수 있다.

```bash
g1 terrain stairs
g1 policy
g1 resume
# 원하는 자세에서 아래 명령을 입력한다.
g1 pause
g1 camera capture stairs-01
python inspect_camera.py runs/stairs-01
```

결과는 PC의 `~/g1-edu-loco-sim/workspace/runs/stairs-01/depth/`에 남는다. `policy_frames.png`는 입력 8장을 오래된 순서로 배치하며 밝을수록 정규화 값이 크다. `capture.json`에는 관측용 영상의 시각과 가장 최근 추론에 사용한 8장의 시각이 각각 있다. 계단 정책은 물리 스텝 직전의 영상을 사용하므로 현재 자세를 촬영한 시각과 차이가 날 수 있다. Python 코드에서는 `SimClient().capture_camera("stairs-02")`로 같은 기록을 남길 수 있다. 다시 기본 502 대기로 돌아가려면 `g1 terrain flat` 후 `g1 walk`를 실행한다. [분석 예제](../workspace/inspect_camera.py) · [계단 정책 입력 처리](policy/rollout.py)

아래는 기본 4단 계단에서 시뮬레이션 1.000초에 멈춰 추출한 정책 입력이다. 8장의 시각은 0.280~0.980초였고 정규화한 입력값은 0.216~0.645였다.

![계단 제어기가 실제로 받은 깊이 프레임 8장과 각 관측 시각](docs/live-policy-input.png)

**관측용 깊이로 계단 치수를 측정할 때**는 실험 터미널에서 정지 장면을 캡처해 같은 저장소의 계단 분석기에 전달한다. `geometry/stairs.jsonl`에 깊이에서 추정한 치수가, `depth/scene_truth.json`에 장면을 만들 때 입력한 치수가 남는다.

```bash
g1 terrain stairs
g1 camera capture dimensions-01
python -m g1stairs.geometry measure --runs-dir /workspace/runs --run dimensions-01
```

### 내 Python 코드 실행하기

PC의 `~/g1-edu-loco-sim/workspace/`와 시뮬레이터 터미널의 `/workspace/`는 같은 폴더다. PC에서 파일을 편집하거나 추가한 뒤 터미널에서 바로 실행한다. [예제 first_walk.py](../workspace/first_walk.py)는 평지에서 2초간 전진 속도를 갱신한 뒤 정지한다.

```bash
python first_walk.py
```

자신의 스크립트에서는 `from simulation.session.client import SimClient`와 `sim = SimClient()`로 현재 창에 연결한다. `sim.health()`는 관절 상태, `sim.status()`는 위치·지형·모드를 반환한다. 보행 중 `sim.move(vx, vy, yaw)`에 주는 단위는 m/s, m/s, rad/s다. 마지막 속도 입력은 1초 뒤 만료된다. 이 API는 컨테이너 내부의 Unix 소켓을 사용한다. 실제 로봇의 Unitree DDS 통신이나 펌웨어 FSM을 사용하는 프로그램은 시뮬레이션용 제어 호출로 연결해야 한다.

### 개별 실험을 파일로 기록하기

아래는 별도 보행 실험을 열고 기록하거나 재생하는 명령이다. 현재 창의 관절 상태를 즉시 볼 때는 위의 `g1 health`를 사용한다. 실험을 기록할 때는 서로 다른 Ubuntu 터미널에서 두 명령에 같은 경로를 지정하고, 다음 실험에서는 `walk-01`을 새 이름으로 바꾼다.

```bash
# 터미널 1 · 이 터미널에 i 전진, 쉼표 후진, j/l 회전, k 정지, Ctrl+C 종료
docker exec -it jsj-g1-mujoco g1 teleop --run-dir simulation/runs/walk-01
```

```bash
# 터미널 2 · 같은 보행의 관절 상태 확인
docker exec -it jsj-g1-mujoco g1 health --run-dir simulation/runs/walk-01
```

평지에서는 실기체 텔레옵의 키 처리·속도 제한·입력 만료 로직을 사용하고, 목표 속도를 Unitree 12관절 평지 정책에 전달한다. `g1 health`는 모델이 계산한 관절 속도와 토크를 표시한다. 이 모델에는 모터·IMU 온도 센서와 배터리 모델이 없어 해당 값은 **미제공**으로 표시된다. 같은 기록을 웹으로 보려면 `docker exec -it jsj-g1-mujoco g1 monitor --run-dir simulation/runs/walk-01`을 실행하고 이 PC에서 <http://127.0.0.1:8765/>를 연다.

**온도 경보 시험과 실측 기록 재생.** 다음 명령은 두 센서값 72°C와 81°C를 직접 입력해 실기체 모니터와 같은 C++ 판정 코드에서 `DANGER`가 나오는지 시험한다. 기본 고온 경고는 70°C, 위험은 80°C다. [실기체 모니터와 저온 기준](../src/g1_health_monitor/README.md)

```bash
docker exec jsj-g1-mujoco g1 health --check-temperature 72 81
```

PC2에서 수집한 `walk-01/state/manifest.json`과 `samples.jsonl`이 있다면 아래처럼 전체 실험 디렉터리를 복사해 저장 당시의 온도·경보를 확인한다. 첫 줄의 경로는 이 PC에 저장한 기록 경로로 바꾼다.

```bash
docker cp ~/g1-recordings/walk-01 jsj-g1-mujoco:/tmp/pc2-walk-01
docker exec jsj-g1-mujoco g1 health --replay /tmp/pc2-walk-01
```

**계단 정책 실행.** 창에서 `Space`로 시작·일시정지하고 `N`으로 한 주기씩 진행한다. `--output`을 주면 29관절 상태도 기록하므로 두 번째 터미널에서 같은 경로로 `g1 health --run-dir` 또는 `g1 monitor --run-dir`을 사용할 수 있다.

```bash
docker exec -it jsj-g1-mujoco g1 policy --terrain stairs --viewer --show-depth --output simulation/runs/stairs-01
```

실험 기록은 컨테이너의 `/opt/g1/simulation/runs`에 쌓인다. `docker stop jsj-g1-mujoco`와 `docker start jsj-g1-mujoco` 사이에는 기록이 유지된다. 업데이트로 컨테이너를 교체하기 전에는 `docker cp jsj-g1-mujoco:/opt/g1/simulation/runs ./`로 보관한다. 셸은 `docker exec -it jsj-g1-mujoco bash`, 전체 명령 목록은 `docker exec jsj-g1-mujoco g1 --help`로 연다.

## 1. Ubuntu 호스트에 직접 설치하는 경우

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
