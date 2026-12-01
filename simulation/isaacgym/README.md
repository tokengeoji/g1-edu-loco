<!-- Author: Codex (IIC) -->
# Isaac Gym에서 G1 실행하기

이 저장소의 기본 Compose는 NVIDIA Isaac Gym Preview 4에서 Unitree RL Gym의 `g1` 환경 한 개를 실행한다. 기본 체크포인트는 Unitree가 배포한 `deploy/pre_train/g1/motion.pt`다. 시뮬레이션 PC의 RTX 3080에서 PhysX와 PyTorch를 실행하며, 실험 터미널과 키보드 텔레옵은 같은 로봇에 연결된다. [Unitree 공식 저장소](https://github.com/unitreerobotics/unitree_rl_gym) · [Unitree RL Gym 가이드](https://support.unitree.com/home/en/rl_gym) · [기준으로 사용한 소스 버전](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b)

## 설치 및 시작

**Ubuntu 시뮬레이션 PC의 데스크톱 터미널**에서 실행한다. 이 구성은 x86_64, Docker Engine과 Compose, NVIDIA 드라이버, NVIDIA Container Toolkit의 CDI 장치 `nvidia.com/gpu=0`, 현재 사용자가 접근 가능한 X11 디스플레이를 사용한다. 컨테이너 사용자의 UID는 1000이다. 새 PC에서는 `nvidia-ctk cdi list`, `docker compose version`, `echo "$DISPLAY"`로 이 세 가지를 확인한다. 이미지에는 Ubuntu 20.04, 시스템 Python 3.8, PyTorch 2.3.1/CUDA 12.1, Isaac Gym Preview 4, Unitree RL Gym, rsl_rl v1.0.2가 들어간다. [Unitree 설치 가이드](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/doc/setup_en.md) · [Docker 설치](https://docs.docker.com/engine/install/ubuntu/) · [NVIDIA CDI 설정](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html)

**처음 설치하는 PC**에서는 NVIDIA 아카이브에서 이용 조건을 확인하고 `IsaacGym_Preview_4_Package.tar.gz`를 다운로드한다. 아래 명령은 파일이 `~/Downloads`에 있는 경우다. 기존 체크아웃에서는 복제 명령을 건너뛰고 해당 폴더에서 `git pull --ff-only origin jsj`로 업데이트한다. Docker 빌드가 로컬에서만 SDK 파일을 읽는다. [NVIDIA 공식 다운로드](https://developer.nvidia.com/isaac-gym/download)

```bash
git clone --branch jsj --single-branch https://github.com/tokengeoji/g1-edu-loco.git ~/g1-edu-loco-sim
cd ~/g1-edu-loco-sim
mkdir -p simulation/vendor/isaacgym-sdk
cp ~/Downloads/IsaacGym_Preview_4_Package.tar.gz simulation/vendor/isaacgym-sdk/
docker compose up -d --build
```

**이미 설치한 이 PC**에서는 아래 명령으로 다시 시작한다. PyTorch와 Isaac Gym의 연동 모듈도 이미지를 빌드할 때 컴파일한다. `docker compose logs -f isaacgym`에서 `Isaac Gym ready`를 확인한 뒤 터미널에서 `Ctrl+C`로 로그 보기를 끝낼 수 있다.

```bash
cd ~/g1-edu-loco-sim
docker compose up -d
docker compose logs --tail 15 isaacgym
```

**창을 띄우지 않고 시작하려면** Ubuntu 터미널에서 `G1_HEADLESS=1 docker compose up -d`를 사용한다. 백그라운드에서도 같은 GPU에서 물리와 카메라가 동작한다. 준비된 로봇을 보고 싶을 때 `docker exec jsj-g1-isaacgym g1 viewer`로 현재 자세를 표시한다. `docker exec jsj-g1-isaacgym g1 viewer hide`로 창을 숨기면 같은 실험을 계속하면서 다시 열 수 있다. 창의 × 버튼으로 완전히 닫은 뒤 다시 열 때는 해당 지형의 502 시작 자세로 돌아간다.

## 실험 셸과 키보드 조종

**첫 번째 Ubuntu 터미널**에서 실험 셸을 연다. `/workspace`는 이 PC의 `~/g1-edu-loco-sim/workspace`와 연결되어 있다. 이 셸에서 `g1 status`로 엔진, 모드, 골반 위치와 목표 속도를 확인한다.

```bash
docker exec -it jsj-g1-isaacgym g1 terminal
```

**두 번째 Ubuntu 터미널**에서 키보드를 연결한다. `f`는 현재 모드, `?`는 키 목록이다.

```bash
docker exec -it jsj-g1-isaacgym g1 teleop
```

**첫 전진은 `8` → `Enter` → `i`로 한다.** 시작 시 표시되는 502는 이 시뮬레이터에서 정한 기립 대기 번호다. `8`을 한 번 누르고 4초 안에 `Enter`를 눌러 모의 FSM 501을 선택한다. `f`로 501을 확인한 뒤 `i`를 길게 누른다. 연구실 G1에서는 11월 26일 운영자가 501에서 양발을 나란히 둔 상태로 키보드 정면 출발을 확인했다. `v`는 공식 SDK의 일반 보행(500)을 선택하는 키다. [실기체 전진 실험 기록](../../docs/teleop-802-501-comparison.md) · [실기체 텔레옵 키 설정](../../src/g1_teleop/control.py)

| 텔레옵 터미널에 입력 | 동작 |
| --- | --- |
| `8`, 4초 안에 `Enter` | 502 기립 대기에서 모의 501 보행으로 전환 |
| `i` 길게 누르기 / `,` | 전진 / 후진 |
| `j` / `l` | 좌회전 / 우회전 |
| `k` 또는 스페이스 | 정지. 마지막 이동 입력이 끊겨도 1초 후 속도 명령 만료 |
| `b`, `Enter` | 502 기립 대기로 복귀 |
| `v`, `Enter` / `2`, `Enter` | 모의 500 일반 보행 / 802 Run 선택 |

**이 모델의 허리 구동 자유도는 0개다.** 양쪽 다리의 12개 관절을 구동하며, 몸통은 골반에 고정돼 있다. 500·501·802는 모두 같은 공개 체크포인트로 걷는다. 따라서 501을 선택해도 실기체 허리의 요·롤·피치 제어는 재현되지 않는다. 물리 주기는 5 ms, 제어 주기는 20 ms다. [Unitree 모델의 허리 관절](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/g1_description/g1_12dof.urdf#L443) · [Unitree G1 설정](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_config.py)

**실기체의 예전 `--waist-3dof` 옵션**은 허리 3축 기체임을 운영자가 확인했다는 뜻이었다. 예전 텔레옵은 이 옵션을 생략하면 501 선택과 501에서의 이동 명령을 차단했다. 현재 PC2 텔레옵은 물리 고정구 제거와 Explore 앱 잠금 해제를 확인한 뒤 `8` → `Enter`로 501을 선택하고, 예전 옵션은 명령줄 호환용으로 받는다. 시뮬레이터에도 허리 잠금을 해제하는 명령은 없다. [옵션 변경과 실기체 운용 조건](../../docs/teleop-802-501-comparison.md#허리-잠금과-3자유도-옵션)

**컨테이너 실험 셸**에서 `python first_walk.py`는 모의 501로 2초간 전진하고 정지한다. `python stand_walk_trial.py`는 같은 모드에서 대기·전진·정지 구간을 기록한다. 일반 보행 500 입력을 비교하려면 각 명령에 `--fsm 500`을 붙인다.

## 지형, 카메라, 실험 기록

**컨테이너 실험 셸**에서 `g1 terrain flat`, `g1 terrain stairs`, `g1 terrain ramp`로 지형을 선택한다. 로봇은 선택한 코스의 시작 자세로 돌아간다. 기본 코스는 같은 장면에서 전환한다. 새 치수를 지정하면 PhysX가 충돌 형상을 먼저 준비하도록 장면을 다시 만들며, 연결한 터미널과 창 표시 여부는 유지한다. 예를 들어 `g1 terrain stairs 6 0.12 0.30`은 단높이 12 cm·디딤 깊이 30 cm인 6단 계단을, `g1 terrain ramp 18`은 18° 경사로를 만든다. 기본 계단은 4단, 단높이 0.15 m, 디딤 깊이 0.35 m이며 기본 경사로는 12°다. 각 코스의 실제 충돌 형상 위에서 낙상이나 정지 응답을 관찰할 수 있다.

```bash
g1 terrain stairs
g1 camera capture isaac-stairs-01
python inspect_camera.py runs/isaac-stairs-01
python -m g1stairs.geometry measure --runs-dir /workspace/runs --run isaac-stairs-01
g1 health
```

`g1 camera capture`는 머리 위치에 붙인 **Isaac Gym 가상 센서**에서 동시에 읽은 RGB·광축 깊이 한 쌍을 저장한다. `runs/isaac-stairs-01/depth/rgb.png`는 424×240 색상 영상이고, `frames/000000.npy`는 같은 크기의 깊이 배열이다. 깊이의 단위는 mm, 유효 범위는 0.2~5 m, 0은 무효다. 내부 파라미터는 센서의 투영 행렬에서, 광학 좌표→세계 좌표 변환은 캡처 시각의 뷰 행렬에서 얻는다. 각각 `manifest.json`과 `calibration.json`에 남는다. 장착 위치와 아래쪽 28° 기울기는 가상 실험 설정이다.

아래 영상은 6단 계단 앞에서 Isaac Gym 머리 센서로 캡처한 것이다. 같은 시각의 깊이 영상에서 구한 단높이 중앙값은 12.0 cm, 모서리 간 수평 거리 중앙값은 29.1 cm였다. 장면 설정값은 각각 12 cm와 30 cm였다.

![Isaac Gym에서 G1의 머리 카메라로 본 6단 계단과 로봇의 손](head-stairs.png)

**이 G1 체크포인트의 입력**은 몸체 각속도 3개, 중력 방향 3개, 목표 속도 3개, 관절 위치와 속도 각 12개, 이전 동작 12개, 보행 위상 2개로 총 47개다. 카메라는 사용자 인식·측정 코드에서 읽을 수 있으며 이 보행 네트워크에는 들어가지 않는다. 계단 형상 위를 걷게 해도 같은 체크포인트가 작동한다. [Unitree 관측 구성 코드](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_env.py)

**명령과 궤적을 함께 비교하려면** 실험 셸에서 `g1 record start trial-01`을 실행하고 텔레옵에서 전진·정지를 입력한다. `g1 record stop`을 실행하면 `/workspace/runs/trial-01/`에 모드·명령 이벤트, 실제 골반 궤적과 요약이 남는다. 새 실험에는 새 이름을 사용한다. 관절 위치·속도·토크는 `g1 health`로 읽을 수 있으며 실제 모터 온도와 배터리 값은 이 모델이 제공하지 않는다.

실기체 온도 경보를 시험하려면 같은 셸에서 `g1 health --check-temperature 72 81`로 두 시험값(°C)을 입력한다. `g1 health --replay /workspace/runs/실측기록이름`은 저장한 PC2 측정값을 연구실 C++ 경보 기준으로 판정한다.

## Unitree 원본 학습 및 재생

**컨테이너 실험 셸**에서 아래 첫 명령으로 학습할 수 있다. 학습 결과는 공유 폴더 `/workspace/runs/isaacgym-training/`에 남는다. 두 번째 명령은 학습 후 해당 실험 폴더에서 체크포인트를 찾아 Unitree의 재생 창을 연다. 기본 텔레옵 세션은 이미지에 포함한 배포용 TorchScript를 곧바로 읽으므로 사전 학습이 필요하지 않다. [Unitree Train·Play 사용법](https://github.com/unitreerobotics/unitree_rl_gym#-user-guide)

```bash
cd /opt/unitree_rl_gym
python legged_gym/scripts/train.py --task=g1 --headless --num_envs=64
python legged_gym/scripts/play.py --task=g1 --num_envs=1
```

**Ubuntu 터미널**에서 `cd ~/g1-edu-loco-sim && docker compose stop`을 실행해 시뮬레이터를 종료한다. 공유 폴더의 코드와 기록은 다음 실행에서 이어서 사용할 수 있다.
