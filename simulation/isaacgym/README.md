<!-- Author: Codex (IIC) -->
# Isaac Gym에서 G1 실행하기

기본 Docker Compose는 NVIDIA Isaac Gym Preview 4의 GPU PhysX에서 Unitree G1 29관절 모델 한 대를 실행한다. 기본 보행기는 Unitree RL Lab이 공개한 G1 29DoF 속도 추종용 `velocity/v0/exported/policy.onnx`다. ONNX Runtime이 CPU에서 한 로봇을 추론하고, PhysX가 GPU에서 관절과 접촉을 계산한다. 독립 터미널들이 같은 로봇에 연결된다. [공개 가중치](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0/exported/policy.onnx) · [원본 배포 설정](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0/params/deploy.yaml) · [물리 모델](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/g1_description/g1_29dof.urdf)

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

**허리 요·롤·피치는 모든 모드에서 물리적으로 가동된다.** 502 기립에서는 토크가 자세를 지지한다. 보행 입력을 주면 공개 전신 정책이 다리 12축, 허리 3축, 팔 14축의 목표각을 출력한다. 500·501·802는 시뮬레이터에서 같은 체크포인트를 선택한다. Unitree는 이 파일을 연구용 속도 추종 정책으로 배포하며, 실기체 출고 펌웨어 501과 같은 가중치인지는 확인되지 않았다. ONNX의 SHA-256은 `610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f`다. 물리 주기는 5 ms, 정책 주기는 20 ms다.

**실기체의 예전 `--waist-3dof` 옵션**은 허리 3축 기체임을 운영자가 확인했다는 뜻이었다. 예전 텔레옵은 이 옵션을 생략하면 501 선택과 501에서의 이동 명령을 차단했다. 현재 PC2 텔레옵은 물리 고정구 제거와 Explore 앱 잠금 해제를 확인한 뒤 `8` → `Enter`로 501을 선택하고, 예전 옵션은 명령줄 호환용으로 받는다. 시뮬레이터는 별도 옵션 없이 세 허리 관절을 사용한다. [옵션 변경과 실기체 운용 조건](../../docs/teleop-802-501-comparison.md#허리-잠금과-3자유도-옵션)

**컨테이너 실험 셸**에서 `g1 waist`로 허리 세 축 측정각(rad)을 읽는다. 502 기립에서 `g1 waist 0.20 0.05 -0.05`로 요·롤·피치 목표각(rad)을 지정하고, `g1 waist 0 0 0`으로 중립을 요청한다. 보행 중에는 공개 정책이 세 축의 목표각을 낸다.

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

아래는 같은 6단 계단 앞에서 502 기립 중 허리 목표각만 바꿔 얻은 머리 카메라의 RGB와 깊이다. 왼쪽은 중립, 오른쪽은 허리 요·롤·피치가 실제로 회전한 자세다. 시야와 유효 깊이 영역이 함께 바뀐다.

![허리 중립과 회전 자세에서 얻은 6단 계단의 머리 RGB·깊이 비교](waist-camera-comparison.png)

**정책 입력은 480개다.** 한 시점의 몸체 각속도 3개, 중력 방향 3개, 목표 속도 3개, 29축 관절 위치·속도·직전 동작 각 29개로 96개를 구성한다. 원본 순서대로 항목별 최근 5개 시점을 쌓아 29축 목표각을 계산한다. 머리 RGB·깊이는 별도 인식·측정 코드에서 읽는다. 이 속도 추종 정책으로 계단에 접근할 수 있으나, 등반 성능은 별도 실험 대상이다. [Unitree 관측 항목과 관절 순서](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0/params/deploy.yaml)

**명령과 궤적을 함께 비교하려면** 실험 셸에서 `g1 record start trial-01`을 실행하고 텔레옵에서 전진·정지를 입력한다. `g1 record stop`을 실행하면 `/workspace/runs/trial-01/`에 모드·명령 이벤트, 모의 골반 궤적, 허리 3축의 목표각·측정각(rad)과 요약이 남는다. 새 실험에는 새 이름을 사용한다. 관절 위치·속도·토크는 `g1 health`로 읽을 수 있으며 실제 모터 온도와 배터리 값은 이 모델이 제공하지 않는다.

실기체 온도 경보를 시험하려면 같은 셸에서 `g1 health --check-temperature 72 81`로 두 시험값(°C)을 입력한다. `g1 health --replay /workspace/runs/실측기록이름`은 저장한 PC2 측정값을 연구실 C++ 경보 기준으로 판정한다.

## Unitree 원본 학습 및 재생

**컨테이너 실험 셸**에서 아래 첫 명령으로 학습할 수 있다. 학습 결과는 공유 폴더 `/workspace/runs/isaacgym-training/`에 남는다. 두 번째 명령은 학습 후 해당 실험 폴더에서 체크포인트를 찾아 Unitree의 재생 창을 연다. 이 두 명령은 원본 RL Gym의 다리 12축 학습 과제다. 예전 기본 보행기는 그 저장소의 공개 `motion.pt`(47개 입력, 12개 출력)를 사용했다. 현재 텔레옵 세션은 위의 사전 학습된 RL Lab 29축 ONNX를 바로 읽는다. [Unitree Train·Play 사용법](https://github.com/unitreerobotics/unitree_rl_gym#-user-guide)

```bash
cd /opt/unitree_rl_gym
python legged_gym/scripts/train.py --task=g1 --headless --num_envs=64
python legged_gym/scripts/play.py --task=g1 --num_envs=1
```

**Ubuntu 터미널**에서 `cd ~/g1-edu-loco-sim && docker compose stop`을 실행해 시뮬레이터를 종료한다. 공유 폴더의 코드와 기록은 다음 실행에서 이어서 사용할 수 있다.
