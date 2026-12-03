<!-- Author: Codex (IIC) -->
# Sim · Unitree 공식 MuJoCo에서 G1 보행 보기

Ubuntu 데스크톱에서 **`jsj-g1-mujoco-official` 컨테이너 한 개**를 작업 환경으로 쓴다. 컨테이너 안에서 `g1-play`를 입력하면 Unitree의 공개 보행 정책으로 G1이 평지를 걷는다. 코드를 편집하거나 다른 터미널을 열 때도 같은 컨테이너를 사용한다. [Unitree 공식 G1 실행 예제와 영상](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/README.md#3-sim2sim-mujoco)

## 이 PC에서 바로 실행

**1. Ubuntu 데스크톱 터미널 · 처음 한 번 작업 환경 준비**

```bash
cd ~/g1-edu-loco-sim
./simulation/mujoco/official/setup-container.sh
```

처음 실행하면 이미지를 빌드하고 컨테이너를 만든다. 다음에 같은 스크립트를 실행하면 기존 작업 컨테이너를 사용하며, 멈춰 있으면 시작한다. 준비만 하면 컨테이너는 셸 접속을 기다린다.

**2. Ubuntu 데스크톱 터미널 · 작업할 때마다 같은 컨테이너 접속**

```bash
docker exec -it jsj-g1-mujoco-official bash
```

**3. 컨테이너 안에서 · 보행 예제 실행**

```bash
g1-play
```

G1은 키 입력 없이 전진 목표 **0.5 m/s**를 받는다. **60초**가 지나거나 창을 닫으면 재생이 끝나고 같은 셸로 돌아온다. 다시 보려면 `g1-play`를 반복한다. 프로그램을 실행하는 동안 다른 작업을 하려면 두 번째 Ubuntu 터미널에서 2번 명령을 실행한다. 두 셸은 같은 파일과 프로세스를 보며, `g1-play`는 한 번에 뷰어 하나만 연다. [공식 G1 설정값](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/deploy_mujoco/configs/g1.yaml) · [종료 조건과 제어 루프](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/deploy_mujoco/deploy_mujoco.py)

**작업 파일**은 컨테이너의 `/workspace`에 둔다. 호스트의 `~/g1-edu-loco-sim`과 같은 디렉터리이므로 호스트 편집기에서 저장하면 컨테이너에서 즉시 읽을 수 있다. 예를 들어 호스트 저장소에 `my_test.py`를 저장했다면 컨테이너에서 `python /workspace/my_test.py`로 실행한다. 공식 예제 소스와 가중치는 이미지의 `/opt/unitree_rl_gym`에 있다.

**작업 종료와 재개.** 셸에서 `exit`하면 해당 터미널만 닫힌다. 컨테이너까지 멈추려면 작업을 끝낸 뒤 호스트에서 `docker stop jsj-g1-mujoco-official`을 실행한다. 다음 작업 때는 아래 두 줄이면 된다.

```bash
docker start jsj-g1-mujoco-official
docker exec -it jsj-g1-mujoco-official bash
```

## 새 PC에 설치

x86-64 Linux 데스크톱, Git, Docker Engine, X11 또는 XWayland가 필요하다. 이미지를 처음 만들 때는 인터넷에 연결한다. Docker 이미지를 Python 환경으로 쓰므로 패키지는 이미지에 직접 설치한다. 작업 컨테이너는 호스트 사용자의 UID·GID로 실행하고 네트워크는 분리한다. [Docker Engine 설치](https://docs.docker.com/engine/install/ubuntu/) · [프로젝트 Dockerfile](../../simulation/mujoco/official/Dockerfile)

**Ubuntu 데스크톱 터미널**

```bash
git clone --branch jsj https://github.com/tokengeoji/g1-edu-loco.git ~/g1-edu-loco-sim
cd ~/g1-edu-loco-sim
./simulation/mujoco/official/setup-container.sh
docker exec -it jsj-g1-mujoco-official bash
```

컨테이너 셸이 열리면 `g1-play`로 첫 재생을 시작한다. [컨테이너 준비 스크립트](../../simulation/mujoco/official/setup-container.sh)

### 기존 설치 갱신

기존 `jsj` 체크아웃의 호스트 터미널에서 `git pull --ff-only origin jsj`를 실행하면 최신 프로젝트 파일이 `/workspace`에 반영된다. 소스 파일만 갱신할 때는 컨테이너를 계속 사용할 수 있다.

옛날 컨테이너와 이름이 충돌하거나 이미지의 설치 패키지를 새 버전으로 바꿀 때는 진행 중인 작업을 먼저 마친다. 호스트에서 `docker inspect --format '{{json .Mounts}}' jsj-g1-mujoco-official`과 `docker diff jsj-g1-mujoco-official`로 마운트와 변경 파일을 확인하고 컨테이너 내부에만 저장한 작업을 백업한다. 기존 컨테이너를 보관할 때는 아래처럼 멈추고 사용하지 않는 이름으로 변경한 뒤, 새 작업 컨테이너를 준비한다.

```bash
docker stop jsj-g1-mujoco-official
docker rename jsj-g1-mujoco-official "jsj-g1-mujoco-backup-$(date +%Y%m%d-%H%M%S)"
cd ~/g1-edu-loco-sim
./simulation/mujoco/official/setup-container.sh
```

## GPU 렌더링과 성능 확인

준비 스크립트는 NVIDIA CDI를 사용할 수 있는 PC에서 모든 NVIDIA GPU를 컨테이너에 전달한다. 연구실 PC에서는 RTX 3080이 MuJoCo 창을 그리고, 공개 예제의 물리 계산과 보행 정책 추론은 CPU에서 실행된다. 작성한 PyTorch 코드에서는 CUDA 12.1을 사용할 수 있다. NVIDIA CDI가 없는 PC에서는 소프트웨어 렌더링을 사용한다. CPU 및 메모리 사용량에는 별도의 Docker 상한을 두지 않는다. `/dev/shm`의 크기 상한은 호스트 메모리 용량에 맞춘다.

이 PC의 논리 CPU 32개와 시스템 메모리 62.5 GiB는 데스크톱 및 다른 작업과 공유한다. 공유 메모리도 사용한 만큼만 할당된다. 다른 컨테이너의 실제 사용량은 호스트에서 `docker stats --no-stream`으로 확인한다. 2026년 12월 3일 점검 당시 Isaac Gym은 종료돼 있었고, 대기 중인 RPL·SDK·이전 심 컨테이너 세 개의 메모리는 합계 약 63 MiB, 각각의 CPU는 0.01% 이하였다. [Docker 자원 제한](https://docs.docker.com/engine/containers/resource_constraints/) · [NVIDIA CDI](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html)

**이 PC에서 측정한 렌더링 시간.** 2490×1376 해상도에서 같은 G1 장면을 화면에 표시하지 않고 3프레임 예열 후 12프레임을 그렸다. 프레임당 렌더링 시간의 중앙값은 CPU 소프트웨어 렌더러 `llvmpipe`에서 **251 ms**, RTX 3080에서 **0.80 ms**였다. 이 수치는 OpenGL 그리기가 끝날 때까지의 시간이다. 실제 뷰어의 프레임 속도에는 물리 계산, 정책 추론과 화면 표시도 영향을 준다.

**Ubuntu 호스트**에서 `docker stats --no-stream`으로 실행 중인 컨테이너의 CPU·메모리 사용량을 확인한다. **작업 컨테이너 안**에서는 아래 명령으로 PyTorch가 보는 GPU를 확인할 수 있다.

```bash
python -c 'import torch; print("PyTorch", torch.__version__, "CUDA", torch.version.cuda, "GPU count", torch.cuda.device_count())'
```

## Unitree 설치 안내와 이 이미지의 차이

Unitree의 설치 문서는 Isaac Gym에서 정책을 학습하고 MuJoCo와 실기체에 배포하는 전체 과정을 다룬다. 이 프로젝트의 기본 이미지는 그중 **Sim2Sim에서 공개 G1 정책을 재생하는 단계**를 실행한다. Docker 패키징은 연구실에서 구성했다. [Unitree 설치 안내](https://support.unitree.com/home/en/rl_gym/setup) · [사용한 커밋의 공식 설치 문서](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/doc/setup_en.md) · [공식 MuJoCo 실행 명령](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/README.md#3-sim2sim-mujoco)

| 항목 | Unitree 전체 설치 안내 | 이 PC의 MuJoCo Docker 이미지 |
| --- | --- | --- |
| 운영체제·환경 | Ubuntu 18.04 이상 권장, Conda에 Python 3.8 설치 권장 | Ubuntu 20.04.6, Python 3.8.10. 컨테이너가 환경을 격리한다. |
| GPU·PyTorch | NVIDIA GPU, 드라이버 525 이상 권장. PyTorch 2.3.1, CUDA 12.1, torchvision 0.18.1, torchaudio 2.3.1 설치 | CUDA 12.1용 PyTorch 2.3.1을 설치한다. 공식 스크립트는 CPU에서 공개 정책을 추론하며 torchvision·torchaudio는 사용하지 않는다. |
| 학습 | Isaac Gym 설치 후 1,080개 공 예제로 확인. 강화학습에는 rsl_rl v1.0.2 사용 | 보행 재생은 MuJoCo 3.2.3이 담당한다. Isaac Gym과 rsl_rl은 [별도 학습 이미지](../../simulation/isaacgym/README.md)에 있다. |
| Unitree 코드 | 저장소를 내려받아 `pip install -e .`로 전체 패키지 설치 | 원본 커밋을 그대로 내려받고 `PYTHONPATH`로 읽는다. 재생에 쓰는 NumPy 1.20.0, MuJoCo 3.2.3과 PyYAML을 설치한다. [공식 패키지 의존성](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/setup.py) |
| 실기체 통신 | 실기체 저수준 정책 배포 시 `unitree_sdk2_python` 선택 설치 | 기본 MuJoCo 컨테이너에는 로봇 통신 SDK나 네트워크 연결이 필요하지 않다. 실기체의 보행·카메라 조작은 [Real 가이드](../real/README.md)를 따른다. |

## 창이 뜨지 않을 때

로그인한 Ubuntu 그래픽 데스크톱의 터미널에서 `echo "$DISPLAY"`로 X11 디스플레이가 지정됐는지 확인한다. `g1-play`는 오류 메시지를 실행한 셸에 표시한다. X11이 `Authorization required` 또는 `Failed to open display`를 출력하면 호스트의 그래픽 터미널에서 현재 로컬 계정에만 표시 권한을 준 뒤 컨테이너 안에서 `g1-play`를 다시 실행한다.

```bash
xhost "+SI:localuser:$(id -un)"
```

이번에 추가한 권한은 재생을 끝낸 뒤 같은 터미널에서 `xhost "-SI:localuser:$(id -un)"`로 회수할 수 있다.

## 어떤 모델과 가중치가 동작하나

Unitree가 `/opt/unitree_rl_gym`에서 안내하는 원본 명령은 `python deploy/deploy_mujoco/deploy_mujoco.py g1.yaml`이다. Unitree RL Gym 커밋 `276801e46c5d433564f24658bac64f254b7d2d4b`와 해당 배포본이 지정한 MuJoCo 3.2.3을 사용한다. [공식 의존성](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/setup.py)

컨테이너 안에서 `g1-play`를 입력하면 Docker 실행기가 원본 스크립트에 같은 `g1.yaml`을 전달한다. 재생이 끝나면 렌더링 스레드가 창을 닫을 때까지 기다린 뒤 Python을 종료한다. 이 순서는 Linux에서 MuJoCo 3.2.3 창이 닫힐 때 발생하는 종료 오류를 방지한다. [Docker 실행기](../../simulation/mujoco/official/run_viewer.py) · [MuJoCo 뷰어 종료 문제](https://github.com/google-deepmind/mujoco/issues/3923)

| 확인할 것 | 공식 MuJoCo 예제 | 연구실의 실제 G1 EDU |
| --- | --- | --- |
| 모델과 허리 | `scene.xml`이 평면과 `g1_12dof.xml`을 불러온다. 12개 다리 관절을 제어하고 허리·팔은 고정된 모델이다. [원본 장면](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/g1_description/scene.xml) · [관절 정의](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/g1_description/g1_12dof.xml) | 허리 요·롤·피치를 포함한 29축 기체다. |
| 정책 | 공식 배포용 `deploy/pre_train/g1/motion.pt`를 읽는다. SHA-256은 `cf668f75b90d1abf73d2b87612a6e76bccc61ff7e083b63582d3f6aaa3c1759d`다. [공개 가중치](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/pre_train/g1/motion.pt) | PC2 텔레옵으로 기체 내장 보행기를 조작한다. 제조사가 출고 보행기와 공개 파일의 가중치가 같은지 밝힌 자료는 확인되지 않았다. |
| 관측과 제어 | 각속도·중력 방향·속도 명령·관절 위치와 속도·직전 행동·보행 위상으로 47개 관측을 구성한다. 정책은 50 Hz로 12개 관절의 목표각을 정하고 물리는 2 ms마다 진행된다. | SDK2로 실제 관절 상태와 IMU 피드백을 읽을 수 있다. |
| 조작 | 전진·측방·회전 목표 속도는 `cmd_init = [0.5, 0, 0]`이다. 원본 스크립트에는 실시간 보행 키, 501·502 모드 전환, DDS teleop 입력이 없다. | PC2에서 `g1 teleop`으로 현재 FSM을 조회하고 목표 속도를 보낸다. 연구실에서는 501에서 정면 출발을 확인했다. [실험 기록](../teleop-802-501-comparison.md) |
| 센서 | 창은 로봇을 외부에서 보는 MuJoCo 뷰어다. 정책은 시뮬레이션 상태에서 관절값과 기체 자세를 읽는다. 이 모델에는 머리 RGB·깊이 카메라와 모터 온도 센서가 정의되어 있지 않다. [모델 XML](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/g1_description/g1_12dof.xml) | PC2에서 카메라의 컬러·깊이 프레임과 모터 온도를 각각 읽을 수 있다. [카메라 수신 기록](../camera-check.md) · [온도 모니터](../../src/g1_health_monitor/README.md) |

[프로젝트 첫 화면](../../README.md) · [Real · 실기체 조작 방법](../real/README.md) · [보행 학습 데이터와 공개 자료](../locomotion-training-data.md)
