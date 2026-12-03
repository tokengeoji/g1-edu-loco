<!-- Author: Codex (IIC) -->
# Sim · Unitree 공식 MuJoCo에서 G1 보행 보기

**Ubuntu 시뮬레이션 PC에서** Unitree RL Gym의 공식 G1 Sim2Sim 예제를 실행한다. Docker가 Unitree의 원본 스크립트, `g1.yaml`, 장면 XML과 공개 보행 가중치를 함께 준비한다. 첫 실행부터 평지에서 G1 한 대가 전진하는 창이 열린다. 로봇 연결이나 사전 학습은 필요하지 않다. [Unitree 공식 실행 예제](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/README.md#3-sim2sim-mujoco)

## 이 PC에서 바로 실행

**Ubuntu 데스크톱 터미널**에 아래 두 줄을 입력한다. 창이 이미 열려 있으면 같은 세션이 계속되고, 이전 재생이 끝났으면 새로 시작한다.

```bash
cd ~/g1-edu-loco-sim
docker compose up -d mujoco
```

로봇은 키 입력 없이 전진 목표 **0.5 m/s**를 받는다. 창이 열린 뒤 **실제 경과 시간 60초**가 지나면 원본 프로그램과 컨테이너가 정상 종료한다. 다시 보고 싶을 때도 같은 명령을 쓴다. [공식 G1 설정값](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/deploy_mujoco/configs/g1.yaml) · [종료 조건과 제어 루프](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/deploy_mujoco/deploy_mujoco.py)

## 처음 설치하거나 기존 설치 갱신하기

준비물은 x86-64 Linux 데스크톱, Git, Docker Engine과 Compose, X11 또는 XWayland다. 정책 추론은 CPU에서 하고 창은 Mesa OpenGL로 그린다. 처음 이미지를 만들 때는 공식 소스와 Python 패키지를 받을 인터넷 연결이 필요하다. [Docker Engine 설치](https://docs.docker.com/engine/install/ubuntu/) · [Docker Compose 설치](https://docs.docker.com/compose/install/linux/)

**새 PC의 Ubuntu 데스크톱 터미널 · 처음 설치**

```bash
git clone --branch jsj https://github.com/tokengeoji/g1-edu-loco.git ~/g1-edu-loco-sim
cd ~/g1-edu-loco-sim
docker compose up --build -d mujoco
```

**이전에 받아 둔 PC의 Ubuntu 데스크톱 터미널 · 갱신**

```bash
cd ~/g1-edu-loco-sim
git switch jsj
git pull --ff-only origin jsj
docker compose up --build -d mujoco
```

컨테이너는 프로젝트의 기본 Compose 파일로 시작한다. Python 패키지는 이미지에 직접 설치한다. [Compose 설정](../../compose.yaml) · [컨테이너 이미지](../../simulation/mujoco/official/Dockerfile)

## Unitree 설치 안내와 이 이미지의 차이

Unitree의 설치 문서는 Isaac Gym에서 정책을 학습하고 MuJoCo와 실기체에 배포하는 전체 과정을 다룬다. 이 프로젝트의 기본 이미지는 그중 **Sim2Sim에서 공개 G1 정책을 재생하는 단계**를 실행한다. Docker 패키징은 연구실에서 구성했다. [Unitree 설치 안내](https://support.unitree.com/home/en/rl_gym/setup) · [사용한 커밋의 공식 설치 문서](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/doc/setup_en.md) · [공식 MuJoCo 실행 명령](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/README.md#3-sim2sim-mujoco)

| 항목 | Unitree 전체 설치 안내 | 이 PC의 MuJoCo Docker 이미지 |
| --- | --- | --- |
| 운영체제·환경 | Ubuntu 18.04 이상 권장, Conda에 Python 3.8 설치 권장 | Ubuntu 20.04.6, Python 3.8.10. 컨테이너가 환경을 격리한다. |
| GPU·PyTorch | NVIDIA GPU, 드라이버 525 이상 권장. PyTorch 2.3.1, CUDA 12.1, torchvision 0.18.1, torchaudio 2.3.1 설치 | CPU용 PyTorch 2.3.1로 공개 정책을 추론하고 Mesa OpenGL로 창을 그린다. 이 이미지에는 CUDA·torchvision·torchaudio를 설치하지 않는다. |
| 학습 | Isaac Gym 설치 후 1,080개 공 예제로 확인. 강화학습에는 rsl_rl v1.0.2 사용 | 보행 재생은 MuJoCo 3.2.3이 담당한다. Isaac Gym과 rsl_rl은 [별도 학습 이미지](../../simulation/isaacgym/README.md)에 있다. |
| Unitree 코드 | 저장소를 내려받아 `pip install -e .`로 전체 패키지 설치 | 원본 커밋을 그대로 내려받고 `PYTHONPATH`로 읽는다. 재생에 쓰는 NumPy 1.20.0, MuJoCo 3.2.3과 PyYAML을 설치한다. [공식 패키지 의존성](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/setup.py) |
| 실기체 통신 | 실기체 저수준 정책 배포 시 `unitree_sdk2_python` 선택 설치 | 기본 MuJoCo 컨테이너에는 로봇 통신 SDK나 네트워크 연결이 필요하지 않다. 실기체의 보행·카메라 조작은 [Real 가이드](../real/README.md)를 따른다. |

## 실행 상태와 종료

**Ubuntu 데스크톱 터미널 · 저장소 디렉터리에서**

```bash
docker compose ps -a mujoco
docker compose logs --tail 30 mujoco
```

`Up`이면 재생 중이고, 창을 닫았거나 60초가 지나면 `Exited (0)`이 정상이다. 처음부터 창이 뜨지 않으면 같은 터미널에서 `echo "$DISPLAY"`를 확인한다. 값이 비었으면 로그인한 그래픽 데스크톱에서 터미널을 연다.

**Ubuntu 데스크톱 터미널 · 재생을 일찍 끝내기**

```bash
docker compose stop mujoco
```

### 다른 PC에서 X11 접근이 거부될 때

컨테이너의 기본 UID는 `1000`이다. 다른 UID로 로그인했거나 X11이 로그인 세션의 인증 쿠키를 요구하면 로그에 `Authorization required` 또는 `Failed to open display`가 뜰 수 있다. 일반 Docker Engine을 사용하는 PC에서는 그래픽 데스크톱 터미널에서 아래와 같이 **자신의 로컬 계정**에만 표시 권한을 주고 다시 실행한다.

```bash
export G1_SIM_UID="$(id -u)"
xhost "+SI:localuser:$(id -un)"
docker compose up -d mujoco
```

이번에 추가한 권한은 재생을 끝낸 뒤 같은 터미널에서 `xhost "-SI:localuser:$(id -un)"`로 회수한다. 연구실의 현재 시뮬레이션 PC에는 이 계정 권한이 이미 있다.

## 어떤 모델과 가중치가 동작하나

Unitree가 `/opt/unitree_rl_gym`에서 안내하는 원본 명령은 `python deploy/deploy_mujoco/deploy_mujoco.py g1.yaml`이다. Unitree RL Gym 커밋 `276801e46c5d433564f24658bac64f254b7d2d4b`와 해당 배포본이 지정한 MuJoCo 3.2.3을 사용한다. [공식 의존성](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/setup.py)

Docker 실행기는 같은 원본 스크립트에 같은 `g1.yaml`을 전달한다. 재생이 끝나면 렌더링 스레드가 창을 닫을 때까지 기다린 뒤 Python을 종료한다. 이 순서는 Linux에서 MuJoCo 3.2.3 창이 닫힐 때 발생하는 종료 오류를 방지한다. [Docker 실행기](../../simulation/mujoco/official/run_viewer.py) · [MuJoCo 뷰어 종료 문제](https://github.com/google-deepmind/mujoco/issues/3923)

| 확인할 것 | 공식 MuJoCo 예제 | 연구실의 실제 G1 EDU |
| --- | --- | --- |
| 모델과 허리 | `scene.xml`이 평면과 `g1_12dof.xml`을 불러온다. 12개 다리 관절을 제어하고 허리·팔은 고정된 모델이다. [원본 장면](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/g1_description/scene.xml) · [관절 정의](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/g1_description/g1_12dof.xml) | 허리 요·롤·피치를 포함한 29축 기체다. |
| 정책 | 공식 배포용 `deploy/pre_train/g1/motion.pt`를 읽는다. SHA-256은 `cf668f75b90d1abf73d2b87612a6e76bccc61ff7e083b63582d3f6aaa3c1759d`다. [공개 가중치](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/pre_train/g1/motion.pt) | PC2 텔레옵으로 기체 내장 보행기를 조작한다. 제조사가 출고 보행기와 공개 파일의 가중치가 같은지 밝힌 자료는 확인되지 않았다. |
| 관측과 제어 | 각속도·중력 방향·속도 명령·관절 위치와 속도·직전 행동·보행 위상으로 47개 관측을 구성한다. 정책은 50 Hz로 12개 관절의 목표각을 정하고 물리는 2 ms마다 진행된다. | SDK2로 실제 관절 상태와 IMU 피드백을 읽을 수 있다. |
| 조작 | 전진·측방·회전 목표 속도는 `cmd_init = [0.5, 0, 0]`이다. 원본 스크립트에는 실시간 보행 키, 501·502 모드 전환, DDS teleop 입력이 없다. | PC2에서 `g1 teleop`으로 현재 FSM을 조회하고 목표 속도를 보낸다. 연구실에서는 501에서 정면 출발을 확인했다. [실험 기록](../teleop-802-501-comparison.md) |
| 센서 | 창은 로봇을 외부에서 보는 MuJoCo 뷰어다. 정책은 시뮬레이션 상태에서 관절값과 기체 자세를 읽는다. 이 모델에는 머리 RGB·깊이 카메라와 모터 온도 센서가 정의되어 있지 않다. [모델 XML](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/g1_description/g1_12dof.xml) | PC2에서 카메라의 컬러·깊이 프레임과 모터 온도를 각각 읽을 수 있다. [카메라 수신 기록](../camera-check.md) · [온도 모니터](../../src/g1_health_monitor/README.md) |

[프로젝트 첫 화면](../../README.md) · [Real · 실기체 조작 방법](../real/README.md) · [보행 학습 데이터와 공개 자료](../locomotion-training-data.md)
