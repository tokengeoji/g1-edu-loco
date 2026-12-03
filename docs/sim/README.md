<!-- Author: Codex (IIC) -->
# Sim · MuJoCo에서 G1 개발하기

## 이 PC에서 바로 실행

**Ubuntu 데스크톱 터미널**에서 작업 컨테이너에 접속한다. 컨테이너가 멈춰 있으면 먼저 `docker start jsj-g1-mujoco-official`을 실행한다.

```bash
docker exec -it jsj-g1-mujoco-official bash
```

**G1 장면을 열고 개발하려면** 컨테이너 안에서 아래 두 줄을 실행한다. 이 PC에는 편집용 복사본이 준비돼 있다. 새 PC에서는 먼저 [개발 폴더 준비](development.md#prepare)를 한 번 진행한다.

```bash
cd /workspace/runs/g1-dev
python -m mujoco.viewer --mjcf=resources/robots/g1_description/scene.xml
```

MuJoCo 뷰어가 G1과 바닥을 연다. 이 창에서는 보행 정책이 실행되지 않아 물리가 진행되면 로봇이 넘어질 수 있다. `Space`로 일시정지·재개하고, 장면 XML을 저장한 뒤 **Simulation → Reload**로 다시 읽는다. [MuJoCo 공식 뷰어](https://mujoco.readthedocs.io/en/3.2.3/python.html#standalone-app)

**내 코드를 적용하려면** 호스트의 `~/g1-edu-loco-sim/runs/g1-dev`를 편집기에서 연다. 컨테이너의 `/workspace/runs/g1-dev`와 같은 폴더다. [장면에 표식 추가 → 보행 목표를 회전으로 변경 → Python 제어 코드 실행](development.md)

**Unitree 공식 보행 예제만 보려면** 컨테이너 안에서 `g1-play`를 실행한다. 원본 설정에 따라 평지에서 전진 목표 0.5 m/s로 60초간 걷는다. [공식 예제와 영상](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/README.md#3-sim2sim-mujoco)

<a id="sim-versions"></a>

## 시뮬레이터 버전과 실행 환경

2026년 12월 3일 연구실 PC의 호스트와 실행 중인 컨테이너에서 확인했다. [버전 재확인 명령](reference.md#version-check) · [Dockerfile](../../simulation/mujoco/official/Dockerfile)

| 항목 | 확인한 버전·구성 |
| --- | --- |
| 시뮬레이터 엔진 | **MuJoCo 3.2.3**. 로드된 물리 엔진과 Python 패키지 모두 `3.2.3` |
| 설치된 예제 | Unitree RL Gym [`276801e46c5d`](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b), G1 설정 `g1.yaml`, 가중치 `motion.pt` |
| 컨테이너 | 이미지 `g1-jsj:unitree-rl-mujoco`, Ubuntu 20.04.6 LTS x86-64, Python 3.8.10 |
| 추론·수치 계산 | PyTorch `2.3.1+cu121` (CUDA 12.1 빌드), NumPy 1.20.0, PyYAML 6.0.2 |
| 호스트 | Ubuntu 22.04.5 LTS x86-64, Docker Engine 29.1.3 |
| 그래픽과 연산 | X11·OpenGL, GeForce RTX 3080, NVIDIA 드라이버 595.99.02. 공식 예제는 CPU에서 물리·정책을 계산하고 GPU로 화면을 그린다. |

## 새 PC에 설치

Git과 Docker Engine이 설치된 x86-64 Ubuntu 데스크톱에서 처음 한 번 실행한다. 그래픽 세션은 X11 또는 XWayland를 사용한다. [Docker Engine 설치](https://docs.docker.com/engine/install/ubuntu/)

**Ubuntu 데스크톱 터미널**

```bash
git clone --branch jsj https://github.com/tokengeoji/g1-edu-loco.git ~/g1-edu-loco-sim
cd ~/g1-edu-loco-sim
./simulation/mujoco/official/setup-container.sh
```

설치가 끝나면 컨테이너 셸에 접속해 [개발 폴더 준비](development.md#prepare)를 진행한다.

<a id="어떤-모델과-가중치가-동작하나"></a>

[Unitree 공식 G1 모델·보행 정책·학습 구성](../locomotion-training-data.md) · [이 PC의 환경 점검과 문제 해결](reference.md) · [실기체 사용 가이드](../real/README.md)
