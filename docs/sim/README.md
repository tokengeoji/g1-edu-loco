<!-- Author: Codex (IIC) -->
# Sim · MuJoCo에서 G1 EDU 29축 개발하기

## 시뮬레이션 로봇 켜기

**Ubuntu 데스크톱**에서 새 터미널을 열 때마다 다음 명령으로 **같은 컨테이너**에 접속한다. 멈춘 컨테이너는 호스트에서 `docker start jsj-g1-mujoco-official`로 켠다. 새 PC는 먼저 [설치](#install)를 진행한다.

```bash
docker exec -it jsj-g1-mujoco-official bash
```

**첫 번째 컨테이너 셸**에서 로봇을 켜고 MuJoCo 창을 열어 둔다. 이미 29축 보행 창이 열려 있으면 다음 단계부터 진행한다.

```bash
g1-sim
```

G1은 두 발로 선 자세에서 기다린다. 텔레옵, 카메라, LiDAR는 처음에 꺼져 있다. 필요한 기능을 아래 명령으로 하나씩 켠다. 다른 셸에서 `g1-sim status`를 실행하면 세 모듈이 켜져 있는지 확인할 수 있다. 센서와 조종기는 컨테이너 내부에서 통신한다. 실기체 PC2의 USB·ROS 2 환경은 [Real 가이드](../real/README.md)에서 다룬다.

## 걸으려면 텔레옵 켜기

**새 컨테이너 셸**에서 실행하고, 이 셸에 조종 키를 입력한다.

```bash
g1 teleop
```

**PC2에서 쓰는 연구실 텔레옵**이 컨테이너 안의 MuJoCo에 연결된다. `[MuJoCo]`가 표시된 메뉴에는 이 심에서 사용할 수 있는 모드만 나온다. 처음 표시가 `현재 FSM=501`이면 곧바로 `i`로 전진할 수 있다. 갱신 전에 열어 둔 메뉴가 계속 `[실기체]`로 보이면 그 셸에서 `Ctrl+C` 후 `g1 teleop`을 다시 실행한다. [텔레옵 소스와 실기체 키](../../src/g1_teleop/README.md)

| 하고 싶은 일 | 텔레옵 터미널에 입력 |
| --- | --- |
| 현재 모드 읽기 | `f`. 시작 상태는 **FSM 501**, 속도 0이다. |
| 허리 3축으로 걷기 | 다른 모드에 있으면 `8`을 누르고 4초 안에 `Enter`. `f`로 501을 확인한 뒤 `i`를 누르고 있으면 전진한다. `,` 후진, `j/l` 회전, `J/L` 옆걸음. |
| 몸의 방향을 유지하며 대각선 이동 요청 | `Shift+u` 왼쪽 앞, `Shift+o` 오른쪽 앞, `Shift+m` 왼쪽 뒤, `Shift+.`(`>`) 오른쪽 뒤. 전후·좌우 속도를 동시에 보내며 요청 회전속도는 0이다. |
| 정지 | `k` 또는 `Space`. 마지막 이동 키 입력 후 1초가 지나도 정지를 요청한다. |
| 잠금 기립 | 멈춰서 자세가 안정된 후 `1` → `Enter`. `f`로 **FSM 4**를 확인한다. |
| 댐핑 | `0` → `Enter`. **FSM 1**에서 관절에 감쇠만 걸리므로 G1이 바닥에 주저앉을 수 있다. |
| 댐핑 후 넘어진 로봇으로 다시 걷기 | 다른 컨테이너 셸에서 `g1-sim reset`으로 로봇을 초기 위치에 세운다. 텔레옵에서 `f`로 501을 확인한 뒤 `i`로 전진한다. |

`Ctrl+C`로 텔레옵을 종료한다. 별도 셸에서 `g1 teleop --status`는 SDK가 보고한 모드를, `g1-sim status`는 허리 요·롤·피치의 현재각(`waist_q_rad`)과 목표각(`waist_target_rad`)을 표시한다. 단위는 라디안이다.

**전진·후진하며 선회하려면** 기본 배율에서 소문자 `w`를 8번 따로 눌러 `선속도 2배 · 회전 1배`를 확인하고, `u/o`(전진 선회) 또는 `m/.`(후진 선회)를 누르고 있는다. 제자리 회전(`j/l`)과 옆걸음(`J/L`)은 이 공개 정책에서 실제 움직임이 작다. 다른 컨테이너 셸에서 `g1 teleop --feedback`을 켜면 골반의 전방·좌측 변위와 방위 변화를 볼 수 있다. [방향 키별 3초 실측](reference.md#direction-test)

심에서 501 보행을 담당하는 것은 Unitree RL Lab의 공개 정책이다. 다리 12축, 허리 3축, 양팔 14축에 목표각을 출력하고 손은 고정 고무 모형을 쓴다. 잠금 기립과 댐핑은 연구실의 MuJoCo 구현이다. [500·501·502의 출처와 심의 지원 범위](reference.md#walk-ids) · [29축 모델](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/g1_description/g1_29dof.xml) · [공개 정책](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0)

<a id="sensors"></a>

## 전방 카메라 켜고 영상 보기

**새 컨테이너 셸**에서 카메라를 켜고 이 셸을 열어 둔다. 로봇 몸통의 전방 카메라에서 RGB 영상과 깊이를 연속으로 읽는다.

```bash
g1 camera start
```

**다른 컨테이너 셸**에서 실시간 RGB와 깊이 영상을 한 창에 연다. 텔레옵으로 걸으며 같은 로봇의 시점이 움직이는 모습을 볼 수 있다.

```bash
g1 camera view
```

카메라 실행 중에는 ROS 2에서 `/g1/head/color/image_raw`(BGR8)와 `/g1/head/depth/image_rect_raw`(16UC1, mm), 각 영상의 `camera_info`를 구독할 수 있다. 보기 창을 닫아도 카메라는 계속 측정한다. 현재 프레임은 다른 셸에서 `g1 camera capture`로 저장한다. 카메라만 끄려면 시작한 셸에서 `Ctrl+C`를 누른다.

## LiDAR 켜기

**새 컨테이너 셸**에서 실행한다. LiDAR는 로봇 몸통을 기준으로 주변 물체까지의 거리를 점군으로 측정한다. 텔레옵과 카메라가 꺼져 있어도 사용할 수 있다.

```bash
g1 lidar start
```

ROS 2 토픽은 `/g1/lidar/points`(`PointCloud2`, XYZ 단위 m)다. 다른 셸에서 `ros2 topic list -t`로 토픽을 확인하거나 `g1 lidar capture`로 한 프레임을 저장한다. LiDAR만 끄려면 시작한 셸에서 `Ctrl+C`를 누른다. [센서값을 Python에서 읽는 예제](development.md#edu29)

<a id="viewer-controls"></a>

## MuJoCo 자체를 열고 조작하기

**Ubuntu 터미널**에서 `docker exec -it jsj-g1-mujoco-official bash`로 셸을 연다. **컨테이너 안**에서 `g1-sim viewer`를 실행하면 편집 가능한 동일한 29축 장면이 MuJoCo의 독립 뷰어로 열린다. 이 뷰어는 물리만 진행하므로 모델이 넘어질 수 있다. 빈 뷰어를 열 때는 `python -m mujoco.viewer`를 쓴다. [MuJoCo 공식 뷰어](https://mujoco.readthedocs.io/en/3.2.3/python.html#standalone-app)

| 하고 싶은 일 | 뷰어에서 할 일 |
| --- | --- |
| 로봇 둘러보기 · 확대 | 마우스 왼쪽 버튼을 누르고 드래그해 시점을 돌린다. 휠로 확대·축소한다. |
| 시점 이동 · 로봇에 중심 맞추기 | 오른쪽 드래그로 시점을 이동한다. 몸통을 오른쪽 더블클릭하면 그 지점이 화면 중심이 된다. |
| 물리 일시정지 · 한 스텝씩 진행 | `Space`로 정지·재개한다. 정지 중 `→`를 누르면 한 스텝 진행한다. |
| 관절 자세 직접 바꿔 보기 | 정지 중 오른쪽 **Joint** 패널을 열고 무릎 등 관절 슬라이더를 움직인다. 오른쪽 패널은 `Shift+Tab`으로 표시한다. |
| 처음 자세로 되돌리기 | `Backspace` 또는 **Simulation → Reset**. 현재 모델의 물리 상태가 초기화된다. |
| 편집한 XML 다시 읽기 | 파일을 저장하고 `Ctrl+L` 또는 **Simulation → Reload**. 새 장면을 초기 상태로 연다. |
| 전체 단축키 보기 | `F1`로 도움말을 열고 닫는다. |

위 조작은 `python -m mujoco.viewer`로 연 독립 뷰어 기준이다. [MuJoCo 3.2.3 조작표](https://github.com/google-deepmind/mujoco/blob/3.2.3/simulate/simulate.cc#L130-L177) · [Reset·Reload 키](https://github.com/google-deepmind/mujoco/blob/3.2.3/simulate/simulate.h#L289-L295)

## 개발한 내용 적용하기

Ubuntu 편집기에서 **`~/g1-edu-loco-sim/runs/g1-edu-29/scene.xml`**을 연다. 첫 실행 때 생성된 이 파일을 보행 시뮬레이션과 독립 뷰어가 함께 사용한다.

- **장면·로봇 XML**을 수정하면 저장 후 독립 뷰어에서 `Ctrl+L`을 누른다.
- **29축 보행 중** 장면·제어 코드 변경을 적용하려면 현재 보행 창을 닫고 `g1-sim`을 다시 실행한다. 새 Python 파일도 같은 컨테이너에서 실행할 수 있다. [장애물 추가와 센서값 읽기](development.md#edu29)

**Unitree RL Gym 원본 12축 예제**는 컨테이너 셸에서 `g1-play`로 실행한다. 원본 `motion.pt`가 평지에서 전진 목표 0.5 m/s를 60초간 적용한다. [공식 예제와 영상](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/README.md#3-sim2sim-mujoco) · [12축 예제 수정 실습](development.md#prepare)

<a id="sim-versions"></a>

## 시뮬레이터 버전과 실행 환경

2026년 12월 3일 연구실 PC의 호스트와 실행 중인 컨테이너에서 확인했다. [버전 재확인 명령](reference.md#version-check) · [Dockerfile](../../simulation/mujoco/official/Dockerfile)

| 항목 | 확인한 버전·구성 |
| --- | --- |
| 시뮬레이터 엔진 | **MuJoCo 3.2.3**. 로드된 물리 엔진과 Python 패키지 모두 `3.2.3` |
| 기본 모델·보행 | Unitree RL Gym [`276801e46c5d`](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b)의 29축 모델, Unitree RL Lab [`4960b84732b0`](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3)의 `velocity/v0` ONNX, 프로젝트 MuJoCo 제어기·센서 |
| 통신·센서 | Unitree SDK2 텔레옵·상태 피드백과 ROS 2 Foxy 카메라·LiDAR가 컨테이너 내부 `lo`, DDS 도메인 0에서 동작한다. 센서는 각각 10 Hz를 목표로 발행한다. [PC1·PC2와의 차이, 버전과 토픽](reference.md#communications) |
| 별도 공식 예제 | Unitree RL Gym 12축 `g1.yaml`, TorchScript `motion.pt` |
| 컨테이너 | 이미지 `g1-jsj:unitree-rl-mujoco`, Ubuntu 20.04.6 LTS x86-64, Python 3.8.10 |
| 추론·수치 계산 | 29축 ONNX Runtime 1.10.0 (CPU), 12축 PyTorch `2.3.1+cu121`, NumPy 1.20.0, PyYAML 6.0.2 |
| 호스트 | Ubuntu 22.04.5 LTS x86-64, Docker Engine 29.1.3 |
| 그래픽과 연산 | X11·OpenGL, GeForce RTX 3080, NVIDIA 드라이버 595.99.02. 공식 예제는 CPU에서 물리·정책을 계산하고 GPU로 화면을 그린다. |

<a id="install"></a>

## 새 PC에 설치

Git과 Docker Engine이 설치된 x86-64 Ubuntu 데스크톱에서 처음 한 번 실행한다. 그래픽 세션은 X11 또는 XWayland를 사용한다. [Docker Engine 설치](https://docs.docker.com/engine/install/ubuntu/)

**Ubuntu 데스크톱 터미널**

```bash
git clone --branch jsj https://github.com/tokengeoji/g1-edu-loco.git ~/g1-edu-loco-sim
cd ~/g1-edu-loco-sim
./simulation/mujoco/official/setup-container.sh
```

설치 후 첫 번째 셸의 `g1-sim` 실행 단계로 돌아간다. 기존 설치를 갱신할 때는 체크아웃에서 `git pull --ff-only origin jsj` 후 같은 준비 스크립트를 실행한다. 열려 있던 보행 창을 닫고 `g1-sim`을 다시 실행하면 새 모듈을 사용할 수 있다.

<a id="어떤-모델과-가중치가-동작하나"></a>

[Unitree 공식 G1 모델·보행 정책·학습 구성](../locomotion-training-data.md) · [이 PC의 환경 점검과 문제 해결](reference.md) · [실기체 사용 가이드](../real/README.md)
