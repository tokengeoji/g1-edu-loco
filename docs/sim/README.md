<!-- Author: Codex (IIC) -->
# Sim · MuJoCo에서 G1 EDU 29축 개발하기

## G1 EDU를 켜고 걷기

**Ubuntu 데스크톱 터미널 1**에서 실행한다. 이 PC에서는 `jsj-g1-mujoco-official` 하나를 사용한다. 컨테이너가 멈춰 있으면 먼저 `docker start jsj-g1-mujoco-official`을 실행한다. 새 PC는 아래 [설치](#install)를 먼저 진행한다.

```bash
docker exec -it jsj-g1-mujoco-official g1-sim
```

처음에는 연구실 기립 제어기가 두 발로 서 있는 자세를 유지한다. 이동 명령을 주면 Unitree RL Lab의 공개 29축 속도 정책이 다리 12축, 허리 3축(요·롤·피치), 양팔 14축을 제어한다. 양손은 Unitree 모델의 고정 고무 손 모형이다. 열려 있는 시뮬레이션을 조종하려면 **Ubuntu 터미널 2**에서 실행한다. [로봇 모델](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/g1_description/g1_29dof.xml) · [공개 정책 및 배포 설정](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0)

```bash
docker exec -it jsj-g1-mujoco-official g1-sim teleop
```

**텔레옵을 실행한 터미널**에서 이동 키를 누르고 있는 동안 걸을 수 있다. 마지막 이동 입력 후 1초가 지나면 속도 목표가 0이 된다. `W/S` 전진·후진, `A/D` 좌·우 옆걸음, `Z/C` 좌·우 회전, `Space` 정지, `Q` 텔레옵 종료다. 이 프로젝트의 키보드가 공개 정책에 속도 목표를 전달한다. 실물 G1의 출고 보행 모드 번호는 이 경로에 적용되지 않는다.

## 카메라와 LiDAR 데이터 확인

**별도 Ubuntu 터미널**에서 실행한다. 창에 보이는 로봇의 현재 자세와 같은 시뮬레이션 시각에 두 센서를 읽는다.

```bash
docker exec jsj-g1-mujoco-official g1-sim capture
```

출력된 프레임 폴더는 호스트의 `~/g1-edu-loco-sim/runs/g1-edu-29/captures/` 아래에 있다.

| 파일 | 내용 |
| --- | --- |
| `rgb.png`, `depth_m.npy` | 같은 전방 카메라의 320×240 컬러 영상과 광축 방향 깊이(m). 깊이 범위 0.2~5 m 밖의 픽셀은 `NaN`이다. |
| `lidar_xyz_m.npy` | 센서 좌표계의 XYZ 점군(m). 수평 360방향 × 수직 16방향으로 한 시점에 레이를 쏜다. 0.1~40 m 범위에서 맞은 물체가 없으면 `NaN`이다. |
| `frame.json` | 시뮬레이션 시각, 카메라 내부 파라미터, 두 센서의 위치·방향, 스캔 각도. |

두 센서는 Unitree URDF의 `d435_joint`와 `mid360_joint` 위치에서 몸통을 따라 움직인다. RGB와 깊이는 하나의 가상 카메라에서 얻고, LiDAR는 실험용 격자 패턴을 사용한다. 실물 D435i의 측정 잡음·결측과 MID-360의 시간별 스캔 패턴은 별도 모델링 대상이다. 공개 평지 보행 정책은 카메라나 점군을 입력으로 사용하지 않는다. [Unitree 장착 좌표](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/g1_description/g1_29dof.urdf#L621-L635) · [센서 데이터 생성 코드](../../simulation/mujoco/official/g1_sensors.py)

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

설치 후 터미널 1의 `g1-sim` 실행 단계로 돌아간다. 기존 12축 설치를 갱신할 때는 체크아웃에서 `git pull --ff-only origin jsj` 후 같은 준비 스크립트를 실행한다.

<a id="어떤-모델과-가중치가-동작하나"></a>

[Unitree 공식 G1 모델·보행 정책·학습 구성](../locomotion-training-data.md) · [이 PC의 환경 점검과 문제 해결](reference.md) · [실기체 사용 가이드](../real/README.md)
