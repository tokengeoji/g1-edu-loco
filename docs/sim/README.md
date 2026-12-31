<!-- Author: Codex (IIC) -->
# Sim · MuJoCo에서 G1 EDU 29축 개발하기

현재 계단 정책의 가상 D435i는 MuJoCo 3.2.3의 단일 광선 교차를 이용한다. 센서 계산을 교정한 현재 기준 성능과 과거 배치 광선 실험은 [짝지은 시뮬레이션 결과](../experiments/2026-12-10-stair-descent/optics-comparison/README.md)와 [카메라·관절·행동·상태 감사](../experiments/2026-12-10-stair-descent/data-integrity/README.md)에서 각각 확인한다.

**논문 저자의 원본 환경부터 실행하려면 [Hiking in the Wild 원본 실행 안내](paper-original.md)를 따른다.** 저자 배포본의 설정과 연구실에서 검증한 조건을 그 페이지에서 확인할 수 있다.

이 페이지는 **연구실 MuJoCo 3.2.3 컨테이너**의 사용법이다. PC2 명령을 연습할 때는 `g1-sim`, 깊이를 이용해 29축 계단 정책을 평가할 때는 `g1 stairs run`을 실행한다. [계단 정책 명령](#stairs) · [센서 입력에서 관절 목표까지](stair-data.md) · [18개 조건의 보행 결과](../experiments/2026-12-07-stair-policy/README.md)

<a id="operator"></a>

## PC2 명령으로 조종할 시뮬레이션 로봇 켜기

**Ubuntu 데스크톱**에서 새 터미널을 열 때마다 다음 명령으로 **같은 컨테이너**에 접속한다. 멈춘 컨테이너는 호스트에서 `docker start jsj-g1-mujoco-official`로 켠다. 새 PC는 먼저 [설치](#install)를 진행한다.

```bash
docker exec -it jsj-g1-mujoco-official bash
```

**첫 번째 컨테이너 셸**에서 로봇을 켜고 MuJoCo 창을 열어 둔다. 기본 장면은 G1 EDU 앞에 높이 15 cm 계단 4단이 있는 장면이다. 이미 `g1-sim` 창이 열려 있으면 같은 컨테이너의 새 셸에서 아래 조종 명령을 사용한다.

```bash
g1-sim
```

시작하면 공식 제어기 `g1_ctrl`이 `Passive → FixStand`로 전환하고 실행기가 기체를 시작 자세에서 지지한다. `g1-sim status`에 `native_state=FixStand`, `waiting_for_walk=true`가 표시되면 조종 대기 상태다. 텔레옵, 카메라, LiDAR는 처음에 꺼져 있다. 필요한 기능을 아래 명령으로 하나씩 켠다. 다른 셸에서 `g1-sim status`를 실행하면 세 모듈이 켜져 있는지 확인할 수 있다. 센서와 조종기는 컨테이너 내부에서 통신한다. 실기체 PC2의 USB·ROS 2 환경은 [Real 가이드](../real/README.md)에서 다룬다.

### PC2와 같은 명령 사용하기

아래 명령은 **실제 PC2의 G1 컨테이너**와 **MuJoCo 컨테이너**에서 같은 이름으로 입력한다. 시뮬레이션에서만 먼저 한 셸의 `g1-sim`으로 가상 로봇을 켠다. 각 발행기와 텔레옵은 별도 셸에 열어 둔다.

| 하려는 일 | 각 컨테이너에서 입력 |
| --- | --- |
| 기체 보행 서비스 상태 조회 | `g1 teleop --status` |
| 키보드로 속도와 모드 요청 | `g1 teleop` |
| 전방 카메라 켜기 | `g1 camera start` |
| 이름을 정해 깊이 기록 | `g1 camera record --run stairs-01 --seconds 10`. 심에서는 깊이를 발행 중인 카메라에서 받고, PC2의 이 명령은 D435i를 직접 사용한다. |
| 저장한 기록 재생 | `g1 camera replay --run stairs-01` |
| 기록한 계단 측정 | `g1 stairs measure --run stairs-01` 후 `g1 stairs view --run stairs-01 --map`. 심은 프레임에 저장한 카메라 자세를 사용한다. 실기체는 기체 자세에 맞춘 광학 좌표계 보정이 필요하다. |
| 기체 상태 확인 | `g1 health eth0`. 실기체에서 온도·전압을 읽고, 시뮬레이션에서는 해당 센서값을 이용할 수 없다고 표시한다. |

실험 이름 `stairs-01`은 새 기록마다 바꾼다. 실기체에서 USB 발행기를 사용하면서 동시에 기록할 때는 ROS 기록 경로를 사용한다. 실기체 명령은 PC2의 유선망, 시뮬레이션 명령은 한 컨테이너의 루프백으로 연결한다. 기본 DDS 도메인은 둘 다 0이다. [실제 G1에서 실행하는 순서](../real/README.md)

## 걸으려면 텔레옵 켜기

**새 컨테이너 셸**에서 실행하고, 이 셸에 조종 키를 입력한다.

```bash
g1 teleop
```

**`8`을 누르고 4초 안에 `Enter`를 누른다.** `f`에 501이 표시되면 `i`로 전진, `,`로 후진하고 `k`로 정지한다. `--waist-3dof`는 이전 명령과의 호환을 위한 옵션이다. [실기체 12월 7일 결과](../teleop-802-501-comparison.md)

| 하고 싶은 일 | 텔레옵 터미널에 입력 |
| --- | --- |
| 보행 선택 | `8 → Enter`로 501을 요청하면 공개 29축 제어기 `Velocity`(3)가 걷는다. 이때 가상 지지가 풀린다(`startup_support=false`). |
| 실기체 시험 재현 | `2 → Enter` 후 `f`에서 802를 확인하고 `i`, `,`를 각각 시험한다. 요청은 수락되고 보행 목표는 0으로 유지된다. 802에서 `v → Enter`를 누르면 전환 요청 수락 후 `f`는 계속 802, 화면은 ‘500 진입 미확인’을 표시한다. 다시 걸으려면 `8 → Enter`로 501을 선택한다. |
| 전후진·제자리 회전·옆걸음 | `i` / `,` 전후진, `j` / `l` 좌우 회전, `Shift+j` / `Shift+l` 왼쪽·오른쪽 옆걸음. 키를 누르고 있는 동안 속도 요청을 갱신한다. |
| 선회·대각선 요청 | 소문자 `u/o/m/.`는 전후 속도와 회전, 대문자 `U/O/M/>`는 전후·좌우 속도를 동시에 요청한다. |
| 기립·댐핑 | `1 → Enter`는 공개 제어기의 `FixStand`. `0 → Enter`는 `Passive`로 관절에 감쇠를 건다. 넘어진 경우 다른 셸에서 `g1-sim reset`으로 시작 자세를 복원한다. |
| 정지·상태 확인 | `k` 또는 Space로 속도 0을 요청한다. 마지막 이동 입력 후 1초가 지나도 정지를 요청한다. `f`는 PC2의 SDK 모드, 다른 셸의 `g1-sim status`는 공식 제어기의 상태와 허리 세 축의 현재각 및 목표각(rad)을 표시한다. |

시뮬레이터에서 관절 목표를 생성하는 프로그램은 Unitree RL Lab의 **공개 C++ 제어기 `g1_ctrl`**이다. PC2에서 쓰는 키와 속도값은 그대로 전달하며 연구실 어댑터가 이를 공개 제어기의 조종기 입력으로 바꾼다. 실기체에서 같은 키를 누르면 기체의 내장 `sport` 서비스가 받는다. [Unitree 공식 Sim2Sim 안내](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/README.md#sim2sim) · [공개 제어기와 기체 모드의 대응](reference.md#walk-ids) · [이전 시뮬레이션의 방향별 측정](reference.md#native-motion)

<a id="stairs"></a>

## 연구실 MuJoCo에서 정면으로 계단 내려가기

**이번 소스와 공개 Stair ONNX가 있는 개발 PC의 SIM 컨테이너 내부**에서 5 cm × 4단 하강을 실행하는 예다. 상부 평탄면에서 정면으로 출발한다. 네 단을 차례로 교대 지지한 뒤 지정된 하단에서 정지 지령을 받아 1초간 자세를 유지하면 완주다. 시드 1000의 검증된 출발 위치를 사용하며 출력 디렉터리는 매 실행 새 경로를 지정한다. [높이별 결과와 실패 원인](../experiments/2026-12-10-stair-descent/README.md) · [검증된 CLI·버전·모델](../experiments/2026-12-10-stair-descent/checks/README.md)

```bash
g1 stairs run --terrain stairs_down --steps 4 --step-height .05 --step-depth .35 \
  --approach-m .85 --speed .50 --seconds 12 --landing-hold-s 1 \
  --seed 1000 --initial-y-m .0554713285401128 --full-trace --output /workspace/runs/new-descent-05
```

## 연구실 MuJoCo에서 깊이 영상을 보고 계단 오르기

**누가 발을 움직이는가.** `g1 teleop`은 PC2에서 작성한 속도·모드 조종기다. `g1 stairs measure`는 깊이 영상으로 계단 치수를 계산한다. 계단 실험의 관절 목표는 **`g1 stairs run`이 불러온 Hiking in the Wild 저자의 학습 정책**에서 나온다. 연구실 MuJoCo 코드는 가상 깊이와 몸 상태를 읽고, 공개 신경망 두 개를 실행해 29개 목표각을 얻고, 관절 한계 안에서 PD 토크를 적용한다. 계단의 설계 높이와 발 접촉은 결과 판정에만 사용한다. 연구실 실기체에는 이 정책을 D435i와 연결해 모터를 구동하는 실행 경로가 아직 없다. [정책 실행 코드](../../simulation/policy/rollout.py) · [저자 논문](https://arxiv.org/abs/2601.07718) · [공개 가중치와 해시](../../simulation/policy/prepare.py)

**Ubuntu 데스크톱 터미널**에서 다음 한 줄을 실행한다. 5 cm 높이의 4단 계단에서 공개 정책을 실행하는 예다. 실행 중인 시뮬레이션이 있으면 먼저 해당 창을 닫는다.

```bash
docker exec -it jsj-g1-mujoco-official g1 stairs run --step-height 0.05 --speed 0.50 --viewer --show-depth
```

MuJoCo 창은 일시정지 상태에서 열린다. **Space**로 시작하고 **N**으로 20 ms씩 진행한다. 작은 창에는 가장 최근에 정책에 들어간 깊이가 표시된다. 마지막 자세를 확인한 뒤 **Q**로 닫으면 터미널의 `Recording` 경로에 `result.json`, `trajectory.csv`, 관절 상태와 깊이 이력이 남는다. 이 실험은 논문 저자의 계단 정책이 자체 가상 카메라를 읽어 29개 관절을 구동한다. 텔레옵이나 `g1 camera start`를 따로 켤 필요가 없다. [연구실 PC 결과표·원자료](../experiments/2026-12-07-stair-policy/README.md) · [정책과 학습 환경 출처](../../simulation/policy/README.md)

**같은 컨테이너 셸**에서 다음 명령으로 15 cm 계단을 창 없이 평가한다. `--steps`, `--step-height`, `--step-depth`로 계단 치수를, `--approach-m`으로 출발 원점에서 첫 모서리까지의 거리를 지정한다. 매번 새 기록 디렉터리를 만든다.

```bash
g1 stairs run --terrain stairs --steps 4 --step-height 0.15 --step-depth 0.35 --approach-m 0.85 --speed 0.50
```

**매 추론·물리 스텝을 기록하는 실험**은 시뮬레이션 컨테이너에서 아래처럼 실행한다. 출력 폴더 이름은 실행마다 바꾼다. 거부된 마지막 후보와 마지막 수락 상태를 별도 행으로 확인할 수 있다. [기록 형식·무결성 검사](../experiments/2026-12-09-hiking-reproduction/recording.md) · [전체 실험 보고서](../experiments/2026-12-09-hiking-reproduction/README.md)

```bash
g1 stairs run --full-trace --step-height 0.15 --output runs/stair-policy/trace-15cm-01
python simulation/policy/check_episode.py runs/stair-policy/trace-15cm-01
```

### 같은 지형에서 텔레옵과 전방 카메라 시험하기

**컨테이너 셸**에서 `g1-sim --terrain stairs`를 시작한다. 기본 계단은 전방 0.85 m에서 시작하고 폭 1.30 m, 단높이 0.15 m, 디딤 깊이 0.35 m, 총 4단이다. 상단에는 길이 1 m의 평탄면이 있다. 이 장면은 기본 `g1-sim`과 같다. 편집용 파일은 `runs/g1-unitree-29/stairs.xml`이다.

**다른 컨테이너 셸**에서 `g1 camera start`를 실행한다. **새 셸**에서 아래 두 줄로 현재 자세에서 본 한 프레임의 깊이를 저장하고 단높이·폭을 계산한다. `stair_flight_count`는 여러 단의 모서리가 연속으로 확인된 계단열 수다. 자세를 바꾸려면 별도 셸의 `g1 teleop`에서 `8 → Enter`로 501 보행을 선택한다. 이 경로의 Unitree 속도 정책은 몸 상태와 속도 명령을 입력받는다.

```bash
frame=$(g1 camera capture)
g1 stairs measure "$frame"
```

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

카메라 실행 중에는 ROS 2에서 `/g1/head/color/image_raw`(BGR8)와 `/g1/head/depth/image_rect_raw`(16UC1, mm), 각 영상의 `camera_info`를 구독할 수 있다. 보기 창을 닫아도 카메라는 계속 측정한다. 현재 프레임은 다른 셸에서 `g1 camera capture`로 저장한다. 카메라만 끄려면 시작한 셸에서 `Ctrl+C`를 누른다. [시야·거리·가림·주기와 실측이 필요한 항목](sensor-limits.md)

## LiDAR 켜기

**새 컨테이너 셸**에서 실행한다. LiDAR는 로봇 몸통을 기준으로 주변 물체까지의 거리를 점군으로 측정한다. 텔레옵과 카메라가 꺼져 있어도 사용할 수 있다.

```bash
g1 lidar start
```

ROS 2 토픽은 `/g1/lidar/points`(`PointCloud2`, XYZ 단위 m)다. 다른 셸에서 `ros2 topic list -t`로 토픽을 확인하거나 `g1 lidar capture`로 한 프레임을 저장한다. LiDAR만 끄려면 시작한 셸에서 `Ctrl+C`를 누른다. [센서값을 Python에서 읽는 예제](development.md#edu29)

<a id="viewer-controls"></a>

## 29축 MuJoCo 창 열고 조작하기

**컨테이너 셸**에서 `g1-sim viewer`를 실행한다. `g1-sim`과 같은 29축 제어기·관절 한계 검사를 거쳐 기립한다. 이미 보행 창이 열려 있으면 그 창을 사용한다. 계단은 `g1-sim viewer --terrain stairs`로 연다.

| 하고 싶은 일 | 조작 방법 |
| --- | --- |
| 로봇 둘러보기 · 확대 | 창에서 왼쪽 드래그로 시점을 돌리고 마우스 휠로 확대·축소한다. |
| 시점 이동 · 로봇에 중심 맞추기 | 오른쪽 드래그로 시점을 옮긴다. 몸통을 오른쪽 더블클릭하면 그 지점이 화면 중심이 된다. |
| 보행 상태 확인 | 다른 컨테이너 셸에서 `g1-sim status`로 제어기 상태와 관절 한계 검사 결과를 확인한다. |
| 시작 자세로 돌아가기 | 다른 컨테이너 셸에서 `g1-sim reset`을 실행한다. 제어기가 초기 자세를 다시 검사한다. |
| XML 변경 적용 | 실행 중인 창을 닫고 변경 사항을 저장한 뒤 같은 명령으로 다시 시작한다. |

화면은 매 갱신 시 검사를 통과한 상태를 별도 표시 모델에 복사한다. GUI의 관절·물리 옵션은 표시 모델에만 적용된다. 보행 지령은 `g1 teleop`을 이용한다. MuJoCo 자체의 독립 뷰어는 XML과 엔진 조작을 익히는 도구이며, 프로젝트의 G1 제어기와 관절 한계 판정은 위 실행 경로에서 적용한다. [MuJoCo 공식 뷰어](https://mujoco.readthedocs.io/en/3.2.3/python.html#standalone-app)

## 개발한 내용 적용하기

Ubuntu 편집기에서 **`~/g1-edu-loco-sim/runs/g1-unitree-29/stairs.xml`**을 연다. 지형이나 제어 코드를 바꾼 뒤 현재 창을 닫고 원래의 `g1-sim` 명령과 지형 옵션으로 다시 실행한다. 새 실행에서 모델과 한계 설정을 다시 읽는다. [장애물 추가와 센서값 읽기](development.md#edu29)

**Unitree RL Gym 원본 12축 예제**는 컨테이너 셸에서 `g1-play`로 실행한다. 원본 `motion.pt`가 평지에서 전진 목표 0.5 m/s를 60초간 적용한다. [공식 예제와 영상](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/README.md#3-sim2sim-mujoco) · [12축 예제 수정 실습](development.md#prepare)

<a id="sim-versions"></a>

## 시뮬레이터 버전과 실행 환경

[12월 19~21일 계단 검증 및 16·18 cm 비교](../../evaluation/local_mujoco/results/2026-12-21-verification/README.md) · [로컬 계단 8환경 비교 실행과 버전 확인](../../evaluation/local_mujoco/README.md) · [2026-12-16 결과](../../evaluation/local_mujoco/results/2026-12-16-u100/README.md)

호스트 구성은 2026년 12월 3일에 확인했다. 12월 9일 계단 재현에서는 기존 12월 7일 이미지의 독립 컨테이너에서 MuJoCo 3.2.3, ONNX Runtime 1.17.3 CPU, Python 3.8.10, NumPy 1.24.4를 다시 확인했다. [버전 재확인 명령](reference.md#version-check) · [Dockerfile](../../simulation/mujoco/official/Dockerfile)

| 항목 | 확인한 버전·구성 |
| --- | --- |
| [B0 정지 인계 미세조정·재검산](../experiments/2026-12-31-b0-adaptation/handoff.md) (2026-12-31) | Linux 개발 PC의 별도 Conda 환경에서 Python 3.10.22, NumPy 2.2.6, PyTorch 2.5.1+cu121의 CPU 연산, ONNX와 ONNX Runtime 1.23.2. 로컬 MuJoCo 컨테이너는 Python 3.8.10, NumPy 1.24.4, MuJoCo 3.2.3, ONNX Runtime 1.17.3. 두 환경의 공통 재확인은 `python -c "import sys,numpy,onnxruntime; print(sys.version,numpy.__version__,onnxruntime.__version__)"`. 호스트는 `python -c "import torch,onnx; print(torch.__version__,onnx.__version__)"`, 컨테이너는 `python3 -c "import mujoco; print(mujoco.__version__)"`를 사용했다. |
| [PC2 계단 입력 비교](../experiments/2026-12-27-stairs/pc2_stairs_20261229.md) (2026-12-29) | 아래의 정지 전환 Linux Sim PC에서 Python 3.8.10, NumPy 1.24.4, ONNX Runtime 1.17.3 CPU, MuJoCo 3.2.3을 사용했다. [재확인 및 실행 명령](../../simulation/teleop/README.md#pc2-inputs). ARM64 PC2는 미검증이다. |
| [B0 동일 관측의 로컬 PPO 출력 비교](../experiments/2026-12-27-stairs/b7500_drift_20261229.md) (2026-12-29) | 아래 MuJoCo에서 수집한 입력을 Linux 호스트 Python 3.10.22, NumPy 2.2.6, PyTorch 2.5.1+cu121, ONNX Runtime 1.23.2의 CPU에서 재생했다. [버전 및 재실행 확인](../experiments/2026-12-27-stairs/b7500_drift_20261229.md#재현과-확인-범위) |
| [고관절·발목 보정과 영상 주기](../experiments/2026-12-27-stairs/stop_timing_20261229.md) (2026-12-29) | 아래 정지 전환 3차와 같은 MuJoCo 3.2.3 환경에서 모의 촬영 50·60 Hz와 추가 명령 지연을 비교했다. [진단 방법](../../simulation/teleop/README.md#stair-timing) |
| [공개 Stair·U346·F200 비교](../experiments/2026-12-27-stairs/stop_reference_20261229.md) (2026-12-29) | 정지 전환 3차와 같은 환경이다. [별도 진단 명령](../../simulation/teleop/README.md#stair-references)은 로컬 공개 모델 및 U346 사본을 추가로 검사한다. |
| [정지 전환 3차 검증](../experiments/2026-12-27-stairs/stop_switch_v3_20261229.md) (2026-12-29) | 아래 정지 전환과 같은 Linux 호스트 및 MuJoCo 3.2.3에서 U346과 F200을 고정했다. 새 400쌍과 명령 지연, 카메라 각도, 마찰, 속도, 제동 시점의 영향을 [무인 시험](../../simulation/teleop/README.md#stopped-stairs)으로 비교했다. |
| [정지 전환 2차 검증](../experiments/2026-12-27-stairs/stop_switch_v2_20261229.md) (2026-12-29) | 아래와 같은 Linux 호스트·MuJoCo 컨테이너에서 거리와 시드가 다른 출발점 400쌍을 시험했다. [계단 장면과 정지 조작 방법](../../simulation/teleop/README.md#stopped-stairs) |
| [평지 정지 후 수동 계단 전환](../../simulation/teleop/README.md#stopped-stairs) (2026-12-29) | 호스트 Ubuntu 22.04.5 x86_64, Docker 29.1.3. `jsj-g1-mujoco-official` 내부 Ubuntu 20.04.6, Python 3.8.10, MuJoCo 3.2.3, ONNX Runtime CPU 1.17.3, NumPy 1.24.4. 위 가이드에 재확인 방법과 시험 명령을 기록했다. |
| [평지 보행 중 첫 단 0.5 m 앞에서 B0 전환](../experiments/2026-12-27-stairs/handoff_50cm_20261229.md) (2026-12-29) | Linux Sim PC의 기존 B0 컨테이너에서 Unitree 공개 29축 `velocity/v0`와 B0를 같은 200 Hz 물리 장면에서 실행했다. [명령과 환경 확인](../../simulation/teleop/README.md#b0-stairs) |
| [B0 계단 키보드 보행과 버전 재확인](../../simulation/teleop/README.md#b0-stairs) (2026-12-29) | Linux Sim PC의 기존 `jsj-g1-mujoco-official` 컨테이너에서 Python 3.8.10, MuJoCo 3.2.3, ONNX Runtime CPU 1.17.3, NumPy 1.24.4. 그래픽 창 없이 U346 + F200을 실행한다. |
| GPU 0 고정 4단 PPO (2026-12-15) | 호스트 RTX A6000의 PCI `00000000:19:00.0`, 드라이버 580.178.04, VRAM 49,140 MiB. GPU 0 컨테이너 내부에서 Isaac Sim 5.1.0-rc.19, Isaac Lab 소스 2.3.0(패키지 0.47.1), PyTorch 2.7.0+cu128, Unitree RL Lab 0.2.1, ONNX Runtime 1.23.2, argcomplete 3.8.0을 확인했다. [환경 재확인](../../simulation/isaaclab/README.md#gpu0-runtime) · [17 cm × 33 cm 4단 양방향 학습](../../simulation/isaaclab/README.md#sequential-stair-ppo) · [검증 기록](../experiments/2026-12-15-gpu0-17x33/README.md) |
| 순차 계단 PPO, 288레인 부분 리셋 (2026-12-15) | 서버 GPU는 RTX A6000, 드라이버는 580.178.04. 컨테이너는 Isaac Lab 소스 2.3.0, Isaac Sim 5.1.0-rc.19, PyTorch 2.7.0+cu128, CUDA 12.8. 업데이트당 120,960개 전이를 수집했다. [GPU 1 실행 방법](https://github.com/tokengeoji/g1-edu-loco/blob/c01a2f7d2c16bc98b0d7ed08a479c48dccc0da44/simulation/isaaclab/README.md#sequential-stair-ppo) · [PhysX 비교와 스모크 계측](../experiments/2026-12-14-sequential-stairs/vector-smoke.json) |
| 로컬 3모델 평가 (2026-12-16) | 호스트 RTX 3080 12GB, 드라이버 595.99.02. 컨테이너 Isaac Sim 5.1.0-rc.19, Isaac Lab 2.3.0, PyTorch 2.7.0+cu128, unitree_rl_lab 0.2.1. PhysX와 Warp 양안 깊이로 기존 MuJoCo 3.2.3 결과를 비교했다. |
| 안정 지지 PPO 스모크 (2026-12-13) | 컨테이너에서 확인한 RTX A6000, 드라이버 580.178.04, Isaac Lab 소스 2.3.0, Isaac Sim 5.1.0-rc.19, PyTorch 2.7.0+cu128. [재현 명령](../../simulation/isaaclab/README.md#안정-지지-보상으로-공개-stair-정책-추가학습) · [단별 보상과 스모크 측정](../experiments/2026-12-13-stable-step/README.md) |
| 공식 Stair 추가학습 및 정체 비교 (2026-12-12) | RTX A6000, Isaac Lab 2.3.0, Isaac Sim 5.1.0-rc.19, PyTorch 2.7.0+cu128. 고정 정책 75조건 주행과 PhysX 관성·접지 판독을 수행했다. [설정·실행 결과](../experiments/2026-12-12-isaac-plateau-recovery/README.md) |
| 계단 학습 준비 검증 (2026-12-10) | 기존 MuJoCo 3.2.3, ORT 1.17.3 CPU에서 추가 계단 폐루프 실행. 개발 PC 이식 검증은 Python 3.10.22, PyTorch 2.5.1+cu121, RTX 3080. 목표 A6000의 Isaac Lab 2.3.0 / Isaac Sim 5.1.0 구동은 미검증. [검증 결과·재현 명령](../experiments/2026-12-10-stair-rl-prep/preflight/README.md) |
| 시뮬레이터 엔진 | **MuJoCo 3.2.3**. 로드된 물리 엔진과 Python 패키지 모두 `3.2.3` |
| 연속 상승·하강 및 서버 준비 (2026-12-10) | 개발 PC MuJoCo 3.2.3·ORT 1.17.3에서 50회 중 16회 완주. 사용자 제공 서버 출력에서 A6000 #1은 PCI `00000000:67:00.0`, 드라이버 580.178.04였다. 서버의 SSH 터미널에서 준비된 `jsj-g1-isaaclab:2.3.0` 이미지로 `jsj-g1-stair-a6000-1` 하나를 생성한다. 이 컨테이너 내부에서 GPU와 UUID를 확인한다. 생성 시 컨테이너가 `dev` 브랜치를 내부에 복제하고 Codex CLI 0.175.0을 설치한다. 내부 장치 `cuda:0`. [컨테이너 내부 Codex 설치·로그인](../../simulation/isaaclab/README.md#codex를-컨테이너-안에서-사용하기). 서버 실제 구동은 사용자 실행 대상이다. [SIM 결과](../experiments/2026-12-10-continuous-stairs/README.md) · [서버 Docker 명령과 버전 확인](../../simulation/isaaclab/README.md) · [USD DNS 오류로 종료된 컨테이너 복구](../../simulation/isaaclab/recover_usd.md) |
| 논문 저자 MuJoCo 재생 | 별도 GPU 이미지 `g1-jsj:instinctmj-6edbc19`. 저자 잠금 파일 기준 MuJoCo·MuJoCo Warp 3.11.0, NVIDIA Warp 1.14.0, PyTorch 2.10.0, mjlab 1.6.0, instinct-rl 1.0.2. [실행 명령·사용한 체크포인트·검증 결과](paper-original.md) |
| 기본 모델 | [unitree_mujoco `1eb6642`의 G1 29축 평지 장면·로봇 XML](https://github.com/unitreerobotics/unitree_mujoco/tree/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/g1). 실험용 복사본에 카메라와 LiDAR 장착점을 추가한다. 손은 고정 고무 모형이다. |
| G1 EDU 29축 하드웨어 한계 | Unitree 원본과 로봇의 질량·관성·관절·충돌 형상을 대조한다. 각도·속도·구동 토크는 2 ms마다 검사한다. [29축 수치·출처·실기체 검증 범위](hardware-limits.md) |
| 501 보행 제어기·정책 | [Unitree RL Lab `4960b84`의 C++ `g1_ctrl`, `config.yaml`, `velocity/v0`](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof). C++ ONNX Runtime 1.22.0, CPU 추론 50 Hz. |
| 통신·센서 | Unitree SDK2 텔레옵·상태 피드백과 ROS 2 Foxy 카메라·LiDAR가 컨테이너 내부 `lo`, DDS 도메인 0에서 동작한다. 카메라는 640×480 최대 30 Hz, LiDAR는 최대 10 Hz다. 렌더링 부하와 시뮬레이션 속도에 따라 실제 수신률이 낮아진다. [PC1·PC2와의 차이, 버전과 토픽](reference.md#communications) |
| 별도 공식 예제 | Unitree RL Gym 12축 `g1.yaml`, TorchScript `motion.pt` |
| 컨테이너 | 이미지 `g1-jsj:unitree-rl-mujoco`, Ubuntu 20.04.6 LTS x86-64, Python 3.8.10 |
| 계단 보행·수치 계산 | Python ONNX Runtime 1.17.3, NumPy 1.24.4, Pillow 10.4.0, PyYAML 6.0.2. 계단 정책과 깊이 인코더는 [저자 배포 파일과 해시](../../simulation/policy/prepare.py)로 확인한다. 12축 공식 예제는 PyTorch `2.3.1+cu121`을 사용한다. |
| 호스트 | Ubuntu 22.04.5 LTS x86-64, Docker Engine 29.1.3 |
| 그래픽과 연산 | X11·OpenGL, GeForce RTX 3080, NVIDIA 드라이버 595.99.02. 공식 예제는 CPU에서 물리·정책을 계산하고 GPU로 화면을 그린다. |

<a id="install"></a>

## 새 PC에 설치

Git과 Docker Engine이 설치된 x86-64 Ubuntu 데스크톱에서 처음 한 번 실행한다. 그래픽 세션은 X11 또는 XWayland를 사용한다. [Docker Engine 설치](https://docs.docker.com/engine/install/ubuntu/)

**Ubuntu 데스크톱 터미널**

```bash
git clone --branch dev https://github.com/tokengeoji/g1-edu-loco.git ~/g1-edu-loco-sim
cd ~/g1-edu-loco-sim
./simulation/mujoco/official/setup-container.sh --stairs
```

`--stairs`는 호스트에서 저자가 공개한 파일을 받아 해시를 검증한다. 컨테이너에서는 네트워크 없이 실행한다. Google Drive 다운로드를 수동으로 받은 경우 호스트에서 먼저 `python3 simulation/policy/prepare.py --archive "/실제/파일/경로.zip"`을 실행한다. [저자 ZIP](https://drive.google.com/file/d/10tQylYHdKLVDVnmVHrygLB70neHnPdoF/view)

기존 설치를 갱신하려면 열려 있는 보행 창과 텔레옵을 닫은 뒤 **Ubuntu 시뮬레이션 PC의 저장소**에서 실행한다.

```bash
cd ~/g1-edu-loco-sim
git pull --ff-only origin jsj
./simulation/mujoco/official/setup-container.sh --stairs
```

시뮬레이션 컨테이너의 첫 번째 셸에서 `g1-sim`을 새로 시작하고, 두 번째 셸에서 `g1 teleop`을 다시 열어 `8 → Enter`를 누른다.

<a id="어떤-모델과-가중치가-동작하나"></a>

[Unitree 공식 G1 모델·보행 정책·학습 구성](../locomotion-training-data.md) · [이 PC의 환경 점검과 문제 해결](reference.md) · [실기체 사용 가이드](../real/README.md)

### Unitree 평지 접근에서 Stair로 전환

지정된 별도 Linux Sim PC에서 평지 정렬과 정책 전환을 검증한다. PPO 210 체크포인트 해시, 네 정렬 조건, 전체 75개 계단 조건, 미끄럼 실패 처리, 실행 명령과 장비별 결과를 실험 기록에서 확인할 수 있다. [전환 시험 안내](../experiments/2026-12-12-stair-entry/README.md)
