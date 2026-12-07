<!-- Author: Codex (IIC) -->
# Sim · 연구실 MuJoCo 컨테이너 환경 점검

[공식 G1 예제 실행 및 현재 버전](README.md) · [실기체 사용 가이드](../real/README.md)

<a id="communications"></a>

## PC1·PC2·개발 PC의 역할과 통신

실기체와 시뮬레이터 모두 이 저장소의 **PC2 키보드 프로그램 `g1 teleop`**과 Unitree 공식 C++ `LocoClient`를 사용한다. 숫자 키와 Enter 확인은 연구실 코드가 처리한다. 고수준 보행 요청은 SDK2 DDS로 전달된다. [PC2 텔레옵](../../src/g1_teleop/control.py) · [Unitree LocoClient](https://github.com/unitreerobotics/unitree_sdk2/blob/aaf69cb56c9d5ed63d8b284008ec3a8ab999bec1/include/unitree/robot/g1/loco/g1_loco_client.hpp)

| 기능 | 실기체 | MuJoCo 개발 PC |
| --- | --- | --- |
| 보행 명령 | PC2 → `eth0`의 DDS 도메인 0 → 로봇 내부 `sport` 서비스 | 컨테이너의 PC2 텔레옵 → `lo`의 DDS 도메인 0 → 프로젝트 `sport` 서비스 → MuJoCo. 프로젝트가 속도와 모드 요청을 공식 C++ 제어기의 가상 조종기 입력으로 변환한다. `g1_ctrl`은 `rt/lowstate`를 읽고 `rt/lowcmd`에 관절 목표·게인을 발행한다. [시뮬레이터 서비스](../../simulation/mujoco/official/sdk/loco_service.cpp) |
| 관절·기체 상태 | 로봇의 HG `rt/lowstate`와 추정기 `rt/odommodestate`를 PC2에서 구독 | 같은 DDS 토픽·메시지 형식으로 29축 각도·속도·구동 토크, IMU, 월드 좌표의 골반 위치·속도를 발행한다. 온도 필드의 0은 모형의 기본값이며 발열 측정에는 사용할 수 없다. |
| 전방 영상·깊이 | PC2에 USB로 연결한 D435i를 사용한다. 연구실 기체의 별도 전방 RGB 발행기도 있다. Windows 개발 PC는 SSH 중계를 통해 영상을 받는다. [실기체 영상 경로](../real/README.md) | `g1 camera start`로 장면에서 계산한 640×480 컬러·깊이를 Foxy에서 발행한다. `/g1/head/color/image_raw`는 BGR8, `/g1/head/depth/image_rect_raw`는 16UC1(mm)이다. 각각의 `camera_info`와 `/tf`를 함께 제공한다. |
| LiDAR | 기체에 설치한 센서와 드라이버가 측정·발행한다. | `g1 lidar start`로 `mid360_link`에서 16×360개 광선을 쏴 `/g1/lidar/points`로 XYZ(m)를 발행한다. 카메라는 최대 30 Hz, LiDAR는 최대 10 Hz이며, ROS 센서 구독 QoS는 Best Effort다. [센서 모델](../../simulation/mujoco/official/g1_sensors.py) · [ROS 발행기](../../simulation/mujoco/official/ros_sensors.py) |
| 개발 PC 연결 | PC1·PC2는 물리 기체 안에 있고, 개발 PC가 PC2에 SSH로 접속한다. [Real 가이드](../real/README.md) | 한 컨테이너 안에서 시뮬레이션 서비스와 PC2 프로그램을 별도 프로세스로 실행한다. 셸은 `docker exec`로 연다. Docker 네트워크는 `none`이고 DDS는 컨테이너 내부에서만 교환된다. |

<a id="walk-ids"></a>

### 실기체 보행 번호와 공개 제어기의 상태

실기체의 PC2 프로그램은 Unitree SDK의 `LocoClient`를 호출한다. `Start()`는 기체의 서비스에 `SetFsmId(500)`을 보낸다. 제조사의 RL Lab은 다른 배포 경로로 29축 제어기 `g1_ctrl`의 소스와 정책을 제공한다. 공식 Sim2Real 안내도 이 프로그램을 실행할 때 기체 내장 제어 서비스를 종료하도록 명시한다. 확인한 공개 자료에는 출고 `ai_sport`의 500·501과 동일하다고 명시된 실행 파일·가중치가 없다. [SDK의 Start](https://github.com/unitreerobotics/unitree_sdk2/blob/aaf69cb56c9d5ed63d8b284008ec3a8ab999bec1/include/unitree/robot/g1/loco/g1_loco_client.hpp#L213-L218) · [RL Lab 배포 안내](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/README.md#sim2real)

| PC2 키 | SDK 보행 서비스에 요청하는 값 | 이 심에서 실행하는 공식 `g1_ctrl` 상태 |
| --- | --- | --- |
| `v → Enter` | 500 일반 보행 | 요청에 수락을 회신하고 이전 FSM을 유지한다. 키보드에는 500 진입 미확인이 표시된다. |
| `8 → Enter` | 501 허리 3축 보행 | `Velocity`(3). 공개 정책이 다리 12축, 허리 3축, 양팔 14축을 제어한다. |
| `2 → Enter` | 802 Run | SDK 호환 ID는 802로 회신하며 공개 제어기는 기립 상태인 `FixStand`를 사용한다. 가상 지지가 현재 자세를 유지한다. `command`에 방향 요청이 표시돼도 `limited_command_target`은 세 축 모두 0이다. 속도 요청을 수락해도 전후진하지 않는다. |
| `0 → Enter` | 1 댐핑 | `Passive`(1). 공식 수동 감쇠 설정을 쓴다. |
| `1 → Enter` | 4 잠금 기립 | `FixStand`(2). 배포 설정의 관절 목표와 게인을 쓴다. |

`f`로 SDK 호환 FSM을, `g1-sim status`의 `native_state`로 공개 제어기의 실제 상태를 확인한다. `g1-sim status`의 `command`는 PC2에서 전달한 속도이며, `limited_command_target`은 배포 설정의 범위를 적용한 목표값이다. 정책에는 SDK 조종기 필터를 거친 입력이 들어간다. [공식 속도 관측 코드](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/include/isaaclab/envs/mdp/observations/observations.h#L111-L122)

802에서 보행을 생성하지 않는 동작은 12월 7일 연구실의 키보드 전후진 결과를 재현한다. 12월 7일 시험에서 802의 옆걸음과 선회 결과는 기록되지 않았다. 과거 별도 802 선회 시험에서는 전방 변위가 기록됐다. 그 밖의 실기체 모드 지원 범위는 위 표와 같다. 502는 과거 연구실 심의 기립 대기 번호였다. 연구실 기체에서 관찰한 802는 출고 Run 모드다. [공개 상태·전환·게인 정의](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/config.yaml) · [과거 502 정의](https://github.com/tokengeoji/g1-edu-loco/blob/fe625356a15df37c78bdb6b31c52821f2f4f71c3/simulation/session/fsm.py#L9-L22) · [실기체 시험 기록](../teleop-802-501-comparison.md)

### 12월 7일 29축 모델 재현 검사

평지 29축 모델에서 각 방향으로 1초간 ±0.30 m/s를 요청했다. 501에서 골반의 월드 x 변위는 전진 +0.150 m, 후진 −0.139 m였다. 802에서는 두 방향 모두 0 m였고, 501과 802에서 각각 500을 요청했을 때는 기존 FSM이 유지됐다. `k` 입력 후 제어기 속도 목표는 0이었다.

이 측정은 MuJoCo 3.3.7에서 저장소의 텔레옵과 29축 시뮬레이터 코드, 고정된 공개 ONNX 가중치를 사용한 오프라인 검사다. 검사에서는 DDS 전송과 네이티브 `g1_ctrl` 프로세스를 프로세스 내부 어댑터로 대체했다. 실기체의 보폭이나 배포 Docker 이미지의 종단 간 측정값으로 쓰지 않는다. [실기체 시험의 확인 범위](../teleop-802-501-comparison.md)

### 로봇 모델과 센서

개발 장면은 `unitree_mujoco`의 `scene_29dof.xml`과 `g1_29dof.xml`에서 만든다. 제조사 원본과 개발 장면을 MuJoCo 3.2.3에서 각각 읽어 질량·관성, 관절 범위·감쇠·마찰손실·아마추어 관성, 액추에이터 한계, 충돌 형상 위치·마찰·접촉 마스크가 일치하는지 확인했다. 첫 기립과 대기 중에는 연구실 실행기가 시뮬레이션의 시작 자세를 유지하면서 모터·IMU 상태를 보낸다. 제조사의 순정 뷰어 예제에서는 조작자가 탄성 지지대를 다룬다. 공개 `Velocity`를 선택하면 지지를 해제하고 정책이 속도 0에서도 작동한다. 이 상태에서는 고정된 위치에 머문다는 보장이 없다. 기본 물리 스텝은 2 ms, 중력은 −9.81 m/s²다. 설치된 로봇 XML·장면 XML·FSM 설정·보행 배포 설정·ONNX 파일 5개의 SHA-256은 고정한 Git 리비전의 원본과 각각 일치했다. [Unitree 모델과 장면](https://github.com/unitreerobotics/unitree_mujoco/tree/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/g1)

전방 카메라는 좌우 영상의 공통 시야와 가림을 검사해 깊이를 계산한다. LiDAR는 각 광선의 첫 교점을 사용한다. 두 센서의 위치는 29축 URDF에서 가져온다. 몸체에 먼저 막힌 LiDAR 광선은 뒤의 지형을 관측하지 못한다. 실물 센서의 노이즈·반사 강도·시간별 스캔 패턴·개별 보정값은 모델링하지 않았다. [장면과 센서 장착점](../../simulation/mujoco/official/prepare_g1_edu.py)

<a id="stair-depth"></a>

### 계단 보행에 필요한 깊이와 D435i 재현 계획

| 구분 | 실험에서 사용할 데이터 | 용도 |
| --- | --- | --- |
| D435i에서 기록 | 픽셀별 원시 깊이(USB `Z16`, ROS에서 정류된 `16UC1`), 1단위당 미터, 해당 해상도의 내부 보정값, 광학 좌표계, 촬영 시각 | 픽셀을 카메라 기준 3차원 점으로 복원한다. 깊이는 광축 방향 거리이며 값 0은 결측이다. RGB는 모서리를 눈으로 대조할 때 쓴다. |
| G1에서 함께 기록 | 카메라와 몸통 사이의 장착 위치·방향, 각 영상 시각에 맞춘 기체 IMU 자세·각속도와 관절 각도·속도. 지지발은 다리 자세와 접촉 추정값을 함께 사용 | 허리 세 축이 움직이면 몸통 카메라도 움직인다. 촬영 순간의 자세로 3차원 점을 중력·지지발 기준에 놓는다. |
| 영상과 자세에서 계산 | 지지발에서 첫 단 모서리까지의 거리·접근 각도, 인접 디딤면 사이의 높이 차, 보이는 디딤면의 깊이·폭, 발바닥이 모서리 여유를 두고 들어갈 영역 | 오르막과 내리막을 구분하고 다음 발을 놓을 후보를 찾는다. 가려진 모서리나 깊이가 비어 있는 영역은 미확인으로 남긴다. |

현재 `g1 camera start`는 몸통 장착점에서 본 장면의 깊이를 640×480, 최대 30 Hz, 수직 시야각 58°, 실험 유효 범위 0.30~3.00 m로 렌더링한다. ROS 출력은 `16UC1`(mm)과 `CameraInfo`다. 범위와 50 mm 기준선으로 인한 기하학적 가림을 적용한다. 실물의 적외선 스테레오 매칭·재질에 따른 결측은 추가 실측 대상이다. [센서별 한계](sensor-limits.md) [가상 카메라 구현](../../simulation/mujoco/official/g1_sensors.py) · [RealSense 깊이 좌표와 단위](https://dev.realsenseai.com/docs/projection-in-realsense-sdk-2-0/) · [RealSense의 스테레오 깊이 결측 설명](https://dev.realsenseai.com/docs/depth-post-processing-for-intel-realsense-depth-camera-d400-series/)

실기체와의 비교는 다음 순서로 진행할 계획이다.

1. 줄자로 잰 같은 계단을 여러 거리·각도에서 촬영한다. 앞 바닥과 첫 두 단이 보이는 장면부터 기록하고, 내려다볼 때 가려지는 앞 모서리도 따로 기록한다. 선택한 실물 깊이 프로필의 내부 보정값·장착 자세·깊이 단위·실제 프레임 간격을 가상 카메라에 맞춘다. [실기체 기록 항목](../stair-analysis.md#data)
2. 이상적인 렌더 깊이를 기준으로 보관한다. 실측한 거리별 깊이 오차, 모서리 결측률, 촬영부터 수신까지의 지연·누락을 반영한 영상을 같은 ROS 형식으로 만든다. 주행 중 자세는 실기체와 같이 IMU와 관절로 추정하고, MuJoCo가 정확히 아는 카메라 자세와 계단 치수는 검증 기준으로 쓴다.
3. 같은 계단 분석 코드에 실물·가상 영상을 각각 넣어 첫 모서리 거리, 단높이, 디딤면 깊이의 오차와 모서리에서 관측 가능한 비율을 비교한다. 현재 저장소에는 이 실물 대조 결과가 없다. [측정 및 발 디딤 후보 판정](../stair-analysis.md)

기본 Unitree `g1_ctrl`의 `Velocity` 정책은 기체 각속도·중력 방향·속도 명령·관절 상태·이전 행동을 입력받는다. 카메라를 켜면 관측과 기록이 가능하다. 계단을 보며 발을 옮기려면 깊이 영상 이력을 읽는 계단 정책 또는 디딤 후보를 보행 동작으로 옮기는 제어기가 필요하다. 저장소의 별도 계단 정책 실험은 깊이 영상 이력과 기체 상태를 함께 사용한다. [Unitree 기본 정책 입력](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0/params/deploy.yaml) · [별도 계단 정책 실험](../../simulation/policy/README.md)

<a id="native-motion"></a>

### 이전 모드 대응에서 측정한 거리 (12월 3일)

당시 버전에서는 500과 501을 모두 공개 제어기의 `Velocity`에 연결했다. 현재 버전의 보행 진입 키는 `8`이다. 2026년 12월 3일 평지에서 `g1 teleop --waist-3dof`를 가상 터미널로 실행했다. `8 → Enter`, `v → Enter` 순서로 501과 500 요청을 확인했다. 각 키를 시험하기 전에 장면과 제어기를 초기화했다. 기립 상태에서 `v → Enter`를 누르고 `native_state=Velocity`, `startup_support=false`를 확인했다. 별도 실험에서는 `FixStand` 대기를 41초 유지한 동안 골반과 관절의 위치가 초기값과 같았다. 0.7초 기다린 뒤 PC2 기본 배율로 같은 키를 약 0.09초마다 반복해 약 3초의 물리 시간 동안 골반 위치와 방위를 측정했다. 아래 값은 방향당 1회, 시작 방위 기준이다. [정지·전진·후진·옆걸음·대각선·회전 9회 측정 CSV](../experiments/2026-12-03-mujoco-teleop/g1-ctrl-pc2.csv)

| 입력 | SDK 속도 요청 | 골반에서 관찰한 이동 |
| --- | --- | --- |
| `k` 정지 | 속도 0 | 전방 −1.07 cm, 좌측 −0.02 cm |
| `i` / `,` | 전후 ±0.30 m/s | 전진 64.69 cm / 후진 58.78 cm |
| `J` / `L` | 좌우 ±0.10 m/s | 좌측 0.60 cm / 우측 0.49 cm |
| `U` / `O` | 전진 0.15 m/s와 좌우 ±0.10 m/s | 전방 4.08 cm·좌측 2.28 cm / 전방 4.07 cm·우측 2.55 cm |
| `j` / `l` | 회전 ±0.30 rad/s | 좌회전 4.45° / 우회전 1.25° |

모든 시험에서 공식 제어기가 보내는 허리 세 축의 목표각을 받았다. 이 설정에서 옆걸음 요청은 제어기에 전달됐고 횡변위는 1 cm 미만이었다. 실기체에서 운영자가 관찰한 큰 옆걸음과 빠른 발 디딤은 [실기체 기록](../teleop-802-501-comparison.md)에 있다.

<a id="direction-test"></a>

### 이전 Python 제어기의 방향별 측정 (교체 전)

아래 표와 두 CSV는 공개 C++ 제어기를 연결하기 전, 연구실 Python 제어기와 RL Gym 모델로 측정한 기록이다. 2026년 12월 3일, 평지의 MuJoCo 3.2.3에서 PC2 텔레옵을 가상 터미널로 실행해 실제 SDK2 경로를 시험했다. 키마다 초기 자세로 복원하고 정지한 뒤, 같은 키를 0.15초 간격으로 반복했다. 표는 정지 키를 누르기 직전인 시뮬레이션 3.02초 시점의 **골반 위치와 방향**이다. 전방·좌측은 각 시험의 시작 방위를 기준으로 하며 왼쪽 회전이 양수다. 각 조건당 1회 측정했다.

| 입력 | 기본 배율에서 전방 / 좌측 변위 (cm) | 기본 배율에서 회전 | 선속도 2배에서 전방 / 좌측 변위 (cm) | 선속도 2배에서 회전 |
| --- | ---: | ---: | ---: | ---: |
| `i` 전진 | +77.8 / +0.3 | +0.6° | — | — |
| `,` 후진 | −61.4 / +1.4 | −1.2° | — | — |
| `u` 전진 좌회전 | +2.9 / +0.3 | +3.5° | +77.8 / +17.1 | +23.1° |
| `o` 전진 우회전 | +2.9 / +1.1 | −2.6° | +75.6 / −10.6 | −20.6° |
| `m` 후진 우회전 | −4.0 / +0.7 | −4.2° | −59.3 / +13.9 | −17.5° |
| `.` 후진 좌회전 | −21.0 / −1.6 | +11.7° | −66.3 / −5.1 | +13.9° |
| `U` 왼쪽 앞 대각선 | +3.6 / +2.5 | −2.6° | +84.9 / +35.3 | −0.3° |
| `O` 오른쪽 앞 대각선 | +3.5 / −2.9 | +3.0° | +83.8 / −45.8 | −3.3° |
| `M` 왼쪽 뒤 대각선 | −4.6 / +0.6 | −0.2° | −74.0 / +41.9 | +2.8° |
| `>` 오른쪽 뒤 대각선 | −23.1 / −2.0 | −3.1° | −73.1 / −32.9 | −3.3° |
| `j` 제자리 좌회전 | −0.9 / −0.2 | +5.3° | — | — |
| `l` 제자리 우회전 | 0.0 / +1.9 | −1.5° | — | — |
| `J` 왼쪽 옆걸음 | −1.3 / +0.7 | +0.4° | −1.2 / +1.9 | −1.7° |
| `L` 오른쪽 옆걸음 | −1.1 / −0.6 | +2.3° | −0.7 / −3.8 | +1.3° |

**이전 시험의 선속도 2배 조건.** 텔레옵의 기본 배율에서 소문자 `w`를 8번 따로 눌러 `선속도 2배 · 회전 1배`를 확인한다. 이때 `u/o/m/.`가 요청하는 전후 속도의 크기는 0.15에서 0.30 m/s로 올라간다. 표의 — 항목은 선속도 배율만 바꿔도 요청 벡터가 같아서 재측정하지 않았다. `i/,`는 직진 상한이 ±0.30 m/s이고, `j/l`는 회전만 요청한다. [PC2 키 매핑과 배율](../../src/g1_teleop/control.py)

대각선 키는 기본 배율에서 전후 ±0.15 m/s와 좌우 ±0.10 m/s를 함께 보낸다. 네 방향 모두 요청 회전속도는 0이며, 표의 회전 값은 시험 중 실제로 바뀐 골반 방위다. 소문자 선회 키는 좌우 속도 0과 회전 ±0.30 rad/s를 요청한다. 심은 공개 배포 설정에 따라 정책의 회전 입력을 ±0.20 rad/s로 제한한다. [PC2 키 정의](../../src/g1_teleop/control.py) · [Unitree 정책 입력 범위](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0/params/deploy.yaml#L11-L17)

12월 3일 실기체에서 여러 방향의 이동을 관찰한 기록에는 실제 FSM 회신값이 없다. 12월 7일 실기체 시험에서는 501에서 전후진했고 500 진입은 미확인이었다. 이 표의 측정은 모두 심의 501에서 진행했다. 심의 표는 Unitree RL Lab 공개 정책을 MuJoCo에서 실행했을 때의 결과다. `501`이라는 모드 번호만으로 출고 보행기와 같은 보폭이나 디딤 주기를 보장할 수 없다. [실기체 시험 기록](../teleop-802-501-comparison.md)

**심에서 발을 몇 번 다시 디뎠나.** 별도 평지 시험에서는 초기 자세가 안정되도록 0.76초 기다린 뒤, 각 키의 기본 속도 벡터를 MuJoCo 제어기에 직접 입력했다. 그 값을 3.02초간 유지하고 물리 시간 2 ms마다 양발의 바닥 접촉을 확인했다. 한 발의 발바닥 접촉점 네 개가 모두 40 ms 이상 떨어졌다가 다시 닿으면 착지 1회로 셌다. 전진(`i`)은 왼발 5회·오른발 4회, 후진(`,`)은 양발 각 4회였다. 옆걸음(`J/L`)과 대각선 `U/O/M`은 이 기준에서 0회였고, 오른쪽 뒤 대각선(`>`)은 왼발 2회·오른발 3회였다. 발바닥 일부를 지면에 댄 채 체중을 옮기거나 미끄러지는 동작은 이 횟수에 포함되지 않는다. [발 접촉 시험 CSV](../experiments/2026-12-03-mujoco-teleop/foot-contacts.csv)

키 입력 시험 CSV에는 기본 배율에서 한 번 누른 시험(`tap`)과 반복한 시험(`held`), 선속도 2배 시험을 합쳐 34회가 들어 있다. 전방·좌측 변위(m), 방위 변화(°), SDK 요청 속도를 시험별로 확인할 수 있다. 마지막 열의 빈칸은 저장한 터미널 출력에 수락 횟수 요약이 없었던 경우다. [방향 키 시험 CSV](../experiments/2026-12-03-mujoco-teleop/direction-trials.csv)

### 버전과 호환 범위

| 항목 | MuJoCo 개발 이미지에서 확인한 값 | PC2와의 관계 |
| --- | --- | --- |
| 운영체제·런타임 | Ubuntu 20.04.6 x86-64, Python 3.8.10, MuJoCo 3.2.3, C++ ONNX Runtime 1.22.0, Python ONNX Runtime 1.17.3 | PC2 컨테이너는 Ubuntu 20.04 ARM64다. |
| ROS 2·DDS | Foxy, `rmw_cyclonedds_cpp` 0.7.11, Cyclone DDS C·Python 0.10.2, 도메인 0 | PC2도 Foxy·Cyclone DDS 0.10.2와 같은 `unitree_ros2` 메시지 소스 `668d1ec`을 사용하도록 구성했다. |
| Unitree SDK2 | C++ 2.0.0 (`aaf69cb`), Python 패키지 1.0.1 (`814556d`) | PC2 이미지가 사용하는 SDK 커밋과 같다. C++ 텔레옵은 SDK에 포함된 DDS 라이브러리를, ROS 2 센서는 위 Foxy 미들웨어를 사용한다. |
| 고수준 서비스 | `sport` API 1.0.0.0. 상태 조회의 패키지 버전 표시는 `MuJoCo simulation` | 실제 기체의 PC1 펌웨어와 `ai_sport` 버전은 실기체에서 확인한다. |

시뮬레이터 이미지의 ROS 검사는 로드된 DDS 라이브러리와 Image·CameraInfo·LowState 직렬화를 확인한다. 실제 PC1·PC2와 Windows 간 네트워크 지연이나 USB 동작은 실기체에서 측정할 항목이다. [시뮬레이터 이미지](../../simulation/mujoco/official/Dockerfile) · [PC2 이미지](../../docker/base/Dockerfile) · [Windows 이미지](../../docker/windows/Dockerfile) · [빌드 검사](../../docker/tools/verify-foxy.py)

<a id="version-check"></a>

## 설치 버전 다시 확인하기

**Ubuntu 데스크톱 터미널 · 설치된 엔진, 패키지와 공식 소스 버전 확인**

```bash
docker exec -i jsj-g1-mujoco-official python - <<'PYVERS'
import platform
import mujoco, numpy, onnxruntime, torch, yaml

print("MuJoCo engine", mujoco.mj_versionString(), " / Python package", mujoco.__version__)
print("Python", platform.python_version(), " / PyTorch", torch.__version__, " / CUDA build", torch.version.cuda)
print("NumPy", numpy.__version__, " / PyYAML", yaml.__version__)
print("Python ONNX Runtime", onnxruntime.__version__)
PYVERS
docker exec jsj-g1-mujoco-official python /opt/g1/verify-foxy.py
docker exec jsj-g1-mujoco-official dpkg-query -W ros-foxy-rmw-cyclonedds-cpp
docker exec jsj-g1-mujoco-official git --git-dir=/opt/unitree_ros2/.git rev-parse HEAD
docker exec jsj-g1-mujoco-official git -C /opt/unitree_rl_gym rev-parse HEAD
docker exec jsj-g1-mujoco-official ldd /opt/unitree_rl_lab/deploy/robots/g1_29dof/bin/g1_ctrl
docker exec jsj-g1-mujoco-official sha256sum /opt/unitree_rl_lab/deploy/robots/g1_29dof/config/policy/velocity/v0/{exported/policy.onnx,params/deploy.yaml}
docker exec jsj-g1-mujoco-official g1-sim status
```

**Ubuntu 데스크톱 터미널 · 호스트와 컨테이너 OS, Docker, NVIDIA 드라이버 확인**

```bash
grep '^PRETTY_NAME=' /etc/os-release
docker exec jsj-g1-mujoco-official grep '^PRETTY_NAME=' /etc/os-release
docker version --format '{{.Server.Version}}'
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
```

<a id="update"></a>

## 기존 설치 갱신

호스트에서 체크아웃과 이미지를 갱신한다. 스크립트가 새 이미지를 빌드한 뒤 기존 작업 컨테이너를 정지·백업하고 새 컨테이너를 같은 이름으로 시작한다. 바인드 마운트한 저장소, 장면과 캡처는 호스트에 보존된다. 같은 이미지이면 기존 컨테이너를 사용한다. 다른 작업 폴더에서 만든 동명 컨테이너가 있으면 해당 폴더와 마운트를 확인한다. [설치 스크립트](../../simulation/mujoco/official/setup-container.sh)

```bash
cd ~/g1-edu-loco-sim
git pull --ff-only origin jsj
./simulation/mujoco/official/setup-container.sh
```

<a id="gpu"></a>

## GPU 렌더링과 성능 확인

준비 스크립트는 NVIDIA CDI를 사용할 수 있는 PC에서 모든 NVIDIA GPU를 컨테이너에 전달한다. 연구실 PC에서는 RTX 3080이 MuJoCo 창을 그리고, 공개 예제의 물리 계산과 보행 정책 추론은 CPU에서 실행된다. 작성한 PyTorch 코드에서는 CUDA 12.1을 사용할 수 있다. NVIDIA CDI가 없는 PC에서는 소프트웨어 렌더링을 사용한다. CPU 및 메모리 사용량에는 별도의 Docker 상한을 두지 않는다. `/dev/shm`의 크기 상한은 호스트 메모리 용량에 맞춘다.

이 PC의 논리 CPU 32개와 시스템 메모리 62.5 GiB는 데스크톱 및 다른 작업과 공유한다. 공유 메모리도 사용한 만큼만 할당된다. Ubuntu 호스트에서 `docker ps`로 실행 중인 컨테이너를 확인한다. MuJoCo 작업에 필요한 컨테이너는 `jsj-g1-mujoco-official` 하나다. [Docker 자원 제한](https://docs.docker.com/engine/containers/resource_constraints/) · [NVIDIA CDI](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html)

**이 PC에서 측정한 렌더링 시간.** 2490×1376 해상도에서 같은 G1 장면을 화면에 표시하지 않고 3프레임 예열 후 12프레임을 그렸다. 프레임당 렌더링 시간의 중앙값은 CPU 소프트웨어 렌더러 `llvmpipe`에서 **251 ms**, RTX 3080에서 **0.80 ms**였다. 이 수치는 OpenGL 그리기가 끝날 때까지의 시간이다. 실제 뷰어의 프레임 속도에는 물리 계산, 정책 추론과 화면 표시도 영향을 준다.

**Ubuntu 호스트**에서 `docker stats --no-stream`으로 실행 중인 컨테이너의 CPU·메모리 사용량을 확인한다. **작업 컨테이너 안**에서는 아래 명령으로 PyTorch가 보는 GPU를 확인할 수 있다.

```bash
python -c 'import torch; print("PyTorch", torch.__version__, "CUDA", torch.version.cuda, "GPU count", torch.cuda.device_count())'
```

<a id="display"></a>

## 창이 뜨지 않을 때

로그인한 Ubuntu 그래픽 데스크톱의 터미널에서 `echo "$DISPLAY"`로 X11 디스플레이가 지정됐는지 확인한다. `g1-sim`은 오류 메시지를 실행한 셸에 표시한다. X11이 `Authorization required` 또는 `Failed to open display`를 출력하면 호스트의 그래픽 터미널에서 현재 로컬 계정에만 표시 권한을 준 뒤 컨테이너 안에서 `g1-sim`을 다시 실행한다.

```bash
xhost "+SI:localuser:$(id -un)"
```

이번에 추가한 권한은 재생을 끝낸 뒤 같은 터미널에서 `xhost "-SI:localuser:$(id -un)"`로 회수할 수 있다.

<a id="model"></a>

<a id="어떤-모델과-가중치가-동작하나"></a>

## 컨테이너에 포함된 Unitree 원본

공식 29축 모델은 `/opt/unitree_mujoco/unitree_robots/g1/`, 제어기 설정과 정책은 `/opt/unitree_rl_lab/deploy/robots/g1_29dof/config/`에 있다. `g1-sim`은 PC2 키보드와 센서를 이 제어기에 연결하는 연구실 실행기다.

Unitree의 **순정 C++ 뷰어와 저수준 DDS 연결**만 시험하려면 먼저 `g1-sim` 창을 닫는다. 같은 컨테이너의 첫 번째 셸에서 `unitree_mujoco -r g1 -s scene_29dof.xml -i 0 -n lo`, 두 번째 셸에서 `g1_ctrl --network lo`를 실행한다. 제어기가 `Passive`로 시작하며 29개 모터에 댐핑 명령을 보낸다. 제조사의 전체 게임패드 실습에는 Linux 조이스틱 장치와 공식 안내의 조이스틱·가상 지지대 설정이 추가로 필요하다. 이 PC에서 키보드로 걷는 기본 절차는 [Sim 시작 가이드](README.md)에 있다. [Unitree Sim2Sim 원문](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/README.md#sim2sim)

### 12축 RL Gym 예제

`g1-play`는 `/opt/unitree_rl_gym`에 설치한 Unitree 예제 `deploy/deploy_mujoco/deploy_mujoco.py`에 `g1.yaml`을 전달한다. 중복 창을 막고 종료 시 렌더링 스레드를 기다리는 처리는 연구실 컨테이너 실행기에 있다. Python 의존성은 이미지에 직접 설치한다. [Dockerfile](../../simulation/mujoco/official/Dockerfile) · [g1-play](../../simulation/mujoco/official/g1-play) · [뷰어 종료 처리](../../simulation/mujoco/official/run_viewer.py)

[Unitree 공식 G1 모델·보행 정책·학습 구성](../locomotion-training-data.md) · [연구실 실기체와 Isaac Gym 학습 과제 비교](../real-vs-isaacgym.md)
