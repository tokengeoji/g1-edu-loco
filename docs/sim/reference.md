<!-- Author: Codex (IIC) -->
# Sim · 연구실 MuJoCo 컨테이너 환경 점검

[공식 G1 예제 실행 및 현재 버전](README.md) · [실기체 사용 가이드](../real/README.md)

<a id="communications"></a>

## PC1·PC2·개발 PC의 역할과 통신

실기체와 시뮬레이터 모두 이 저장소의 **PC2 키보드 프로그램 `g1 teleop`**과 Unitree 공식 C++ `LocoClient`를 사용한다. 숫자 키와 Enter 확인은 연구실 코드가 처리한다. 고수준 보행 요청은 SDK2 DDS로 전달된다. [PC2 텔레옵](../../src/g1_teleop/control.py) · [Unitree LocoClient](https://github.com/unitreerobotics/unitree_sdk2/blob/aaf69cb56c9d5ed63d8b284008ec3a8ab999bec1/include/unitree/robot/g1/loco/g1_loco_client.hpp)

| 기능 | 실기체 | MuJoCo 개발 PC |
| --- | --- | --- |
| 보행 명령 | PC2 → `eth0`의 DDS 도메인 0 → 로봇 내부 `sport` 서비스 | 컨테이너의 PC2 텔레옵 → `lo`의 DDS 도메인 0 → 프로젝트 `sport` 서비스 → MuJoCo. 서비스가 받은 요청은 내부 Unix 소켓으로 물리 프로세스에 전달한다. [시뮬레이터 서비스](../../simulation/mujoco/official/sdk/loco_service.cpp) |
| 관절·기체 상태 | 로봇의 HG `rt/lowstate`와 추정기 `rt/odommodestate`를 PC2에서 구독 | 같은 DDS 토픽·메시지 형식으로 29축 각도·속도·구동 토크, IMU, 월드 좌표의 골반 위치·속도를 목표 50 Hz로 발행한다. 온도 필드의 0은 모형의 기본값이며 발열 측정에는 사용할 수 없다. |
| 전방 영상·깊이 | PC2에 USB로 연결한 D435i를 사용한다. 연구실 기체의 별도 전방 RGB 발행기도 있다. Windows 개발 PC는 SSH 중계를 통해 영상을 받는다. [실기체 영상 경로](../real/README.md) | `g1 camera start`로 장면에서 계산한 320×240 컬러·깊이를 Foxy에서 발행한다. `/g1/head/color/image_raw`는 BGR8, `/g1/head/depth/image_rect_raw`는 16UC1(mm)이다. 각각의 `camera_info`와 `/tf`를 함께 제공한다. |
| LiDAR | 기체에 설치한 센서와 드라이버가 측정·발행한다. | `g1 lidar start`로 `mid360_link`에서 16×360개 광선을 쏴 `/g1/lidar/points`로 XYZ(m)를 발행한다. 카메라·LiDAR는 목표 10 Hz이며, ROS 센서 구독 QoS는 Best Effort다. [센서 모델](../../simulation/mujoco/official/g1_sensors.py) · [ROS 발행기](../../simulation/mujoco/official/ros_sensors.py) |
| 개발 PC 연결 | PC1·PC2는 물리 기체 안에 있고, 개발 PC가 PC2에 SSH로 접속한다. [Real 가이드](../real/README.md) | 한 컨테이너 안에서 시뮬레이션 서비스와 PC2 프로그램을 별도 프로세스로 실행한다. 셸은 `docker exec`로 연다. Docker 네트워크는 `none`이고 DDS는 컨테이너 내부에서만 교환된다. |

### 어떤 모드와 하드웨어 동작을 재현하나

| 텔레옵 입력 | MuJoCo 동작 |
| --- | --- |
| 시작 또는 `8` → Enter | **FSM 501**에서 균형 기립한다. 이동 중에는 Unitree RL Lab의 29축 `velocity/v0` 정책이 허리 요·롤·피치를 포함한 29개 목표를 출력한다. 실기체 501의 출고 가중치는 확인되지 않았다. [공개 가중치·배포 설정](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0) |
| `0` → Enter | **FSM 1 댐핑**으로 전환해 관절에 속도 감쇠만 적용한다. 체중을 스스로 지탱하지 못해 넘어질 수 있다. SDK의 `SetFsmId(0)`은 별도의 제로 토크 모드다. |
| `1` 또는 `3` → Enter | **FSM 4 잠금 기립** 또는 **FSM 2 위치 제어 쪼그림**. 목표 자세까지 관절을 움직이며 보행 속도 요청은 거부한다. |
| `4` → Enter | 501의 균형 모드 0. 속도 목표가 0이고 양발이 안정되면 기립 제어로 돌아간다. |

`f`로 SDK가 응답한 FSM을 확인한다. 모터 12·13·14번이 허리 요·롤·피치다. 격리한 MuJoCo에서 전진 0.30 m/s와 회전 0.05 rad/s를 약 2초간 입력하고 정지했을 때, 4초간 수신한 LowState 199개에서 세 축의 변화폭은 각각 **0.93°, 2.63°, 1.03°**였다. 같은 구간의 골반 월드 x 변위는 +0.635 m였다. 기립과 댐핑은 이 저장소에서 구현한 물리 제어이며, 넘어진 장면은 `g1-sim reset`으로 초기화한다. [모드·관절 구현](../../simulation/mujoco/official/g1_walk.py) · [Unitree 고수준 보행 API](https://support.unitree.com/home/en/G1_developer/sport_services_interface)

카메라는 단일 핀홀 모델과 깊이 렌더링을 사용하고 LiDAR는 장면 기하와 광선의 교점을 구한다. 두 센서의 장착 위치는 Unitree의 29축 URDF를 따른다. 실물 센서의 노이즈, 반사 강도, 스캔 패턴, 공장 보정값은 재현하지 않는다. 손은 고정 모형이다. [센서 장착 위치](../../simulation/mujoco/official/prepare_g1_edu.py)

<a id="walk-ids"></a>

### 500·501·502는 어디에서 나온 번호인가

PC2 텔레옵에서 `v → Enter`는 일반 보행 **500**, `8 → Enter`는 허리 3축 보행 **501**을 요청한다. 현재 심은 501에 공개 보행 정책 하나를 연결한다.

| FSM | 번호의 출처 | 현재 MuJoCo에서의 동작 |
| --- | --- | --- |
| 500 | Unitree SDK의 일반 보행 `Start()`가 `SetFsmId(500)`을 호출한다. [Unitree C++ SDK](https://github.com/unitreerobotics/unitree_sdk2/blob/aaf69cb56c9d5ed63d8b284008ec3a8ab999bec1/include/unitree/robot/g1/loco/g1_loco_client.hpp) | 500 제어기는 미구현이다. |
| 501 | Unitree 모드표의 `Walk Motion-3Dof-waist`. 연구실 G1 EDU에서 501로 전환해 정면 출발을 확인했다. [Unitree 모드표](https://support.unitree.com/home/en/G1_developer/sport_services_interface) · [실기체 시험 기록](../teleop-802-501-comparison.md) | 기본 보행 상태. 속도 0으로 시작하며 전진 키를 누르면 29축 공개 정책을 실행한다. |
| 502 | 이 프로젝트의 **과거** 심 코드에 `STANDBY = 502`로 지정한 기립 대기 번호다. [당시 코드](https://github.com/tokengeoji/g1-edu-loco/blob/fe625356a15df37c78bdb6b31c52821f2f4f71c3/simulation/session/fsm.py#L9-L22) | 현재 심은 501에서 기립 대기와 보행을 처리한다. |
| 801·802 | Unitree 모드표의 Run은 801이며 29축 기체는 `ai_sport` 8.6.x.x 이후 802를 사용한다고 기재돼 있다. 연구실 기체에서 읽은 값은 802였다. [Unitree 모드표](https://support.unitree.com/home/en/G1_developer/sport_services_interface) · [연구실 기체 기록](../teleop-802-501-comparison.md) | 이 심에는 달리기 제어기가 없다. |

**이전 텔레옵의 `SetFsmId RPC code=3204`.** 심 서비스는 500처럼 해당 제어기가 없는 경우와 이미 넘어진 자세에서 기립·보행을 요청한 경우에 같은 거절 코드를 돌려준다. `4` 키는 501에서 자동 정지를 설정한다. 잠금 기립은 `1` 키로 선택한다. 로봇이 이미 넘어졌으면 별도 컨테이너 셸에서 `g1-sim reset`으로 장면을 복원하고 텔레옵에서 `f`로 501을 확인한다. [모드 전환 조건](../../simulation/mujoco/official/g1_walk.py) · [SDK 응답 처리](../../simulation/mujoco/official/sdk/loco_service.cpp)

<a id="direction-test"></a>

### FSM 501에서 방향 키를 3초 누르면 얼마나 움직이나

2026년 12월 3일, 평지의 MuJoCo 3.2.3에서 PC2 텔레옵을 가상 터미널로 실행해 실제 SDK2 경로를 시험했다. 키마다 초기 자세로 복원하고 정지한 뒤, 같은 키를 0.15초 간격으로 반복했다. 표는 정지 키를 누르기 직전인 시뮬레이션 3.02초 시점의 **골반 위치와 방향**이다. 전방·좌측은 각 시험의 시작 방위를 기준으로 하며 왼쪽 회전이 양수다. 각 조건당 1회 측정했다.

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

**전후진하며 선회하려면** 텔레옵의 기본 배율에서 소문자 `w`를 8번 따로 눌러 `선속도 2배 · 회전 1배`를 확인한다. 이제 `u/o/m/.`가 요청하는 전후 속도의 크기는 0.15에서 0.30 m/s로 올라간다. 표의 — 항목은 선속도 배율만 바꿔도 요청 벡터가 같아서 재측정하지 않았다. `i/,`는 직진 상한이 ±0.30 m/s이고, `j/l`는 회전만 요청한다. [PC2 키 매핑과 배율](../../src/g1_teleop/control.py)

대각선 키는 기본 배율에서 전후 ±0.15 m/s와 좌우 ±0.10 m/s를 함께 보낸다. 네 방향 모두 요청 회전속도는 0이며, 표의 회전 값은 시험 중 실제로 바뀐 골반 방위다. 소문자 선회 키는 좌우 속도 0과 회전 ±0.30 rad/s를 요청한다. 심은 공개 배포 설정에 따라 정책의 회전 입력을 ±0.20 rad/s로 제한한다. [PC2 키 정의](../../src/g1_teleop/control.py) · [Unitree 정책 입력 범위](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0/params/deploy.yaml#L11-L17)

실기체에서는 운영자가 `g1 teleop --waist-3dof`로 실행한 뒤 `v → Enter`로 일반 보행(500)을 요청하고 전후진·옆걸음·대각선 이동과 빠른 발 디딤을 관찰했다. 이 표의 측정은 모두 심의 501에서 진행했다. 심의 표는 Unitree RL Lab 공개 정책을 MuJoCo에서 실행했을 때의 결과다. `501`이라는 모드 번호만으로 출고 보행기와 같은 보폭이나 디딤 주기를 보장할 수 없다. [실기체 시험 기록](../teleop-802-501-comparison.md)

**심에서 발을 몇 번 다시 디뎠나.** 별도 평지 시험에서는 초기 자세가 안정되도록 0.76초 기다린 뒤, 각 키의 기본 속도 벡터를 MuJoCo 제어기에 직접 입력했다. 그 값을 3.02초간 유지하고 물리 시간 2 ms마다 양발의 바닥 접촉을 확인했다. 한 발의 발바닥 접촉점 네 개가 모두 40 ms 이상 떨어졌다가 다시 닿으면 착지 1회로 셌다. 전진(`i`)은 왼발 5회·오른발 4회, 후진(`,`)은 양발 각 4회였다. 옆걸음(`J/L`)과 대각선 `U/O/M`은 이 기준에서 0회였고, 오른쪽 뒤 대각선(`>`)은 왼발 2회·오른발 3회였다. 발바닥 일부를 지면에 댄 채 체중을 옮기거나 미끄러지는 동작은 이 횟수에 포함되지 않는다. [발 접촉 시험 CSV](../experiments/2026-12-03-mujoco-teleop/foot-contacts.csv)

키 입력 시험 CSV에는 기본 배율에서 한 번 누른 시험(`tap`)과 반복한 시험(`held`), 선속도 2배 시험을 합쳐 34회가 들어 있다. 전방·좌측 변위(m), 방위 변화(°), SDK 요청 속도를 시험별로 확인할 수 있다. 마지막 열의 빈칸은 저장한 터미널 출력에 수락 횟수 요약이 없었던 경우다. [방향 키 시험 CSV](../experiments/2026-12-03-mujoco-teleop/direction-trials.csv)

### 버전과 호환 범위

| 항목 | MuJoCo 개발 이미지에서 확인한 값 | PC2와의 관계 |
| --- | --- | --- |
| 운영체제·런타임 | Ubuntu 20.04.6 x86-64, Python 3.8.10, MuJoCo 3.2.3, ONNX Runtime 1.10.0 | PC2 컨테이너는 Ubuntu 20.04 ARM64다. |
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
print("ONNX Runtime", onnxruntime.__version__)
PYVERS
docker exec jsj-g1-mujoco-official python /opt/g1/verify-foxy.py
docker exec jsj-g1-mujoco-official dpkg-query -W ros-foxy-rmw-cyclonedds-cpp
docker exec jsj-g1-mujoco-official git --git-dir=/opt/unitree_ros2/.git rev-parse HEAD
docker exec jsj-g1-mujoco-official git -C /opt/unitree_rl_gym rev-parse HEAD
docker exec jsj-g1-mujoco-official sha256sum /opt/unitree_g1_velocity/{policy.onnx,deploy.yaml}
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

## 컨테이너에 포함된 예제 확인

`g1-play`는 `/opt/unitree_rl_gym`에 설치한 Unitree 예제 `deploy/deploy_mujoco/deploy_mujoco.py`에 `g1.yaml`을 전달한다. 중복 창을 막고 종료 시 렌더링 스레드를 기다리는 처리는 연구실 컨테이너 실행기에 있다. Python 의존성은 이미지에 직접 설치한다. [Dockerfile](../../simulation/mujoco/official/Dockerfile) · [g1-play](../../simulation/mujoco/official/g1-play) · [뷰어 종료 처리](../../simulation/mujoco/official/run_viewer.py)

[Unitree 공식 G1 모델·보행 정책·학습 구성](../locomotion-training-data.md) · [연구실 실기체와 Isaac Gym 학습 과제 비교](../real-vs-isaacgym.md)
