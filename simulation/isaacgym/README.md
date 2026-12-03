<!-- Author: Codex (IIC) -->
# Isaac Gym에서 G1 실행하기

기본 Docker Compose는 NVIDIA Isaac Gym Preview 4에서 G1 EDU 29관절 로봇 한 대를 502 기립 상태로 시작한다. 텔레옵은 실기체 PC2와 같은 Unitree SDK2 `LocoClient`로 모드와 속도를 요청한다. 시뮬레이터가 그 요청을 받아 보행 시 공개 ONNX로 목표 관절각을 계산하고, RTX 3080의 PhysX가 관절 운동과 지면 접촉을 계산한다. 다른 터미널에서 같은 로봇의 허리 각도와 머리 카메라 영상을 읽을 수 있다.

## 시뮬레이터 선택

한 대를 키보드로 조종하고 센서를 기록하는 환경을 새로 만든다면 **MuJoCo**를 권한다. Unitree는 G1 29축의 실기체용 C++ 제어기 `g1_ctrl`를 MuJoCo에서 먼저 시험하는 절차를 제공한다. NVIDIA는 병렬 강화학습용 Isaac Gym Preview 4를 지원이 종료된 이전 버전으로 안내한다. [Unitree의 G1 29축 Sim2Sim 절차](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/README.md#L110-L141) · [NVIDIA Isaac Gym 지원 상태](https://developer.nvidia.com/isaac-gym)

**이 PC에서 바로 실험할 때는 Isaac Gym**을 사용한다. 이 환경에서 29축 평지 보행, 허리 세 관절의 움직임, 머리 RGB·깊이 캡처를 확인했다. 이 저장소의 기존 MuJoCo 평지 텔레옵은 다리 12축 정책을 사용하므로 같은 29축 허리 실험을 하려면 정책과 모델을 이식해야 한다. [기존 MuJoCo 실험 구성](../README.md#docker-sim)

## 공개 가중치의 출처와 검증

Unitree Robotics의 공식 GitHub 계정에서 아래 버전을 고정했다. G1 29관절 물리 모델은 `unitree_rl_gym`에서, 현재 보행 가중치와 그 관절 순서·제어 이득은 `unitree_rl_lab`에서 가져온다. [29관절 URDF 원본](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/g1_description/g1_29dof.urdf) · [이 프로젝트의 Docker 빌드 코드](docker/Dockerfile) · [실행 시 해시 확인 및 추론 코드](velocity_policy.py)

| 용도 | Unitree 원본과 고정 커밋 | 컨테이너 파일 · SHA-256 |
| --- | --- | --- |
| 현재 29축 보행 | `unitree_rl_lab@4960b84732b0c2ec593dccbfe963fda1bcd7b1e3` · [속도 추종용 policy.onnx](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0/exported/policy.onnx) | `/opt/unitree_g1_velocity/policy.onnx` · `610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f` |
| 29축 보행과 짝을 이루는 설정 | 같은 커밋 · [deploy.yaml](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0/params/deploy.yaml) | `/opt/unitree_g1_velocity/deploy.yaml` · `64b04c0596a7010f39f8ac6e9ec46dc750141063cdcf2d42c83ecc444e57bc63` |
| 기존 12축 보행 | `unitree_rl_gym@276801e46c5d433564f24658bac64f254b7d2d4b` · [배포용 motion.pt](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/pre_train/g1/motion.pt) · [12출력·47입력 설정](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/deploy_mujoco/configs/g1.yaml) | `/opt/unitree_rl_gym/deploy/pre_train/g1/motion.pt` · `cf668f75b90d1abf73d2b87612a6e76bccc61ff7e083b63582d3f6aaa3c1759d` |

**Ubuntu 시뮬레이션 PC**에서 다음 명령으로 설치본을 읽어 표의 SHA-256과 대조한다. 실험 중 어떤 파일을 사용했는지는 해당 기록의 `runs/<이름>/metadata.json`에 남는다.

```bash
docker exec jsj-g1-isaacgym sha256sum \
  /opt/unitree_g1_velocity/policy.onnx \
  /opt/unitree_g1_velocity/deploy.yaml \
  /opt/unitree_rl_gym/deploy/pre_train/g1/motion.pt
```

**Ubuntu 시뮬레이션 PC**에서 Unitree 원본을 다시 받아 현재 ONNX의 해시를 독립적으로 계산하려면 다음을 실행한다. 위 명령의 첫 번째 출력과 비교한다.

```bash
set -o pipefail
curl -fsSL 'https://raw.githubusercontent.com/unitreerobotics/unitree_rl_lab/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0/exported/policy.onnx' | sha256sum
```

## 시뮬레이션과 실기체에서의 실행

| 목적 | 입력이 지나가는 경로 | 확인한 범위 |
| --- | --- | --- |
| 이 PC에서 공개 정책 실험 | `g1 teleop --live` → SDK2 `LocoClient` → 전용 DDS 망의 시뮬레이터 `sport` 서비스 → 모의 501 → 공개 ONNX → 29개 목표각 → PhysX | 12월 3일 키보드 단말 시험에서 502의 전진 입력은 차단됐고, 501에서 전진한 2.70초(모의 시간) 동안 골반이 전방 0.671 m 이동했다. `k`로 속도 명령이 0이 됐고 `b` → `Enter`로 502에 복귀했다. |
| 연구실 G1의 출고 보행기 조작 | PC2의 `g1 teleop --live` → SDK `LocoClient`의 모드·속도 요청 → 기체 내장 보행기 → 실제 모터. 이 경로는 로컬 ONNX 파일을 읽지 않는다. | 11월 26일 실제 501에서 운영자가 정면 첫발을 확인했다. 같은 조건의 이동 거리는 미측정이며, 출고 501이 이 ONNX를 사용하는지는 공개 자료로 확인되지 않았다. [현장 기록](../../docs/teleop-802-501-comparison.md) |
| 같은 공개 ONNX로 실기체 연구 | 별도 `g1_ctrl` → SDK2 저수준 상태(관절·IMU) → ONNX → `LowCmd`의 29개 모터 목표각. 공식 프로그램은 `Passive(1) → FixStand(2) → Velocity(3)`라는 자체 제어 상태를 쓴다. | Unitree가 배포 코드와 절차를 제공한다. 이 연구실 G1에서 해당 ONNX의 실물 보행은 미검증이다. [정책 로딩과 모터 출력](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/src/State_RLBase.cpp#L35-L60) · [제어 상태와 전환](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/config.yaml#L1-L69) |

**시뮬레이션**에서 말하는 `--live`는 실행 중인 물리 장면을 실시간 조종한다는 뜻이다. 시뮬레이터 컨테이너의 `eth0`는 전용 내부 Docker 브리지에만 연결된다. 텔레옵과 시뮬레이터의 `sport` 서비스는 이 망의 DDS 도메인 0에서 통신한다. 뷰어는 호스트의 X11 유닉스 소켓을 사용한다. 이 PC에서는 Docker Engine 29.1.3으로 실행했다. [Compose 구성](../../compose.yaml)

이전 평지 시험에서는 같은 정책에 직접 전진 명령을 적용한 4.68초 동안 모의 골반이 전방 1.208 m 이동했다. 실기체와 변위를 비교할 때는 초기 자세·명령 속도·지속 시간을 맞추고 모의 골반 변위와 실기체의 오도메트리·관절 기록을 대조한다. [실기체 변위와 관절 기록](../../docs/teleop-802-evidence.md)

**실기체 출고 501**은 G1 호스트에서 `docker exec -it jsj-g1-tools bash`로 들어간다. 컨테이너 내부에서 `g1 teleop --status --interface eth0 --domain 0`로 실제 FSM을 조회한다. `eth0`는 현장 유선 NIC 이름으로 바꾼다. 현장 점검 후 같은 셸에서 `g1 teleop --live --interface eth0 --domain 0`을 실행한다. 허리 고정구 제거와 Explore 앱 잠금 해제를 확인한 뒤 `8` → 4초 안에 `Enter` → `f`로 실제 501을 확인하고 `i`로 전진, `k`로 정지한다. [현장 점검 절차](../../docs/teleop-preflight.md) · [고수준 텔레옵 명령](../../src/g1_teleop/README.md) · [Unitree SDK2 고수준 API](https://github.com/unitreerobotics/unitree_sdk2/blob/aaf69cb56c9d5ed63d8b284008ec3a8ab999bec1/include/unitree/robot/g1/loco/g1_loco_client.hpp)

**실기체 공개 ONNX**는 Unitree가 제시한 별도 배포 실험이다. 고정한 소스의 `deploy/robots/g1_29dof`에서 제공하는 CMake 빌드는 Linux x86-64용 ONNX Runtime 1.22.0을 링크한다. 로봇 유선망에 연결한 호환 x86-64 개발 컨테이너에 SDK2와 해당 제어기를 빌드하고 원본 `v0`의 ONNX와 YAML을 유지한다. ARM64 PC2에 포팅하려면 그 아키텍처에 맞는 런타임과 빌드 검증이 별도로 필요하다. [Unitree 빌드 안내](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/README.md#L88-L108) · [아키텍처와 종속성](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/CMakeLists.txt#L9-L22)

Unitree 절차는 먼저 같은 C++ 제어기를 MuJoCo의 SDK 통신 경로로 검증한 뒤 실기체 시험으로 넘어간다. 실기체에서는 숙련자가 기체를 지지하고 정지 수단을 확보한 상태에서 출고 제어기를 공식 절차로 종료하고 저수준 제어권을 단독으로 확보한다. 준비된 **개발 컨테이너 내부의 `deploy/robots/g1_29dof/build`**에서 쓰는 제조사 진입점은 `./g1_ctrl --network eth0`이다. `eth0`에는 그 컨테이너에서 로봇과 통신하는 NIC를 지정한다. 이 프로그램은 기체 형식 `mode_machine=5`를 검사한다. [공식 Sim2Sim·Sim2Real 순서](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/README.md#L110-L141) · [기체 형식과 조종기 확인](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/main.cpp#L35-L52)

## 설치 및 시작

**Ubuntu 시뮬레이션 PC의 데스크톱 터미널**에서 실행한다. 이 구성은 x86_64, Docker Engine과 Compose, NVIDIA 드라이버, NVIDIA Container Toolkit의 CDI 장치 `nvidia.com/gpu=0`, 현재 사용자가 접근 가능한 X11 디스플레이를 사용한다. 컨테이너 사용자의 UID는 1000이다. 새 PC에서는 `nvidia-ctk cdi list`, `docker compose version`, `echo "$DISPLAY"`로 이 세 가지를 확인한다. 이미지에는 Ubuntu 20.04, 시스템 Python 3.8, PyTorch 2.3.1/CUDA 12.1, Isaac Gym Preview 4, Unitree RL Gym, rsl_rl v1.0.2가 들어간다. [Unitree 설치 가이드](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/doc/setup_en.md) · [Docker 설치](https://docs.docker.com/engine/install/ubuntu/) · [NVIDIA CDI 설정](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html)

**처음 설치하는 PC**에서는 NVIDIA 아카이브에서 이용 조건을 확인하고 `IsaacGym_Preview_4_Package.tar.gz`를 다운로드한다. 아래 명령은 파일이 `~/Downloads`에 있는 경우다. 기존 체크아웃에서는 복제 명령을 건너뛰고 해당 폴더에서 `git pull --ff-only origin jsj`로 업데이트한다. Docker 빌드가 로컬에서만 SDK 파일을 읽는다. [NVIDIA 공식 다운로드](https://developer.nvidia.com/isaac-gym/download)

```bash
git clone --branch jsj --single-branch https://github.com/tokengeoji/g1-edu-loco.git ~/g1-edu-loco-sim
cd ~/g1-edu-loco-sim
mkdir -p simulation/vendor/isaacgym-sdk
cp ~/Downloads/IsaacGym_Preview_4_Package.tar.gz simulation/vendor/isaacgym-sdk/
G1_HEADLESS=1 docker compose up -d --build
```

**이미 설치한 이 PC**에서는 아래 명령으로 창 없이 시작한다. 텔레옵은 로그에 `Isaac Gym ready`와 `SDK2 sport service ready`가 표시되면 연결할 수 있다. 코드를 업데이트했을 때는 `G1_HEADLESS=1 docker compose up -d --build`로 이미지를 다시 빌드한다.

```bash
cd ~/g1-edu-loco-sim
G1_HEADLESS=1 docker compose up -d
docker compose logs --tail 15 isaacgym
```

백그라운드에서도 같은 GPU에서 물리와 카메라가 동작한다. Ubuntu에서 `docker exec jsj-g1-isaacgym g1 viewer`로 현재 자세를 표시한다. `docker exec jsj-g1-isaacgym g1 viewer hide`로 창을 숨기면 같은 실험을 이어간다. 창의 × 버튼으로 완전히 닫은 뒤 다시 열 때는 해당 지형의 502 시작 자세로 돌아간다.

## 실험 셸과 키보드 조종

**Ubuntu 터미널 두 개**를 열고 각각 아래 명령으로 같은 컨테이너에 들어간다. 첫 번째 셸에서 `g1 status`로 엔진, 모드, 골반 위치와 목표 속도를 확인한다. 두 셸의 `/workspace`는 이 PC의 `~/g1-edu-loco-sim/workspace`와 연결되어 있다.

```bash
docker exec -it jsj-g1-isaacgym g1 terminal
```

**두 번째 터미널의 컨테이너 셸**에서 실기체 PC2와 같은 명령을 입력한다. 첫 명령은 SDK에서 현재 FSM을 읽고 종료한다. 두 번째 명령이 키보드를 연결한다.

```bash
g1 teleop --status --interface eth0 --domain 0
g1 teleop --live --interface eth0 --domain 0
```

**첫 전진은 `8` → `Enter` → `i`로 한다.** 시작 시 표시되는 502는 이 시뮬레이터에서 정한 기립 대기 번호다. `8`을 한 번 누르고 4초 안에 `Enter`를 눌러 모의 FSM 501을 선택한다. `f`로 501을 확인한 뒤 `i`를 길게 누른다. 연구실 G1에서는 11월 26일 운영자가 501에서 양발을 나란히 둔 상태로 키보드 정면 출발을 확인했다. `v`는 공식 SDK의 일반 보행(500)을 선택하는 키다. [실기체 전진 실험 기록](../../docs/teleop-802-501-comparison.md) · [실기체 텔레옵 키 설정](../../src/g1_teleop/control.py)

| 텔레옵 터미널에 입력 | 동작 |
| --- | --- |
| `8`, 4초 안에 `Enter` | 502 기립 대기에서 모의 501 보행으로 전환 |
| `i` 길게 누르기 / `,` | 전진 / 후진 |
| `j` / `l` | 좌회전 / 우회전 |
| `k` 또는 스페이스 | 정지. 마지막 이동 입력이 끊겨도 1초 후 속도 명령 만료 |
| `b`, `Enter` | 시뮬레이터의 502 기립 대기로 복귀 |
| `v`, `Enter` / `2`, `Enter` | 모의 500 일반 보행 / 802 Run 선택 |
| `Ctrl+C` | 정지를 요청하고 텔레옵 셸로 복귀. 시뮬레이터는 계속 실행 |

**허리 요·롤·피치 세 회전 관절은 기본으로 가동된다.** 502 기립에서는 자세 제어기가 모터 토크로 허리를 지지한다. 보행 입력을 주면 공개 전신 정책이 다리 12축, 허리 3축, 팔 14축의 목표각을 출력한다. 위 SDK 텔레옵 시험의 표본 15개에서 허리 측정각의 최댓값과 최솟값 차이는 요 0.0131 rad, 롤 0.0380 rad, 피치 0.0159 rad였다. 시뮬레이터의 500·501·802는 같은 체크포인트를 사용한다. 물리 주기는 5 ms, 정책 주기는 20 ms다.

실기체 텔레옵의 예전 `--waist-3dof` 옵션은 501 이동 명령을 허용하는 운영자 확인용이었고 현재는 명령줄 호환용이다. [옵션 변경과 실기체 운용 조건](../../docs/teleop-802-501-comparison.md#허리-잠금과-3자유도-옵션)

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
