<!-- Author: Codex (IIC) -->
# 별도 학습 환경 · Isaac Gym에서 G1 학습·재생하기

일상적인 시뮬레이션 실행은 [Sim · 공식 MuJoCo 시작 가이드](../../docs/sim/README.md)를 따른다. 이 문서의 `compose.isaacgym.yaml`은 이전 학습 로그를 열거나 새 정책을 학습할 때 선택한다.

이 컨테이너는 NVIDIA Isaac Gym Preview 4에서 Unitree의 `--task=g1`을 실행한다. 제조사가 등록한 G1 과제는 **평지에서 다리 12개 관절로 속도 명령을 추종**한다. 좌우 다리는 각각 엉덩이 피치·롤·요, 무릎, 발목 피치·롤로 구성된다. 이 과제의 URDF에서는 허리 요가 고정 조인트이며 허리 롤·피치는 독립 자유도로 존재하지 않는다. 같은 저장소에 있는 29자유도 URDF는 이 과제가 선택하는 모델과 별개의 자산이다. [Unitree 소개](https://support.unitree.com/home/en/rl_gym/intro) · [공식 과제 설정](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_config.py) · [12축 모델의 허리](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/g1_description/g1_12dof.urdf#L429-L450)

원본 Gym은 환경마다 목표 전후·좌우 속도와 방향을 뽑고, 현재 방향과의 오차에서 목표 회전속도를 계산한다. 기본 명령 갱신 간격은 10초이고 에피소드를 초기화할 때도 다시 뽑는다. 키를 누르지 않아도 움직일 수 있다. **501·502 FSM, 키보드 보행 텔레옵, DDS 도메인은 실기체 운용에 해당한다.** 실제 G1 EDU에서 내장 보행기를 조종할 때는 PC2 컨테이너의 `g1 teleop`을 사용한다. [목표 명령 생성 코드](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/base/legged_robot.py#L280-L306) · [실기체 사용법](../../src/g1_teleop/README.md)

## 설치와 시작

시뮬레이션 PC는 x86-64 Ubuntu, NVIDIA GPU·드라이버, Docker Engine과 Compose, NVIDIA Container Toolkit의 CDI 장치 `nvidia.com/gpu=0`을 사용한다. GUI 재생에는 사용자가 접근할 수 있는 X11 디스플레이가 필요하다. NVIDIA에서 Preview 4 패키지를 받아 다음 위치에 둔다. Docker가 패키지를 풀고 시스템 Python에 설치하므로 컨테이너 안에서 Conda나 venv를 생성할 단계는 없다. [NVIDIA 다운로드](https://developer.nvidia.com/isaac-gym/download) · [Unitree 설치 안내](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/doc/setup_en.md) · [GPU 장치 설정](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html)

**Ubuntu 시뮬레이션 PC · 처음 설치할 때**

```bash
git clone --branch jsj https://github.com/tokengeoji/g1-edu-loco.git ~/g1-edu-loco-sim
cd ~/g1-edu-loco-sim
mkdir -p simulation/vendor/isaacgym-sdk
cp ~/Downloads/IsaacGym_Preview_4_Package.tar.gz simulation/vendor/isaacgym-sdk/
docker compose -f compose.isaacgym.yaml up -d --build
```

**Ubuntu 시뮬레이션 PC · 이전 버전에서 공식 구성으로 업데이트할 때**

이전 컨테이너에서 진행 중인 실험을 끝낸 뒤 아래 명령을 실행한다. 빌드에는 처음 설치할 때와 같은 NVIDIA 패키지가 필요하다.

```bash
cd ~/g1-edu-loco-sim
git switch jsj
git pull --ff-only origin jsj
docker compose -f compose.isaacgym.yaml up -d --build isaacgym
```

**Ubuntu 시뮬레이션 PC · 공식 구성이 이미 설치되어 있을 때 셸 열기**

```bash
cd ~/g1-edu-loco-sim
docker compose -f compose.isaacgym.yaml up -d
docker compose -f compose.isaacgym.yaml exec isaacgym bash
```

이 셸의 시작 경로는 `/opt/unitree_rl_gym`이다. 컨테이너 시작만으로 GPU 학습이나 뷰어가 자동 실행되지는 않는다. 시뮬레이션 컨테이너는 `network_mode: none`으로 동작한다. 학습 결과는 Docker 볼륨 `jsj-g1-isaacgym_logs`에 저장되어 컨테이너를 다시 만들어도 사용할 수 있다. [Compose 설정](../../compose.isaacgym.yaml) · [이미지 구성](docker/Dockerfile)

## 학습과 재생

**시뮬레이션 컨테이너 내부 · 공식 G1 학습**

```bash
python legged_gym/scripts/train.py --task=g1 --headless
```

공식 기본값은 4,096개 병렬 환경과 10,000회 학습 반복이다. GPU 메모리에 맞춰 규모를 줄일 때는 공식 인자 `--num_envs`를 쓴다. 예를 들어 기본 명령 끝에 `--num_envs=256`을 붙인다. 체크포인트는 `logs/g1/<실행 디렉터리>/model_<반복 번호>.pt`에 저장된다. [환경 기본값](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/base/legged_robot_config.py#L3-L22) · [G1 학습 설정](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_config.py#L91-L110)

**시뮬레이션 컨테이너 내부 · 저장한 체크포인트를 창에서 재생**

```bash
ls -d logs/g1/*/model_*.pt
python legged_gym/scripts/play.py --task=g1
```

재생은 기본적으로 최대 100개 환경을 열어 저장된 정책을 평가한다. 로봇 한 대만 보려면 `--num_envs=1`, 특정 실행을 선택하려면 `--load_run <실행 디렉터리 이름> --checkpoint <반복 번호>`를 붙인다. 재생할 때 G1의 배포용 정책도 `logs/g1/exported/policies/policy_lstm_1.pt`로 내보낸다. [공식 Play 코드](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/scripts/play.py) · [공식 실행 인자](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/utils/helpers.py#L97-L137)

**Ubuntu 시뮬레이션 PC · 체크포인트를 창 없이 백그라운드 재생**

```bash
cd ~/g1-edu-loco-sim
docker compose -f compose.isaacgym.yaml exec -d isaacgym python legged_gym/scripts/play.py --task=g1 --headless
docker compose -f compose.isaacgym.yaml top isaacgym
```

공식 `play.py`는 정해진 스텝 수만 재생하고 종료한다. 셸에서 실행한 학습·재생은 `Ctrl+C`로 끝낸다. 컨테이너와 그 안에서 실행 중인 프로세스를 모두 중지하려면 **시뮬레이션 PC**에서 `docker compose -f compose.isaacgym.yaml stop isaacgym`을 실행한다.

### 설치 직후 빠르게 실행 확인하기

**시뮬레이션 컨테이너 내부**에서 별도 실험 이름으로 아래 두 명령을 실행하면, 학습부터 한 대의 창 없는 재생까지 확인할 수 있다.

```bash
python legged_gym/scripts/train.py --task=g1 --experiment_name=g1_check --num_envs=64 --max_iterations=1 --headless
python legged_gym/scripts/play.py --task=g1 --experiment_name=g1_check --num_envs=1 --headless
```

이 PC에서는 64개 환경에서 1회(1,536개 상태 전이) 학습한 뒤 `logs/g1/Dec03_05-26-16_smoke/model_1.pt`를 공식 Play가 읽고 LSTM 정책을 내보낸 것을 확인했다. **1회 학습 결과는 설치와 파일 호환성 확인용**이다. 보행 성능을 평가할 때는 충분히 학습된 G1 체크포인트를 선택한다.

**이 PC의 시뮬레이션 컨테이너 내부 · 2026년 12월 3일에 검증한 로컬 체크포인트로 한 대 재생**. 창에서 보려면 다음 명령을, 창 없이 재생하려면 같은 명령 끝에 `--headless`를 붙인다. 새 PC의 빈 로그 볼륨에서는 위 학습 단계부터 실행한다.

```bash
python legged_gym/scripts/play.py --task=g1 --num_envs=1 --load_run Dec03_05-26-16_smoke --checkpoint 1
```

### 공개 가중치와 체크포인트

수집 조건·47개 관측·보상은 [Unitree 공식 G1 학습 구성](../../docs/locomotion-training-data.md)에 있다. 이 PC에서 수집한 TensorBoard 원본과 CSV는 [연구실 실험 기록](../../docs/experiments/locomotion-notes.md)에 있다.

고정한 버전은 Unitree RL Gym `276801e46c5d433564f24658bac64f254b7d2d4b`와 rsl_rl `v1.0.2`다. 원본의 `deploy/pre_train/g1/motion.pt`는 제조사가 공개한 G1 다리 12축 **배포용 TorchScript**다. 공식 MuJoCo·실기체 배포 예제가 이 파일을 읽는다. Isaac Gym의 `play.py`는 학습 상태를 담은 **rsl_rl 체크포인트**를 읽는다. 고정한 공식 저장소에는 G1용 `model_*.pt`가 포함되어 있지 않으므로 새 로그 볼륨에서 재생하려면 먼저 학습해서 체크포인트를 만들거나 호환되는 기존 G1 학습 로그를 준비한다. [공개 가중치](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/pre_train/g1/motion.pt) · [제조사 배포 절차](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/README.md#3-sim2sim-mujoco) · [체크포인트 로더](https://github.com/leggedrobotics/rsl_rl/blob/2ad79cf0caa85b91721abfe358105f869a784121/rsl_rl/runners/on_policy_runner.py#L213-L230)

**시뮬레이션 컨테이너 내부 · 소스 버전, 추적 파일 변경 여부, 배포 가중치 확인**

```bash
git rev-parse HEAD
git diff --exit-code HEAD
sha256sum deploy/pre_train/g1/motion.pt
```

공식 `motion.pt`의 SHA-256은 `cf668f75b90d1abf73d2b87612a6e76bccc61ff7e083b63582d3f6aaa3c1759d`다. 직접 학습한 `model_*.pt`에는 해당 실험의 반복 번호와 생성한 가중치가 들어간다.

## 실기체 센서·관절값과 시뮬레이션의 대응

출고 보행기의 모드·API와 공식 Gym의 차이, 카메라 레이캐스팅 및 계단 실측 비교 계획은 [실기체와 공식 Isaac Gym 비교표](../../docs/real-vs-isaacgym.md)에 정리했다.

공식 정책의 입력은 47개, 출력은 다리 목표각을 정하는 동작 12개다. 실기체에서 읽은 관절값이나 카메라 프레임을 Gym에 실시간 전송하는 과정은 없다. Gym은 매 5 ms 물리를 진행하고 매 4스텝(20 ms, 50 Hz)마다 정책을 갱신한다. 아래 실기체 열은 **원본 RL Gym의 저수준 배포 예제**를 기준으로 한다. 프로젝트의 `g1 teleop`은 로봇 내장 보행기에 고수준 명령을 보내는 별도 프로그램이다. [관측과 보상](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_env.py) · [실기체 관측·제어 코드](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/deploy_real/deploy_real.py#L153-L223)

| 항목 | Isaac Gym에서 얻는 값과 쓰임 | 실제 G1 EDU와의 대응 |
| --- | --- | --- |
| IMU에 해당하는 값 6개 | 골반의 몸체 좌표계 각속도 3개와 같은 좌표계에 투영한 중력 방향 3개를 정책에 전달한다. | `rt/lowstate`의 `imu_state.gyroscope`와 자세 쿼터니언으로 대응값을 얻는다. G1 배포 설정의 기준 좌표계는 골반이다. |
| 관절 위치·속도 24개 | 좌·우 다리 12축의 기준 자세 대비 각도(rad)와 관절 속도(rad/s)를 스케일링한다. | 모터 0–11의 `motor_state[i].q`, `.dq`를 사용한다. 각 다리의 순서는 엉덩이 피치·롤·요 → 무릎 → 발목 피치·롤이다. |
| 목표 속도 3개 | 환경이 생성한 전진·측방·회전 목표를 넣는다. | 공식 저수준 예제는 무선 조종기 스틱에서 목표 명령을 얻는다. |
| 직전 동작 12개와 보행 위상 2개 | 직전 정책 출력과 주기 0.8초의 사인·코사인을 넣는다. | 배포 프로그램이 직전 출력을 보관하고 제어 주기 카운터로 위상을 계산한다. |
| 허리·팔 | 허리·팔에는 정책 동작 출력이 없다. | 공식 G1 저수준 배포 설정은 모터 12–28의 허리와 팔에 별도 PD 목표 0 rad를 준다. 실기체 텔레옵에서 501을 선택하는 경로는 출고 보행기의 고수준 API를 쓴다. |
| 골반 선속도·발 접촉·토크 | 몸체 선속도 3개를 추가한 50개 관측은 학습 시 가치함수(critic)에 쓴다. 발의 접촉력은 보상, 골반 접촉은 에피소드 종료에 쓰인다. 토크는 정책 목표각과 관절 상태에서 PD 식으로 계산한다. | 이 세 항목은 47개 보행 입력에서 제외된다. 실기체 저수준 예제는 목표각과 PD 이득을 모터 명령에 쓴다. |
| 카메라·라이다 | URDF의 `d435_link`와 `mid360_link`는 센서의 부착 위치를 나타낸다. 기본 과제가 생성하는 RGB·깊이 영상, 점군 스트림은 없다. 뷰어는 장면을 보는 외부 시점이다. | 실제 센서 데이터는 기체에 연결된 카메라·라이다에서 별도로 수집한다. |
| 모터 온도·배터리 | 원본에는 열 모델, BMS 또는 해당 텔레메트리 출력이 없다. | 온도·배터리 검증에는 PC2 모니터가 수신한 실측값을 쓴다. |

[실기체 모터 인덱스·IMU와 정책 설정](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/deploy_real/configs/g1.yaml) · [원본 URDF의 센서 부착부](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/g1_description/g1_12dof.urdf#L520-L564) · [시뮬레이션 물리 상태와 종료 판정](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/base/legged_robot.py#L84-L125) · [실기체 온도·배터리 모니터](../../src/g1_health_monitor/README.md)
