<!-- Author: Codex (IIC) -->
# Sim · 연구실 MuJoCo 컨테이너 환경 점검

[공식 G1 예제 실행 및 현재 버전](README.md) · [실기체 사용 가이드](../real/README.md)

<a id="communications"></a>

## PC1·PC2·개발 PC와 시뮬레이터의 통신

| 구간 | 명령 또는 데이터가 이동하는 경로 |
| --- | --- |
| MuJoCo 개발 PC | 한 컨테이너 안에서 텔레옵·센서 모듈이 Unix 데이터그램 소켓으로 로봇에 명령을 보내거나 자세를 읽는다. 영상·점군을 읽는 클라이언트는 각 센서 모듈의 Unix 스트림 소켓에 연결한다. Docker 네트워크는 `none`이다. [로봇 프로세스](../../simulation/mujoco/official/g1_walk.py) · [센서 프로세스](../../simulation/mujoco/official/sensor_module.py) |
| 실기체 PC2 → 로봇 내부 제어망 | PC2의 `g1 teleop`이 Unitree SDK2의 `LocoClient`로 내장 `sport` 서비스에 이동·정지를 요청한다. SDK2는 기본 유선 인터페이스 `eth0`, DDS 도메인 0을 사용한다. [실기체 텔레옵](../../src/g1_teleop/README.md) |
| 실기체 PC2 → Windows 개발 PC | D435i를 USB로 연결한 PC2에서 ROS 2 영상·깊이를 발행한다. 중계기가 TCP 8766을 열고 Windows 개발 컨테이너가 SSH로 포워딩해 받는다. 수신기는 로컬 ROS 2 토픽으로 다시 발행하고 RViz2가 구독한다. [SSH 수신기](../../docker/windows/g1) · [영상 중계](../remote-camera.md) |

**버전 확인 범위.** PC2(ARM64)와 Windows 개발 컨테이너(AMD64)의 빌드 설정은 Ubuntu 20.04, Python 3.8, ROS 2 Foxy, Cyclone DDS C 0.10.2, `rmw_cyclonedds_cpp`, 도메인 0, 같은 `unitree_ros2` 커밋 `668d1ec`을 사용한다. Windows 빌드는 RMW 패키지 0.7.11을 검사하고, PC2 빌드는 Foxy 배포 패키지를 설치한다. 두 빌드 모두 로드된 DDS 라이브러리와 메시지 직렬화를 검사한다. [PC2 이미지](../../docker/base/Dockerfile) · [Windows 개발 이미지](../../docker/windows/Dockerfile) · [빌드 검사](../../docker/tools/verify-foxy.py)

현재 MuJoCo 컨테이너에서 확인한 값은 Ubuntu 20.04.6, Python 3.8.10, MuJoCo 3.2.3이다. 시뮬레이터의 `g1` 명령이 사용하는 Unix 소켓에는 DDS 도메인이 없으며 ROS 2 Foxy도 설치돼 있지 않다. PC1의 출고 소프트웨어 버전과 PC2·Windows에서 실행 중인 컨테이너의 실제 패키지 버전은 이 개발 PC에서 확인하지 않았다.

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

기존 `jsj` 체크아웃의 호스트 터미널에서 `git pull --ff-only origin jsj` 후 `./simulation/mujoco/official/setup-container.sh`를 실행한다. 준비 스크립트가 현재 컨테이너에 `g1` 명령을 설치한다. 12축 환경을 갱신할 때는 29축 공개 가중치와 ONNX Runtime도 설치한다. 보행 창이 열려 있었다면 닫고 `g1-sim`을 다시 시작한다.

기존 `g1-sim teleop` 명령은 WASD 키 배치를 사용한다. 실기체와 같은 `i` 전진·`k` 정지 배치를 쓰려면 `g1 teleop`을 실행한다.

옛날 컨테이너와 이름이 충돌하거나 이미지의 설치 패키지를 새 버전으로 바꿀 때는 진행 중인 작업을 먼저 마친다. 호스트에서 `docker inspect --format '{{json .Mounts}}' jsj-g1-mujoco-official`과 `docker diff jsj-g1-mujoco-official`로 마운트와 변경 파일을 확인하고 컨테이너 내부에만 저장한 작업을 백업한다. 기존 컨테이너를 보관할 때는 아래처럼 멈추고 사용하지 않는 이름으로 변경한 뒤, 새 작업 컨테이너를 준비한다.

```bash
docker stop jsj-g1-mujoco-official
docker rename jsj-g1-mujoco-official "jsj-g1-mujoco-backup-$(date +%Y%m%d-%H%M%S)"
cd ~/g1-edu-loco-sim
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
