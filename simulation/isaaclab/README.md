<!-- Author: Codex (IIC) -->
# A6000 1번에서 G1 계단 학습 준비하기

A6000 두 장이 장착된 학습 서버에서 **호스트 GPU 1, PCI `00000000:67:00.0`**을 사용한다. 사용자가 제공한 2026-12-10 16:31:23의 `nvidia-smi` 출력에서 이 카드는 RTX A6000, VRAM 49,140 MiB, 드라이버 580.178.04였다. GPU 0의 PCI 주소는 `00000000:19:00.0`이었다. 화면의 CUDA 13.0은 호스트 드라이버가 지원하는 최대 버전이다. 컨테이너에서는 할당된 카드 한 장이 `cuda:0`으로 보인다. [NVIDIA 드라이버와 CUDA 버전](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html) · [Docker GPU 지정 방식](https://docs.docker.com/engine/containers/gpu/)

서버에는 프로젝트 체크아웃, 사용자 설정 파일, 로그 디렉터리, 마운트, Docker 볼륨을 만들지 않는다. Docker 데몬은 서버의 자체 저장소에 이미지와 컨테이너 쓰기 레이어를 기록한다. 소스·CLI·자산·캐시·결과는 이 레이어에 들어간다. 같은 컨테이너를 중지·재시작하면 보존되며 컨테이너를 삭제하면 그 안의 결과도 사라진다. 서버에 Docker Engine, NVIDIA Container Toolkit, SSH를 통한 Docker 접근 권한이 이미 있는 환경을 사용한다. [Docker over SSH](https://docs.docker.com/engine/security/protect-access/) · [NVIDIA 컨테이너 안내](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_container.html)

## 1. 작업 컨테이너 생성

서버에는 기존 CUDA 12.8.1 base와 PyTorch 2.9.1 CUDA 12.8 runtime 이미지가 있다. CUDA 이미지를 GPU 식별에 재사용한다. 학습 환경은 이 프로젝트가 사용하는 Isaac Sim·Isaac Lab·RSL-RL 조합이 들어 있는 공식 Isaac Lab 이미지를 기반으로 만든다. 기존 두 이미지의 태그와 내용은 보존한다.

| Docker 객체 | 이름 | 용도 |
|---|---|---|
| 기존 이미지 | `nvidia/cuda:12.8.1-base-ubuntu22.04` | `--pull=never`로 로컬 이미지를 열어 GPU 1의 UUID·모델·PCI 주소 확인 |
| 일회용 컨테이너 | `jsj-g1-stair-gpu1-probe` | GPU 식별 후 `--rm`으로 종료 |
| 새 이미지 | `jsj-g1-isaaclab:2.3.0` | 고정 NVIDIA amd64 manifest에서 빌드. Docker 데몬 내장 빌더가 표준입력으로 Dockerfile을 받음 |
| 작업 컨테이너 | `jsj-g1-stair-a6000-1` | 정책·자산·CLI 설치, 향후 학습과 체크포인트 보관 |

**개발 PC**에서 실행한다. 아래 `ssh://user@training-server`를 개발 PC에서 접속 가능한 실제 계정·주소로 바꾼다. 개발 PC에는 Git, Bash, Buildx를 포함한 Docker CLI가 필요하다. 프로젝트가 이미 있다면 이 생성 스크립트가 반영된 `jsj` 체크아웃을 사용한다.

```bash
git clone --branch jsj --single-branch https://github.com/tokengeoji/g1-edu-loco.git
cd g1-edu-loco
```

**개발 PC의 저장소 루트**에서 NVIDIA 이미지 사용 조건을 확인하고 동의한 경우 실행한다. 서버 쪽에서 필요한 동작은 SSH를 통해 전달되는 Docker 명령이다. 소스는 컨테이너 안에서 개발 PC의 커밋 SHA로 받는다. 컨테이너 이름은 `jsj-g1-stair-a6000-1`이다. 준비 중 다운로드가 중단된 경우 아래의 컨테이너 내부 설치 명령에서 이어간다. [시작 스크립트](start_container.sh) · [NVIDIA 이미지 및 EULA 안내](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_container.html)

```bash
export DOCKER_HOST=ssh://user@training-server
ACCEPT_EULA=Y bash simulation/isaaclab/start_container.sh "$DOCKER_HOST"
docker inspect --format 'image={{.Config.Image}} gpu={{json .HostConfig.DeviceRequests}} mounts={{json .Mounts}} ipc={{.HostConfig.IpcMode}} network={{.HostConfig.NetworkMode}} privileged={{.HostConfig.Privileged}}' jsj-g1-stair-a6000-1
docker exec -it jsj-g1-stair-a6000-1 bash
```

inspect 결과는 `image=jsj-g1-isaaclab:2.3.0`, `DeviceIDs`에 확인된 UUID 한 개, `mounts=[]`, `ipc=private`, `network=bridge`, `privileged=false`다. 생성 옵션은 `--gpus device=<UUID>`, `NVIDIA_VISIBLE_DEVICES=<UUID>`, `NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility`, `--shm-size=2g`, `--security-opt=no-new-privileges:true`다. 학습 프로세스는 전용 IPC 네임스페이스를 사용하며 네트워크는 Docker 기본 브리지에 연결한다. 프로젝트 파일·GPU 점검·Python·학습 로그 작업은 컨테이너 안에서 실행한다. [전체 Docker 옵션](start_container.sh)

**이미 SSH 접속한 학습 서버 터미널**에서 컨테이너 생성 전에 GPU 전달만 직접 확인하려면 아래 명령을 실행한다. 별도 파일을 준비할 필요가 없다. 한 줄에 `GPU-…`, `NVIDIA RTX A6000`, `00000000:67:00.0`이 나오면 된다. 생성 스크립트도 동일한 검사를 자동 수행한다.

```bash
docker run --rm --name jsj-g1-stair-gpu1-probe --pull=never --gpus device=1 \
  -e NVIDIA_VISIBLE_DEVICES=1 -e NVIDIA_DRIVER_CAPABILITIES=utility \
  --network none --security-opt=no-new-privileges:true --entrypoint nvidia-smi \
  nvidia/cuda:12.8.1-base-ubuntu22.04 --query-gpu=uuid,name,pci.bus_id --format=csv,noheader
```

GPU 전달, 주소 대조 또는 내장 빌더 확인에 실패하면 스크립트가 중단된다. 동명 작업 컨테이너가 있으면 현재 상태를 점검한 뒤 `docker start jsj-g1-stair-a6000-1`, `docker exec -it jsj-g1-stair-a6000-1 bash`로 재접속한다. `jsj-g1-isaaclab:2.3.0` 태그가 이미 있으면 스크립트는 기록된 기반 이미지 참조와 자동 볼륨 수를 검사한 뒤 재사용한다. [Docker 내장 빌더](https://docs.docker.com/build/builders/drivers/docker/) · [표준입력 빌드](https://docs.docker.com/build/building/context/#empty-context)

## 2. GPU·정책·Unitree 자산 확인

**작업 컨테이너 내부**에서 실행한다. 시작 스크립트는 이미 `prepare.sh`를 실행한다. 의존성이나 자산 다운로드를 재시도할 때는 체크아웃에서 `bash simulation/isaaclab/prepare.sh`를 실행한다. 체크아웃 전 네트워크 오류로 중단된 경우 컨테이너 내부에서 `git -C /workspace/g1-edu-loco fetch --depth=1 https://github.com/tokengeoji/g1-edu-loco.git "$G1_SOURCE_COMMIT"`과 `git -C /workspace/g1-edu-loco checkout --detach "$G1_SOURCE_COMMIT"` 순으로 복구한다.

```bash
set -e
cd /workspace/g1-edu-loco
nvidia-smi --query-gpu=uuid,name,pci.bus_id,driver_version,memory.total --format=csv
session_dir=$(mktemp -d /workspace/stair-check.XXXXXXXX)
echo "$session_dir"
/isaac-sim/python.sh simulation/isaaclab/preflight.py \
  --gpu-uuid "$G1_EXPECTED_GPU_UUID" --output "$session_dir/runtime.json"
/isaac-sim/python.sh docs/experiments/2026-12-10-stair-rl-prep/preflight/isaac_asset_probe.py \
  --headless --device cuda:0 \
  --usd /workspace/unitree_model/G1/29dof/usd/g1_29dof_rev_1_0/g1_29dof_rev_1_0.usd \
  --output "$session_dir/asset.json"
cat "$session_dir/runtime.json" "$session_dir/asset.json"
```

첫 JSON의 기대 상태는 `RUNTIME_AND_REFERENCE_VERIFIED`다. UUID와 단일 GPU, 실제 라이브러리 버전, 소스 리비전, USD·ONNX 해시, 개발 PC에서 보존한 실제 실패 직전 입력의 GPU 재생 오차를 기록한다. 두 번째 JSON의 `ASSET_INVENTORIED`는 PhysX에서 G1의 실제 29개 축·링크·게인·한계를 읽었다는 뜻이다. 이 명령들의 옵티마이저 갱신 횟수는 0이다. 서버 결과는 사용자가 실행한 JSON에서 확인한다. [GPU·정책 검사](preflight.py) · [자산 검사](../../docs/experiments/2026-12-10-stair-rl-prep/preflight/isaac_asset_probe.py)

**개발 PC**에서 서버의 Docker 관리·결과 회수가 필요할 때 쓴다. 새 터미널이면 같은 `DOCKER_HOST`를 설정한다. 보관할 디렉터리의 실제 경로는 위 `session_dir` 값으로 대체한다. 아래의 `./g1-stair-evidence`는 개발 PC 경로다.

```bash
docker cp jsj-g1-stair-a6000-1:/workspace/stair-check.XXXXXXXX ./g1-stair-evidence
docker stop jsj-g1-stair-a6000-1
docker start jsj-g1-stair-a6000-1
docker exec -it jsj-g1-stair-a6000-1 bash
```

## 재현에 사용한 버전과 입력

| 항목 | 고정값과 확인 범위 |
|---|---|
| 학습용 이미지 | `jsj-g1-isaaclab:2.3.0`의 기반은 NVIDIA `nvcr.io/nvidia/isaac-lab:2.3.0`, linux/amd64 manifest `sha256:f1eae1f847cc77e00738d919138d78dde9a12589da9a83b4909555a4abeddb20`. 레지스트리 config의 자동 볼륨 0개, 최소 드라이버 환경값 570.169. 사용자가 보고한 580.178.04가 이 값보다 높다. 실제 컨테이너 호환성과 가용 VRAM은 서버 실행 시 확인한다. [NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-lab) |
| 엔진·학습 라이브러리 | Isaac Sim 5.1.0, Isaac Lab 릴리스 2.3.0, RSL-RL 3.0.1. Isaac Lab 소스의 릴리스 VERSION과 Python 확장의 패키지 버전은 서로 다른 값이다. [Isaac Lab 릴리스](https://github.com/isaac-sim/IsaacLab/releases/tag/v2.3.0) |
| Unitree RL Lab | `4960b84732b0c2ec593dccbfe963fda1bcd7b1e3`. 컨테이너에 설치하고 계단 실험에서 29축 자산 경로를 명시적으로 지정한다. [공식 코드](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3) |
| G1 USD | Unitree 모델 저장소 `323e350252b9c3aee9c40acbfdad84f6ce46a5ac`의 G1 29축 rev 1.0. 개발 PC에서 본체·기본·물리·센서 레이어 4개를 받아 SHA-256을 확인했다. [모델](https://huggingface.co/datasets/unitreerobotics/unitree_model/tree/323e350252b9c3aee9c40acbfdad84f6ce46a5ac/G1/29dof/usd/g1_29dof_rev_1_0) · [파일별 해시](prepare_usd.py) |
| 기준 정책 | 저자 Stair ONNX 두 개와 환경 YAML을 원본 ZIP과 개별 파일 SHA로 검증한다. 본체·깊이 입력과 29축 행동을 보존한다. [다운로더](../policy/prepare.py) · [공개 모델 분석](../../docs/experiments/2026-12-09-hiking-reproduction/model-audit.md) |
| 실측 재생 입력 | 교정된 MuJoCo `down-h150-s1000`, 153번 추론, 3.060 s, 깊이 프레임 70·73·76·79·82·85·88·91. 원본 `runs/stair-optics-scalar-1210/down/down-h150-s1000/policy_steps.npz` SHA-256 `40896518d7322051350b7f9ad2e9f8de3a480c1a91d4599937b3c89076ff9ca3`. 마지막 행의 신체·깊이 이력, 특징, 행동, 프레임 ID·시각을 추출했다. 개발 PC의 PyTorch 2.5.1+cu121에서 CPU 및 RTX 3080으로 재생한 최대 행동 오차는 각각 1.1921×10⁻⁶, 7.1526×10⁻⁷. 고정 기준은 절대오차 10⁻⁵. [입력 NPZ](mujoco-reference.npz) |

개발 PC에서 `python3 -m unittest simulation.isaaclab.test_start_container -v`를 실행했다. Docker 응답을 대체한 13개 시나리오에서 새 이미지 생성·기존 이미지 재사용, GPU·PCI 불일치, 이름 충돌, 외부 빌더와 마운트 등에서의 중단을 확인했다. 실제 A6000 장치 할당은 서버의 `docker inspect`와 `runtime.json`으로 확인한다. 새 Gaussian 로그확률 함수는 기존 탐색 MuJoCo 20회에서 수집한 원시 샘플 4,801개 모두에서 재계산한 확률비의 최대 `|ρ−1|`이 2.85×10⁻¹⁴ 미만이었다. [생성 명령 시험](test_start_container.py) · [탐색 기록](../../docs/experiments/2026-12-10-stair-rl-prep/exploration/README.md)

## 학습 구현과 승인 상태

MuJoCo에서 별도 상승·하강 및 중간 초기화 없는 연속 코스의 기준선이 있다. Isaac 쪽의 다음 개발 단위는 실제 깊이 30 Hz와 관측 이력, 50 Hz Actor, 500 Hz PD와 후보 상태 거부, 구간별 지지·정지 보상을 연결한 **계단 전용 환경**이다. Unitree 공개 velocity 예제는 관측, 액션 배율과 과제가 다르다. 현재 GitHub에 제공한 실행 명령의 끝은 준비 점검이다. 계단 전용 환경의 PhysX 관절 축·센서 시각·terminal 배선 검증과 사용자 승인 뒤에 해당 환경의 학습 CLI를 연결한다. 이 서버에서 MuJoCo 행렬을 반복할 필요는 없다. [계단별 결과](../../docs/experiments/2026-12-10-continuous-stairs/README.md) · [Actor·보상·PPO·선발 설계](../../docs/experiments/2026-12-10-stair-rl-prep/policy-comparison/README.md)

계획은 같은 단일 A6000에서 공동 정책과 상승·하강 전문가+전환기를 순차 실행하는 방식이다. 각 후보에 동일한 환경 전이 예산과 시드를 쓴다. 초기 배치는 상승 40%, 하강 40%, 연속 20%의 슬롯으로 5·6.5·10·15 cm를 포함한다. GPU 메모리에 맞춰 동시 환경 수를 정하고 총 전이 수를 맞춘다. 수집 시 각 Actor의 원시 29축 Gaussian 샘플과 로그확률을 저장한다. 성공·하드 한계·코스 이탈·유한 기한은 terminal, 수집 배치 경계는 실제 다음 상태에서 bootstrap, 행동 없는 초기화 실패는 손실과 정규화에서 제외한다. GAE와 로그확률 모듈은 분석용 단위시험을 통과했다. 가중치 업데이트에는 이후 Isaac에서 수집할 새 rollout을 사용한다. [PPO 수집 수식](../policy/training_prep/ppo_rollout.py) · [단위시험](../policy/training_prep/test_ppo_rollout.py) · [코스 배분](../../docs/experiments/2026-12-10-stair-rl-prep/bidirectional-pilot.md)
