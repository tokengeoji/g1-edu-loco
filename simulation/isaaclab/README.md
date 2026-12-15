<!-- Author: Codex (IIC) -->
# A6000 1번에서 G1 계단 학습 준비하기

A6000 두 장이 장착된 학습 서버에서 **호스트 GPU 1, PCI `00000000:67:00.0`**을 사용한다. 사용자가 제공한 2026-12-10 16:31:23의 `nvidia-smi` 출력에서 이 카드는 RTX A6000, VRAM 49,140 MiB, 드라이버 580.178.04였다. GPU 0의 PCI 주소는 `00000000:19:00.0`이었다. 화면의 CUDA 13.0은 호스트 드라이버가 지원하는 최대 버전이다. 컨테이너에서는 할당된 카드 한 장이 `cuda:0`으로 보인다. [NVIDIA 드라이버와 CUDA 버전](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html) · [Docker GPU 지정 방식](https://docs.docker.com/engine/containers/gpu/)

호스트의 작업 디렉터리와 홈에 소스·설정·로그를 만들지 않는 구성이다. Docker 데몬은 자체 저장소에 이미지와 컨테이너 쓰기 레이어를 기록한다. 프로젝트와 CLI, 자산과 체크포인트는 컨테이너 내부에 둔다.

## 1. 현재 SSH 터미널에서 생성

**서버에 SSH 접속한 현재 터미널**에서 실행한다. `docker images`에 `jsj-g1-isaaclab:2.3.0`이 있고 `docker ps -a`가 비어 있으면 아래 한 명령으로 `jsj-g1-stair-a6000-1` 하나를 생성한다. NVIDIA 이미지 이용 조건에 동의한 경우 실행한다. [NVIDIA 컨테이너 사용 조건](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_container.html)

```bash
docker run -it --name jsj-g1-stair-a6000-1 --pull=never --platform linux/amd64 \
  --gpus device=1 -e NVIDIA_VISIBLE_DEVICES=1 \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility -e ACCEPT_EULA=Y \
  --ipc=private --shm-size=2g --network bridge --security-opt=no-new-privileges:true \
  --label org.iic.purpose=g1-stair-sim --workdir /workspace --entrypoint /bin/bash \
  jsj-g1-isaaclab:2.3.0 -ec '
    if [[ ! -d g1-edu-loco/.git ]]; then
      git clone --depth=1 --single-branch --branch dev https://github.com/tokengeoji/g1-edu-loco.git g1-edu-loco
    fi
    exec bash g1-edu-loco/simulation/isaaclab/open_workspace.sh'
```

같은 컨테이너에서 Git 복제, GPU 확인, Unitree CLI·자산·정책·Codex 설치를 수행한다. GPU 1번만 할당하고 시작할 때 모델명·PCI 주소·단일 장치 여부를 검사한다. 최초 UUID를 컨테이너 안에 기록해 재시작 시 대조한다. 터미널에 `G1 workspace ready at …`가 뜨면 `/workspace/g1-edu-loco`의 작업 셸에 들어온 상태다. 여기에서 도구와 향후 학습을 실행한다. 이 명령의 옵티마이저 갱신은 0회다. [시작 코드](open_workspace.sh) · [GPU 확인](workspace_gpu.sh) · [설치 코드](prepare.sh)

**2026-12-10 연구실 서버 실행 기록.** 사용자가 제공한 `docker start -ai jsj-g1-stair-a6000-1` 출력에서 Unitree RL Lab 0.2.1 설치, G1 USD 레이어 4개와 계단 체크포인트 검증, Codex CLI 0.175.0 실행을 확인했다. Codex의 첫 다운로드는 DNS 시간 초과였고 GitHub Releases 재시도 후 버전이 출력됐다. `G1 workspace ready`에는 프로젝트 커밋 `3f1cb5136a7f8998f3efef844d6513def68ce425`와 RTX A6000의 PCI 주소 `00000000:67:00.0`이 표시됐고 컨테이너 셸이 열렸다. GPU 정책 재생과 PhysX 29축 점검 결과는 다음 절의 `runtime.json`, `asset.json`에서 별도로 확인한다.

이미 생성한 컨테이너에 다시 들어가는 명령은 3절에 있다. **다른 서버에 이미지를 처음 준비할 때만**, 아래 명령으로 고정 이미지를 받고 프로젝트 태그를 붙인다. 확인된 동일 이름의 태그가 있는 현재 서버에서는 1절의 `docker run`부터 시작한다.

```bash
base='nvcr.io/nvidia/isaac-lab@sha256:f1eae1f847cc77e00738d919138d78dde9a12589da9a83b4909555a4abeddb20'
docker pull --platform linux/amd64 "$base" &&
  { docker image inspect jsj-g1-isaaclab:2.3.0 >/dev/null 2>&1 || docker image tag "$base" jsj-g1-isaaclab:2.3.0; } &&
  test "$(docker image inspect --format '{{.Id}}' jsj-g1-isaaclab:2.3.0)" = "$(docker image inspect --format '{{.Id}}' "$base")"
```

### G1 모델을 받다가 SSH 프롬프트로 돌아온 경우

`Successfully installed … unitree_rl_lab` 다음에 `prepare_usd.py`에서 `[Errno -3] Temporary failure in name resolution`가 나오면 이름 조회 단계에서 USD 다운로드가 중단된 것이다. 현재 SSH 호스트에서 `docker start -ai jsj-g1-stair-a6000-1`로 같은 컨테이너를 재시작한다. 초기 버전이 같은 오류로 다시 종료되면 처음 고정한 커밋에 대체 다운로드 경로가 없으므로 아래 복구 절차를 사용한다. [종료된 기존 컨테이너의 모델 캐시 복구 명령](recover_usd.md)

현재 준비기는 Unitree의 Hugging Face 배포처에서 네트워크 오류가 발생하면 Unitree 공식 GitHub LFS 배포처를 시도한다. 두 출처에서 받은 USD 4개 파일을 각각 기존 SHA-256과 대조했다. 유효한 캐시는 재사용하고 해시 불일치에서는 중단한다. 이 버전을 사용하는 대화형 컨테이너에서는 다른 설치 실패 시에도 `G1 workspace setup incomplete` 문구와 함께 복구 셸이 열린다. 원인을 해결한 후 **그 셸 안에서** `exec bash simulation/isaaclab/open_workspace.sh`로 다시 시도한다. [고정 리비전과 파일별 SHA-256](prepare_usd.py) · [Unitree 공식 GitHub 배포](https://github.com/unitreerobotics/unitree_model/tree/b6a8942b0803b6c137e58cef12beb4b03e4a2fa7/G1/29dof/usd/g1_29dof_rev_1_0)

## Codex를 컨테이너 안에서 사용하기

SSH 터미널에서 `Extracting`이 보이면 Docker가 이미지 레이어를 풀고 있다. 이미지 준비를 마친 후 1절의 작업 컨테이너에서 Git 복제·GPU 확인·설치를 진행한다. **`G1 workspace ready at …`가 출력되어 컨테이너의 Bash 프롬프트가 열린 뒤** 아래 명령을 입력한다. 현재 브랜치의 설치 스크립트는 OpenAI 공식 Linux 릴리스 0.175.0을 내려받고 설치기 SHA-256을 확인한다. CLI 경로는 `/usr/local/bin/codex`다. [설치 코드](install_codex.sh) · [공식 릴리스](https://github.com/openai/codex/releases/tag/rust-v0.175.0)

**작업 컨테이너 내부**에서 실행한다. 이미 이전 커밋으로 생성한 컨테이너에서 `codex`가 없으면 아래 조건문이 공식 설치기를 실행한다. 설치 경로와 인증 정보는 같은 컨테이너를 정지·재시작해도 보존된다.

```bash
if ! command -v codex >/dev/null; then
  (
    set -eu
    installer=$(mktemp)
    trap 'rm -f "$installer"' EXIT
    wget -q -O "$installer" https://github.com/openai/codex/releases/download/rust-v0.175.0/install.sh
    printf '%s  %s\n' a1b306ce2341477eb7d1394055936020e2e1e2889ef02381b2265b57b37b991d "$installer" | sha256sum --check
    CODEX_INSTALL_DIR=/usr/local/bin CODEX_NON_INTERACTIVE=1 sh "$installer" --release 0.175.0
  )
fi
codex --version
```

**같은 컨테이너 내부**에서 처음 한 번 로그인한다. 명령이 표시하는 주소를 본인 PC의 브라우저에서 열고 일회용 코드를 입력한다. 장치 코드 로그인이 꺼져 있으면 개인 ChatGPT 보안 설정 또는 조직 워크스페이스의 권한 설정에서 허용해야 한다. [공식 SSH 장치 로그인 안내](https://developers.openai.com/codex/auth/#login-on-headless-devices)

```bash
codex login --device-auth
codex login status
cd /workspace/g1-edu-loco
codex
```

개발 PC의 일회용 Ubuntu amd64 컨테이너에서 설치를 두 번 실행해 `codex-cli 0.175.0`과 장치 로그인 명령 제공을 확인했다. 같은 Docker 보안 옵션에서 Codex 내부 Linux 샌드박스로 셸 명령을 시험하자 `bwrap: No permissions to create a new namespace`로 중단됐다. A6000에서도 이 오류가 나면 기존 Docker 격리를 사용하는 실행 방식을 선택할 수 있다. **신뢰하는 저장소에서, 작업 컨테이너 안에서만** 다음 명령을 쓴다. 이 모드에서는 컨테이너 내부의 파일과 허용된 네트워크에 접근할 수 있다. `on-request`에서는 Codex가 승인을 요청할 수 있으며 명령마다 확인창이 뜨는 것은 아니다. [OpenAI의 컨테이너 격리 안내](https://developers.openai.com/codex/agent-approvals-security/)

```bash
codex --sandbox danger-full-access --ask-for-approval on-request
```

## 2. GPU·정책·Unitree 자산 확인

**작업 컨테이너 내부**에서 실행한다. `G1 workspace ready at …`가 출력된 후 진행한다.

```bash
set -e
cd /workspace/g1-edu-loco
nvidia-smi --query-gpu=uuid,name,pci.bus_id,driver_version,memory.total --format=csv
session_dir=$(mktemp -d /workspace/stair-check.XXXXXXXX)
echo "$session_dir"
/isaac-sim/python.sh simulation/isaaclab/preflight.py \
  --output "$session_dir/runtime.json"
/isaac-sim/python.sh docs/experiments/2026-12-10-stair-rl-prep/preflight/isaac_asset_probe.py \
  --headless --device cuda:0 \
  --usd /workspace/unitree_model/G1/29dof/usd/g1_29dof_rev_1_0/g1_29dof_rev_1_0.usd \
  --output "$session_dir/asset.json"
cat "$session_dir/runtime.json" "$session_dir/asset.json"
```

첫 JSON의 기대 상태는 `RUNTIME_AND_REFERENCE_VERIFIED`다. UUID와 단일 GPU, 실제 라이브러리 버전, 소스 리비전, USD·ONNX 해시, 개발 PC에서 보존한 실제 실패 직전 입력의 GPU 재생 오차를 기록한다. 두 번째 JSON의 `ASSET_INVENTORIED`는 PhysX에서 G1의 실제 29개 축·링크·게인·한계를 읽었다는 뜻이다. 이 명령들의 옵티마이저 갱신 횟수는 0이다. 서버 결과는 사용자가 실행한 JSON에서 확인한다. [GPU·정책 검사](preflight.py) · [자산 검사](../../docs/experiments/2026-12-10-stair-rl-prep/preflight/isaac_asset_probe.py)

## 3. 종료와 재접속

**작업 컨테이너 내부**에서 `exit`하면 최초 대화형 셸이 끝나고 컨테이너가 정지한다. 소스·로그·체크포인트는 이 컨테이너의 쓰기 레이어에 남는다. **같은 서버 SSH 터미널**에서 정지된 컨테이너를 다시 열 때에는 다음 명령을 사용한다.

```bash
docker start -ai jsj-g1-stair-a6000-1
```

별도 SSH 터미널에서 이미 실행 중인 컨테이너에 들어갈 때에는 `docker exec -it -w /workspace/g1-edu-loco jsj-g1-stair-a6000-1 bash`를 사용한다. 호스트 터미널에서 생성 옵션을 확인하는 명령은 다음과 같다. 출력에서 `DeviceIDs:["1"]`, `mounts=[]`, `ipc=private`, `network=bridge`, `privileged=false`를 확인한다.

```bash
docker inspect --format 'image={{.Config.Image}} gpu={{json .HostConfig.DeviceRequests}} mounts={{json .Mounts}} ipc={{.HostConfig.IpcMode}} network={{.HostConfig.NetworkMode}} privileged={{.HostConfig.Privileged}}' jsj-g1-stair-a6000-1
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

직접 SSH 생성 명령은 `python3 -m unittest simulation.isaaclab.test_ssh_setup -v`로 검산했다. 문서의 명령을 그대로 읽어 옵션을 검사하고, 작은 Git 저장소를 실제로 복제해 재시작 때 커밋이 유지되고 설치가 한 번만 수행되는지 확인했다. 별도로 개발 PC의 임시 CPU Docker 컨테이너에서 같은 `git clone` 명령으로 GitHub의 `dev` 브랜치도 복제했다. 실제 서버의 장치 할당은 사용자가 `docker inspect`와 `runtime.json`에서 확인한다. 새 Gaussian 로그확률 함수는 기존 탐색 MuJoCo 20회에서 수집한 원시 샘플 4,801개 모두에서 재계산한 확률비의 최대 `|ρ−1|`이 2.85×10⁻¹⁴ 미만이었다. [SSH 명령 시험](test_ssh_setup.py) · [탐색 기록](../../docs/experiments/2026-12-10-stair-rl-prep/exploration/README.md)

## 학습 구현과 승인 상태

2026-12-10에 A6000 컨테이너의 별도 작업본 `/workspace/g1-stair-isaac`에서 계단 전용 환경과 PyTorch PPO를 실행했다. GPU 입력 재생과 PhysX 29축 자산 점검을 통과했고, 상승 8·하강 8·연속 4개 환경에서 병렬 PPO 14회가 완료됐다. 280개 에피소드가 모두 하드웨어 한계로 종료됐다. 이 저장소의 서버 준비 명령은 2절까지이며, 실행한 학습 소스의 파일별 해시와 체크포인트는 서버 run 디렉터리에 있다. [학습 기록과 원본 위치](../../docs/experiments/2026-12-10-isaaclab-ppo/README.md) · [MuJoCo 연속 코스 기준선](../../docs/experiments/2026-12-10-continuous-stairs/README.md) · [정책 선발 설계](../../docs/experiments/2026-12-10-stair-rl-prep/policy-comparison/README.md)

계획은 같은 단일 A6000에서 공동 정책과 상승·하강 전문가+전환기를 순차 실행하는 방식이다. 각 후보에 동일한 환경 전이 예산과 시드를 쓴다. 초기 배치는 상승 40%, 하강 40%, 연속 20%의 슬롯으로 5·6.5·10·15 cm를 포함한다. GPU 메모리에 맞춰 동시 환경 수를 정하고 총 전이 수를 맞춘다. 수집 시 각 Actor의 원시 29축 Gaussian 샘플과 로그확률을 저장한다. 성공·하드 한계·코스 이탈·유한 기한은 terminal, 수집 배치 경계는 실제 다음 상태에서 bootstrap, 행동 없는 초기화 실패는 손실과 정규화에서 제외한다. GAE와 로그확률 모듈은 분석용 단위시험을 통과했다. 가중치 업데이트에는 이후 Isaac에서 수집할 새 rollout을 사용한다. [PPO 수집 수식](../policy/training_prep/ppo_rollout.py) · [단위시험](../policy/training_prep/test_ppo_rollout.py) · [코스 배분](../../docs/experiments/2026-12-10-stair-rl-prep/bidirectional-pilot.md)

### 75개 병렬 코스에서 시작 방향을 바꾸는 검증

새 평가에서 시작 위치와 방향을 함께 바꿀 때는 프로세스 환경 변수 `G1_STAIR_LANE_LAYOUT=centered`로 코스를 월드 원점 양쪽에 배치할 수 있다. 75개 코스의 중심은 0, +8, −8, …, +296, −296 m이며 가장 가까운 중심 사이 거리는 8 m다. 로봇, 지면, 계단, 카메라 복제 코스가 같은 좌표 규칙을 쓴다. 평가 및 재현용 작업 프로세스에도 같은 값을 전달한다. 기존 실험을 재현할 때는 해당 실험의 배치(`legacy` 또는 `centered`)를 선택한다. 배치를 기록하기 전 자료는 `legacy`다.

동일 정책의 좌표 정밀도 비교에는 `G1_STAIR_LANE_LAYOUT=compact-yz-v1`을 사용할 수 있다. 75개 코스가 Y ±56 m, Z ±16 m 안에 위치하도록 8 m 간격으로 층을 배치한다. 물리 및 영상은 스테이지 좌표를 사용한다. 궤적의 몸통·발·접촉 Z는 해당 층 기준이고, 스테이지 Z를 복원할 때는 `course_geometry.collider_geometry.lane_world_z_m`을 더한다. [GPU 하중·중력·복제 영상 검증](../../docs/experiments/2026-12-12-isaac-plateau-recovery/incident-285/precision/README.md)

기존 양의 Y 배치에서는 75개 중 슬롯 64의 중심이 512 m였고, 시작 위치 −8 cm·방향 −0.008 rad를 지정했을 때 PhysX가 읽어낸 몸통 Y 오차가 0.09155 mm였다. 중앙 배치로 같은 75개 위치·방향을 재실행했을 때 최대 Y 오차는 0.00763 mm였다. 위치 허용오차 0.05 mm와 방향 허용오차 0.00005 rad를 두 실험에 동일하게 적용했다. 개별 에피소드의 `lane_world_y_m`에 실제 코스 중심 Y가 저장된다.

**시뮬레이션 컨테이너 내부**에서 저장소 루트를 현재 디렉터리로 사용한다.

```bash
G1_STAIR_LANE_LAYOUT=centered /isaac-sim/python.sh -m simulation.isaaclab.stair_layout_readback /tmp/stair-75-reset.json
G1_STAIR_LANE_LAYOUT=centered /isaac-sim/python.sh -m simulation.isaaclab.stair_layout_readback --render-probe /tmp/stair-render-copies.json
```

## 안정 지지 보상으로 공개 Stair 정책 추가학습

**Isaac Lab 컨테이너 내부.** 저장소 루트에서 실행한다. `--updates`는 해당 실행의 누적 목표다. 기본 설정은 공개 ONNX, 792차원 Critic 전용 20업데이트, 행동 앵커 계수 0.02다. 10 cm 단계부터 계수를 줄일 때는 시작 시 `--high-rise-anchor-coef 0.005`를 추가한다. 동일 설정과 출력 경로에 `--resume`을 주면 마지막 원자적 체크포인트부터 재개한다.

```bash
/isaac-sim/python.sh simulation/isaaclab/stair_train.py --stable-step --official-init \
  --headless --enable_cameras --num-envs 75 --updates 100 \
  --output /workspace/runs/g1-stable-step-100
```

동일 발·디딤판에서 150 ms 동안 수직 하중이 체중의 35% 이상이고 압력 중심이 모든 모서리에서 15 mm 이상 안쪽이어야 한다. 그 구간의 모든 20 ms 평균 접선속도가 0.06 m/s 이하이고 이동거리 적분이 5 mm 이하여야 한다. 마지막 40 ms에는 해당 발이 양발 상면 수직 하중의 절반 이상을 받아야 한다. 진행 순서와 교대 지지를 만족한 단에 최초 한 번 +1.0을 지급한다. 완주 보너스는 마지막 평지 도달 시 +1.25이며 정지 지령 추종은 별도 항목이다.

학습 레인은 상행·하행·연속을 균등 배분하고 단방향 레인 약 1/4을 12단으로 구성한다. 25업데이트마다 별도 장면에서 현재 높이의 세 코스 × 다섯 디딤면 깊이 × 다섯 출발 위치를 평가한다. 코스 유형별 첫 단 안정 통과율 80%, 예정 단수 대비 통과율 65%, 엄격 완주율 40%를 연속 두 번 달성하면 5 → 6.5 → 10 → 15 → 20 cm 순서로 승급한다. 높이별 경미한 접촉 유예는 40·30·20·0·0 ms이다. 매 50업데이트에 기존 고정 75조건과 별도의 10단 상·하행 패널도 기록한다.

`update-*.json`에 레인별 보상과 종료 원인, 실제 transition 수, 평균 정책과 Critic의 해시, 앵커 손실 및 PPO 손실 대비 비율을 저장한다. `official_anchor_to_abs_policy_loss`의 분모는 보고된 평균 `policy_loss`의 절댓값이다. 미니배치 간 부호 상쇄를 확인할 때는 각 미니배치의 손실 절댓값을 표본 수로 가중 평균한 분모를 쓰는 `official_anchor_to_policy_abs`도 함께 본다. Critic 전용 기간에는 앵커 손실을 관측값으로 기록한다.

**Isaac Lab 컨테이너 내부.** 동결과 해제를 두 업데이트 안에 검증하는 스모크 명령이다.

```bash
/isaac-sim/python.sh simulation/isaaclab/stair_train.py --stable-step --official-init \
  --headless --enable_cameras --num-envs 12 --updates 2 --critic-warmup-updates 1 \
  --output /workspace/runs/g1-stable-step-new-smoke
```

[기준선·캘리브레이션·스모크 결과](../../docs/experiments/2026-12-13-stable-step/README.md) · [75레인 PPO 50·100 결과와 ONNX 내보내기](../../docs/experiments/2026-12-13-stable-100/README.md)

<a id="sequential-stair-ppo"></a>

## 14·19·24 cm 순차 계단 PPO

**A6000 Isaac Lab 컨테이너 내부**에서 실행한다. 이 컨테이너에 있는 공개 Stair 모델, 기존 PPO 50과 ONNX Runtime을 사용한다. 현재 A6000의 전용 `dev` 작업 디렉터리는 `/workspace/g1-dev`이고, 위 SSH 절차로 새로 복제한 컨테이너에서는 `/workspace/g1-edu-loco`를 사용한다.

```bash
cd /workspace/g1-dev
export PYTHONPATH="$PWD:/workspace/runs/isaac-g1-official-stair-ft-v1/verification/ort-lib"
/isaac-sim/python.sh -u -m simulation.isaaclab.stair_sequential_train \
  --ppo50-init --num-envs 288 --output /workspace/runs/g1-sequential-dev
```

기본 실행은 A6000에서 288레인을 사용한다. 기존 용량 탐색은 새 디렉터리에서 `--num-envs 0`으로 실행한다. 10단계에서 9개 지형을 균등 배치하고 긴 계단 비중 25%를 유지할 수 있도록 36개 단위로 폭을 선택한다. `probe-*.json`은 후보별 실제 시간과 측정 종료 시점의 장치 메모리를, `capacity.json`은 선택된 폭을 기록한다. 처리량은 같은 GPU의 다른 작업에 따라 달라질 수 있다.

1단계의 공개 정책과 PPO 50을 동일한 초기 조건·랜덤 시드에서 한 번씩 평가한다. 레인당 평균 비할인 반환이 높은 정책을 선택하며 동점이면 공개 정책을 사용한다. `baseline.json`에서 결과를 확인한다. 공개 정책으로 시작하면 처음 20회는 Critic만 갱신한다. 앵커 계수는 14 cm에서 0.005, 19 cm부터 0.002이다. `anchor_above_20pct`는 최근 10회 앵커 손실과 절대 정책 손실 비율 중앙값의 점검 표시다.

정책 틱마다 시간 보상 −0.04를 적용한다. 다음 단에서 체중의 35% 이상을 한 발로 40 ms 지지하면 최초 한 번 +15, 전 단 통과 후 마지막 평지 지지 시 +40이다. 양발이 각각 체중의 10% 이상을 지지하고 몸통 속도 ≤0.1 m/s, 요 속도 ≤0.2 rad/s, 몸통 위쪽 축의 수직 성분 ≥0.8이면 안정 정지를 누적한다. 출발·최종 평지 각각 연속 1초에 +5이고, 최종 정지와 같은 물리 틱에 성공 종료한다. 실패는 −100, 기한까지 목적지 미도달은 −20이다. 위치는 Unitree 원본 URDF의 관절별 하한·상한을 기준으로 판정한다. 범위 밖으로 0.05 rad를 초과한 틱 또는 같은 축이 범위 밖에 150틱(300 ms) 연속 머문 틱에 실패로 종료한다. 속도와 적용 토크는 같은 축·항목이 50틱 연속 한계를 초과하면 실패로 종료한다. 하드웨어 한계와 24 cm 양발·한 발 지지 자세 계산은 [사전 검증 기록](../../docs/experiments/2026-12-14-sequential-stairs/preflight.json)에 있다.

25회마다 평균 행동으로 평가하고 체크포인트를 저장한다. 12단은 도달·완주 수를 별도로 표시하고 승급 계산에서는 진행 방향에 따라 상행 또는 하행에 포함한다. 기존 승급 기준인 첫 단 도달률 ≥80%, 전체 단수 대비 통과율 ≥65%, 성공 종료율 ≥40%를 코스별로 연속 두 번 충족하면 승급한다. 24 cm 진입 전에 정적 자세를 현재 PhysX 관절 한계와 다시 대조한다. 승급 및 10단계 완료 시 실제 평가 입력으로 결합형·분리형 ONNX의 29축 최대 절대 오차 ≤1e−5를 확인한다. 결과는 `stage-*-onnx/parity.json`과 `final-onnx/parity.json`에 저장된다.

학습은 288레인에서 정책 행동 420개씩, 업데이트당 120,960개 전이를 수집한다. 중간에 종료한 레인은 해당 2 ms 틱의 보상과 사유를 확정하고 다음 20 ms 경계부터 새 행동을 받는다. 종료와 시간 만료에서는 GAE를 끊고, 수집 경계에서 계속 걷는 레인은 마지막 관측의 Critic 가치로 부트스트랩한다. 해당 레인의 물리 및 카메라 이력은 다음 업데이트까지 이어진다. 공유 장면에서 평가한 직후에는 학습 환경과 관측 버퍼를 함께 초기화한다.

원본 CPU 판정과 GPU 판정의 동시 비교는 새 디렉터리에 `--job parity --num-envs 4`로 실행한다. 별도의 새 디렉터리에서 `--ppo50-init --num-envs 288 --job smoke`를 실행하면 업데이트 두 번의 수집·PPO 시간, 실제 노출 수, 처리량, 메모리 및 관절 한계 종료 수가 `update-*.json`에 기록된다. 본 학습은 위 명령으로 새 디렉터리에서 PPO 50부터 시작한다. 이후 같은 디렉터리에서 재실행하면 마지막 체크포인트부터 이어간다.

`eval-*.json`의 `course_counts`는 상행 4단, 하행 4단, 연속 4+4단, 긴 12단별 레인 수·목적지 도달 수·정상 종료 수를 기록한다. `hardware_terminations`는 종료 레인 수와 위치·토크·속도별 해당 레인 수를 기록하며, 같은 틱에 둘 이상의 유형이 발동하면 각 유형에 한 번씩 집계한다.

[288레인 2업데이트 계측 및 실제 PhysX 동등성 검증 결과](../../docs/experiments/2026-12-14-sequential-stairs/vector-smoke.json)
