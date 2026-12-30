<!-- Author: Codex (IIC) -->
# GPU 0에서 G1 4단 계단 학습하기

`dev`의 기본 학습은 **4단 오르기와 4단 내려가기** 두 조건만 사용한다. 한 단의 높이는 17 cm, 진행 방향 발판 깊이는 33 cm다. 총 높이 차는 68 cm, 발판 네 개의 수평 길이는 132 cm다. 두 코스는 각자 출발 평지와 도착 평지가 있다.

### 로컬 CPU 접촉 검산 · 2026-12-30

두 환경 모두 Isaac Lab의 `ContactSensor`를 만들지 않고 PhysX 접촉 배열을 직접 읽는다. CPU에서는 시뮬레이션 컨텍스트를 만든 직후 [접촉 보고](stair_contacts.py)를 켠다. 기본 설정의 배경은 [Isaac Lab 릴리스 노트](https://isaac-sim.github.io/IsaacLab/v2.3.1/source/refs/release_notes.html)에 있다. 이 변경은 CUDA 경로에 설정을 쓰지 않는다.

4단·500 Hz 벡터 환경의 상하행 두 레인에서 정지 상태 25틱을 비교했다. 수정 전에는 두 레인 모두 발 하중이 0이었다. 수정 후에는 각 23틱에서 평지 윗면 하중이 검출됐다. 관절 궤적의 SHA-256은 전후 동일했다. 이전 CPU 평가에서 접촉이 계속 0인 경우 해당 결과로 무접촉이나 지지 실패를 판정할 수 없다. 과거 GPU 학습에서 같은 현상이 발생했는지는 확인되지 않았다.

<a id="gpu0-status"></a>

## 2026-12-15 진행 상황

| 호스트 장치 | 역할 | 확인한 상태 |
| --- | --- | --- |
| GPU 0 · PCI `19:00.0` | `jsj-g1-stair-a6000-0`에서 4단 상행 144개와 하행 144개를 실행하도록 설정 | 설치 복구와 CPU·PhysX·스모크 검증 후 PPO 50 기준선을 저장하고 학습 수집에 진입했다. [검증 기록](../../docs/experiments/2026-12-15-gpu0-17x33/README.md) |
| GPU 1 · PCI `67:00.0` | `jsj-g1-stair-a6000-1`에서 기존 순차 계단 PPO를 실행하고 새 환경에 설치 파일을 제공 | 10:43 UTC에 기존 학습 프로세스가 실행 중이었다. 해당 시점의 최신 기록은 `g1-sequential-vector-continuous/update-000016.json`으로, 1단계 288개 레인에서 120,960개 전이를 수집했다. |

아래 명령의 `gpu1` 변수는 **복사 원본 컨테이너**를 가리킨다. [시작 스크립트](start_gpu0.sh)는 `--gpus device=0`으로 새 컨테이너에 호스트 GPU 0만 할당한다. 각 컨테이너 안에서는 한 장씩 보이므로 둘 다 `cuda:0`이다. 물리 장치는 위 표의 PCI 주소로 구분한다.

**설치 오류와 복구.** [최초 구성](https://github.com/tokengeoji/g1-edu-loco/commit/ae6ca1fca820268c6a0c1fac09b74f916cbe5700)에서 오프라인 설치에 필요한 파일 하나가 빠졌다. [수정 커밋](https://github.com/tokengeoji/g1-edu-loco/commit/0531683a6da407c5c4a8e973986e2353232363ff)에서는 GPU 1의 pip 캐시에서 SHA-256을 확인한 `argcomplete 3.8.0` 설치 파일을 따로 전송한다. 별도 환경에서 같은 오류를 재현한 뒤 의존성 검사를 켠 채 `argcomplete 3.8.0`과 `unitree_rl_lab 0.2.1`의 오프라인 설치를 확인했다. 시작·재시도 관련 테스트 13개가 통과했다.

**준비된 GPU 0 컨테이너**에서는 [고정 4단 실험](#sequential-stair-ppo)과 [상태 조회](#상태-조회)를 사용한다. 아래 최초 설치 절차는 이 실험에서 다시 실행하지 않는다.

## 1. 학습 서버에서 GPU 0 터미널 열기

**A6000 서버 호스트의 새 SSH 터미널**에서 아래 블록을 실행한다. GPU 1 컨테이너의 `/workspace/g1-edu-loco`에 최신 `dev` 작업본이 있어야 한다. 기존 학습용 작업본을 덮어쓰지 않는다. NVIDIA 이미지 이용 조건에 동의한 경우 사용한다. [NVIDIA 컨테이너 사용 조건](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_container.html)

```bash
gpu1=jsj-g1-stair-a6000-1
setup=$(docker exec "$gpu1" cat /workspace/g1-edu-loco/simulation/isaaclab/start_gpu0.sh) &&
  bash -c "$setup" -- "$gpu1"
```

[시작 스크립트](start_gpu0.sh)는 원본과 동일한 이미지 ID로 `jsj-g1-stair-a6000-0`을 만든다. [복사 목록](gpu0_seed.py)에 따라 커밋된 소스, Unitree RL Lab, USD, 공개 Stair 모델, PPO 50과 해당 검증 파일, ONNX Runtime, CLI 실행 파일을 Docker를 통해 직접 전송한다. 기존 학습 프로세스, 개인 로그인 정보, 홈 설정과 학습 출력 디렉터리 전체는 복사 대상에서 제외한다. 호스트에 작업 파일이나 공유 볼륨을 만들지 않는다.

첫 실행 시 RTX A6000 한 장과 PCI `00000000:19:00.0`을 확인하고 UUID를 고정한다. GPU 1의 주소는 `00000000:67:00.0`이다. 컨테이너 안에서는 각각 할당받은 카드가 `cuda:0`으로 표시된다. 설치가 끝나면 GPU 정책 재생과 단위시험을 거쳐 `Ready on …` 메시지와 함께 `/workspace/g1-edu-loco` 셸이 열린다. 학습은 자동으로 시작되지 않는다. [학습 시작 방법](#sequential-stair-ppo)

설치가 끊어지면 같은 블록을 다시 실행한다. 최초 버전에서 복사한 작업본(`ae6ca1f`)도 그대로 사용한다. 이미지 ID, 원본 리비전 라벨, 장치 할당 또는 격리 설정이 다르면 기존 컨테이너를 보존하고 중단한다. 이미 준비된 셸에 다시 들어가려면 **서버 호스트**에서 다음 명령을 사용한다.

```bash
docker exec -it -w /workspace/g1-edu-loco jsj-g1-stair-a6000-0 bash -ec 'source simulation/isaaclab/workspace_gpu.sh && exec bash -i'
```

이 방식에서는 셸을 닫아도 컨테이너가 유지된다. 컨테이너가 정지된 경우 먼저 호스트에서 `docker start jsj-g1-stair-a6000-0`을 실행한다.

### GPU 1 원본이 없는 서버에서 기본 이미지로 시작하기

**서버 호스트**에서 `jsj-g1-isaaclab:2.3.0`을 사용하는 대체 절차다. 아래 방식은 공개 자산만 새로 설치하므로 현 서버 전용 PPO 50과 ONNX Runtime, `g1-train`은 포함하지 않는다. 이미 1절의 터미널이 있으면 이 절차를 건너뛴다.

```bash
docker run -it --name jsj-g1-stair-a6000-0 --pull=never --platform linux/amd64 \
  --gpus device=0 -e NVIDIA_VISIBLE_DEVICES=0 \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility -e ACCEPT_EULA=Y \
  --ipc=private --shm-size=2g --network bridge --security-opt=no-new-privileges:true \
  --label org.iic.purpose=g1-stair-sim --workdir /workspace --entrypoint /bin/bash \
  jsj-g1-isaaclab:2.3.0 -ec '
    if [[ ! -d g1-edu-loco/.git ]]; then
      git clone --depth=1 --single-branch --branch dev https://github.com/tokengeoji/g1-edu-loco.git g1-edu-loco
    fi
    exec bash g1-edu-loco/simulation/isaaclab/open_workspace.sh'
```

같은 컨테이너에서 Git 복제, GPU 확인, Unitree CLI·자산·정책·Codex 설치를 수행한다. GPU 0번만 할당하고 시작할 때 모델명·PCI 주소·단일 장치 여부를 검사한다. 최초 UUID를 컨테이너 안에 기록해 재시작 시 대조한다. 터미널에 `G1 workspace ready at …`가 뜨면 `/workspace/g1-edu-loco`의 작업 셸에 들어온 상태다. 여기에서 도구와 향후 학습을 실행한다. 이 명령의 옵티마이저 갱신은 0회다. [시작 코드](open_workspace.sh) · [GPU 확인](workspace_gpu.sh) · [설치 코드](prepare.sh)

이미 생성한 컨테이너에 다시 들어가는 명령은 3절에 있다. **다른 서버에 이미지를 처음 준비할 때만**, 아래 명령으로 고정 이미지를 받고 프로젝트 태그를 붙인다. 확인된 동일 이름의 태그가 있는 현재 서버에서는 위 대체 절차의 `docker run`부터 시작한다.

```bash
base='nvcr.io/nvidia/isaac-lab@sha256:f1eae1f847cc77e00738d919138d78dde9a12589da9a83b4909555a4abeddb20'
docker pull --platform linux/amd64 "$base" &&
  { docker image inspect jsj-g1-isaaclab:2.3.0 >/dev/null 2>&1 || docker image tag "$base" jsj-g1-isaaclab:2.3.0; } &&
  test "$(docker image inspect --format '{{.Id}}' jsj-g1-isaaclab:2.3.0)" = "$(docker image inspect --format '{{.Id}}' "$base")"
```

현재 준비기는 Unitree의 Hugging Face 배포처에서 네트워크 오류가 발생하면 Unitree 공식 GitHub LFS 배포처를 시도한다. 두 출처에서 받은 USD 4개 파일을 각각 기존 SHA-256과 대조했다. 유효한 캐시는 재사용하고 해시 불일치에서는 중단한다. 이 버전을 사용하는 대화형 컨테이너에서는 다른 설치 실패 시에도 `G1 workspace setup incomplete` 문구와 함께 복구 셸이 열린다. 원인을 해결한 후 **그 셸 안에서** `exec bash simulation/isaaclab/open_workspace.sh`로 다시 시도한다. [고정 리비전과 파일별 SHA-256](prepare_usd.py) · [Unitree 공식 GitHub 배포](https://github.com/unitreerobotics/unitree_model/tree/b6a8942b0803b6c137e58cef12beb4b03e4a2fa7/G1/29dof/usd/g1_29dof_rev_1_0)

## Codex를 컨테이너 안에서 사용하기

1절에서 복사한 Codex는 기존 컨테이너와 같은 0.177.4이다. 새 컨테이너에서는 별도로 로그인한다. 아래 0.175.0 설치 절차는 대체 절차에서만 사용한다.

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

<a id="gpu0-runtime"></a>

## 2. GPU·정책·Unitree 자산 확인

**작업 컨테이너 내부**에서 셸이 열리면 실행한다. 1절의 복사 방식은 첫 실행 때 GPU 정책 재생까지 자동으로 확인한다.

```bash
set -e
cd /workspace/g1-edu-loco
source simulation/isaaclab/workspace_gpu.sh
nvidia-smi --query-gpu=uuid,name,pci.bus_id,driver_version,memory.total --format=csv
cat /isaac-sim/VERSION /workspace/isaaclab/VERSION
PYTHONPATH="/workspace/ort-lib:${PYTHONPATH:-}" /isaac-sim/python.sh -c 'import argcomplete, onnxruntime, importlib.metadata as m; print(m.version("argcomplete"), onnxruntime.__version__)'
session_dir=$(mktemp -d /workspace/stair-check.XXXXXXXX)
echo "$session_dir"
G1_SOURCE_COMMIT=$(git rev-parse HEAD) /isaac-sim/python.sh simulation/isaaclab/preflight.py \
  --output "$session_dir/runtime.json"
/isaac-sim/python.sh docs/experiments/2026-12-10-stair-rl-prep/preflight/isaac_asset_probe.py \
  --headless --device cuda:0 \
  --usd /workspace/unitree_model/G1/29dof/usd/g1_29dof_rev_1_0/g1_29dof_rev_1_0.usd \
  --output "$session_dir/asset.json"
cat "$session_dir/runtime.json" "$session_dir/asset.json"
```

첫 JSON의 기대 상태는 `RUNTIME_AND_REFERENCE_VERIFIED`다. UUID와 단일 GPU, 실제 라이브러리 버전, 소스 리비전, USD·ONNX 해시, 개발 PC에서 보존한 실제 실패 직전 입력의 GPU 재생 오차를 기록한다. 두 번째 JSON의 `ASSET_INVENTORIED`는 PhysX에서 G1의 실제 29개 축·링크·게인·한계를 읽었다는 뜻이다. 이 명령들의 옵티마이저 갱신 횟수는 0이다. 서버 결과는 사용자가 실행한 JSON에서 확인한다. [GPU·정책 검사](preflight.py) · [자산 검사](../../docs/experiments/2026-12-10-stair-rl-prep/preflight/isaac_asset_probe.py)

## 3. 대체 절차로 만든 대화형 컨테이너의 종료와 재접속

**작업 컨테이너 내부**에서 `exit`하면 최초 대화형 셸이 끝나고 컨테이너가 정지한다. 소스·로그·체크포인트는 이 컨테이너의 쓰기 레이어에 남는다. **같은 서버 SSH 터미널**에서 정지된 컨테이너를 다시 열 때에는 다음 명령을 사용한다.

```bash
docker start -ai jsj-g1-stair-a6000-0
```

별도 SSH 터미널에서 이미 실행 중인 컨테이너에 들어갈 때에는 `docker exec -it -w /workspace/g1-edu-loco jsj-g1-stair-a6000-0 bash`를 사용한다. 호스트 터미널에서 생성 옵션을 확인하는 명령은 다음과 같다. 출력에서 `DeviceIDs:["0"]`, `mounts=[]`, `ipc=private`, `network=bridge`, `privileged=false`를 확인한다.

```bash
docker inspect --format 'image={{.Config.Image}} gpu={{json .HostConfig.DeviceRequests}} mounts={{json .Mounts}} ipc={{.HostConfig.IpcMode}} network={{.HostConfig.NetworkMode}} privileged={{.HostConfig.Privileged}}' jsj-g1-stair-a6000-0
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

<a id="sequential-stair-ppo"></a>

## 4단 오르기와 내려가기 PPO

[2026-12-15 GPU 0의 검증 수치와 PPO 50 기준선](../../docs/experiments/2026-12-15-gpu0-17x33/README.md)

이미 준비된 **GPU 0 컨테이너 내부**에서 실행한다. 작업본의 [실행 파일](train_gpu0.sh)을 직접 지정한다. 기존 설치본의 `g1-train`에는 과거 출력 경로가 남아 있을 수 있다. 이 실험에서는 다른 컨테이너에서 파일을 가져오지 않는다.

한 번의 업데이트에서 **상행 144개와 하행 144개**를 420틱씩 진행한다. 짝수 레인은 상행, 홀수 레인은 하행으로 고정하며 리셋과 평가에도 같은 배치를 쓴다. 한 단은 0.17 m × 0.33 m, 네 단 합계는 0.68 m × 1.32 m다. 한 에피소드의 기한은 10초다. PPO의 공개 정책 앵커 계수는 0.005다. Actor는 기존 신체 이력 768개와 깊이 이력 8 × 18 × 32를 받아 행동 29개를 출력한다. Critic 전용 입력은 792개다.

### 보상과 지표

[CPU 판정](stair_sequential.py)과 [GPU 판정](stair_gpu_judge.py)은 계수를 공유한다. 물리는 500 Hz, 정책은 50 Hz다. 통과와 정지 판정은 물리 스텝마다 검사한다. 시간 비용과 정규화 세 항목은 20 ms 구간의 첫 물리 스텝에서 한 번만 계산한다. 표의 정규화 계수에는 이미 `dt = 0.02`를 곱했다.

| 항목 | 보상 | 판정 |
| --- | ---: | --- |
| step | +1.5 | 다음 디딤판에서 한 발의 하중이 체중의 35% 이상인 상태가 40 ms 연속 유지되면 단별 최초 1회 |
| destination | +4.0 | 네 단 통과 후 도착 평지에 도달해 지지하면 최초 1회 |
| standing | +0.5 | 출발·도착 평지에서 양발로 1초 정지할 때 각각 1회. 도착 정지까지 마쳐야 완주 |
| time | −0.004 | 정책 틱마다 부과하므로 초당 −0.2 |
| failure | −10.0 | 낙상, 코스 이탈, 몸통 충돌 또는 하드웨어 한계로 종료 |
| unfinished | −2.0 | 도착 평지 도달 전에 시간 만료 |
| edge_penetration | −0.08 × 발 수 | 디딤판의 네 변에서 15 mm 안쪽으로 설정한 영역을 벗어난 지지발 |
| feet_slide | −0.008 × 속도 합 | 평지를 포함한 접촉 지지발의 수평 미끄러짐 속도 합(m/s) |
| action_rate | −0.0001 × 제곱합 | 직전 정책 행동과 현재 행동의 29축 차이 제곱합. 에피소드 첫 틱은 제외하고 부분 리셋한 레인의 이력만 초기화 |

모서리 비용은 **논문 수식을 단순화한 버전**이다. 위쪽 면에서 기존 지지 기준인 체중의 10% 이상이 실렸을 때 디딤판별 접촉점의 하중 가중 중심을 검사한다. 같은 발이 여러 모서리를 위반해도 한 번만 센다. 미끄러짐은 발별 상면 접촉 하중이 같은 기준 이상일 때 접촉점 XY 속력의 하중 가중 평균을 쓴다. 두 비용 모두 공중에 있는 발은 제외한다. 하드웨어 한계로 거부한 물리 상태의 접촉은 보상에 넣지 않는다. 기존 URDF 위치·속도·토크 판정과 Actor 입력, ONNX 입출력을 유지한다.

`update-*.json`과 `eval-*.json`의 [지표 집계 코드](stair_sequential_metrics.py)는 9개 항목을 원시 측정값으로 다시 계산한다. `reward_means`는 정책 전이당 평균, `regularization_to_positive`는 정규화 비용 절댓값 합계를 양의 보상 합계로 나눈 값이다. 항목별 비율은 `regularization_ratios`다. `directions`의 단별 도달은 해당 단 상면에서 양의 하중을 관측한 경우, 통과는 위 40 ms 조건을 충족한 경우다. 도달률·통과율·완주율은 해당 구간에 종료된 에피소드 기준이다. 모서리 위반율은 위반한 발 수를 디딤판 지지발 수로 나눈다. 분모가 0이면 `null`로 기록한다. `failures`는 원인별 횟수다.

학습 손실, 엔트로피, KL과 설명분산은 해당 업데이트의 값이다. 설명분산은 갱신 전 Critic 예측과 GAE 반환값으로 계산한다. 평균 행동 평가에서는 옵티마이저를 갱신하지 않고 직전 업데이트 지표를 `loss_source`와 함께 표시한다. GPU 사용률과 장치 메모리는 기록 시점의 표본이다. `peak_torch_mib`는 업데이트 중 PyTorch 할당량의 최댓값이다.

### 검증 후 시작

**GPU 0 컨테이너 내부**에서 새 실험을 시작할 때만 아래 순서로 진행한다. 이미 실행 중인 경우 아래의 상태 조회만 사용한다. GPU가 한 장이고 PCI가 `00000000:19:00.0`이며 고정 UUID가 일치해야 한다. `/workspace/runs/g1-stable-step-100/`의 `update-000050.pt`와 `fixed-000050.json`이 [보관된 해시](../../docs/experiments/2026-12-13-stable-100/ascent-diagnosis/source-checks.json)와 일치해야 한다. 파일이 없거나 다르면 중단한다.

```bash
set -e
cd /workspace/g1-edu-loco
source simulation/isaaclab/workspace_gpu.sh
run=/workspace/runs/g1-stair-17x33-gpu0
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /isaac-sim/python.sh -m unittest \
  simulation.isaaclab.test_gpu0_setup simulation.isaaclab.test_stair_gpu0_train \
  simulation.isaaclab.test_stair_gpu_judge.TensorParity simulation.isaaclab.test_stair_sequential{,_collect,_metrics,_sensors} \
  simulation.isaaclab.test_stair_contact_motion simulation.isaaclab.test_stair_ppo_optimizer \
  simulation.isaaclab.test_stair_domain simulation.policy.training_prep.test_ppo_rollout
mkdir "$run-parity"
bash simulation/isaaclab/train_gpu0.sh --job parity --num-envs 4 --output "$run-parity" >"$run-parity/stage-1.log" 2>&1
cat "$run-parity/physx-parity.json"
mkdir "$run-smoke"
bash simulation/isaaclab/train_gpu0.sh --job smoke --num-envs 288 --output "$run-smoke" >"$run-smoke/stage-1.log" 2>&1
cat "$run-smoke"/update-*.json
```

**GPU 0 컨테이너 내부**에서 두 업데이트의 유한성, 메모리, 처리량, 보상 오차와 `critic_vs_gae`를 확인한 뒤 시작한다. 본 학습은 검증한 PPO 50의 Actor·Critic·log_std·Adam 전체 상태를 다시 읽어 원본과 비교한다. 처음에 평균 행동 기준선을 `baseline.json`에 한 번 기록한다. 기준선의 옵티마이저 갱신과 연속 달성 횟수는 모두 0이다.

```bash
cd /workspace/g1-edu-loco
run=/workspace/runs/g1-stair-17x33-gpu0
mkdir "$run" &&
  { nohup setsid bash simulation/isaaclab/train_gpu0.sh --output "$run" >"$run/launcher.log" 2>&1 </dev/null &
    echo "$!" >"$run/launcher.pid"
  }
```

[학습 프로세스](stair_sequential_train.py)는 PPO 50 이후 추가 업데이트를 1부터 센다. 25회마다 288레인의 평균 행동을 평가하고 `latest.pt`와 `best.pt`를 원자적으로 갱신한다. 두 파일은 해당 `update-*.pt`를 가리키는 상대 경로 링크다. 두 완주율의 최솟값, 평균 순으로 비교하며 둘 다 같으면 이전 최고 기록을 유지한다. 양방향 모두 80% 이상(각 144개 중 116개 이상)을 연속 두 번 달성하면 최고 정책을 `final-onnx`로 내보낸다. 결합형·분리형 ONNX를 저장된 288레인 입력에서 PyTorch와 GPU 행동에 대조하고 최대 절대오차가 1e-5 이하여야 `target_met`으로 기록한다. 500번째에도 기준을 만족하지 못하면 `stage-1-complete.json`에 `target_not_met`을 기록하고 종료한다.

### 상태 조회

**GPU 0 컨테이너 내부**에서 실행한다. [상태 조회 도구](stair_gpu0_status.py)는 실행 경로를 생략하면 본 학습의 기준선, 최신 업데이트와 평가, 체크포인트와 종료 상태를 표시한다. 스모크를 보려면 인자로 `/workspace/runs/g1-stair-17x33-gpu0-smoke`를 준다.

```bash
cd /workspace/g1-edu-loco
python3 simulation/isaaclab/stair_gpu0_status.py
tail -n 15 /workspace/runs/g1-stair-17x33-gpu0/stage-1.log
nvidia-smi --query-gpu=pci.bus_id,utilization.gpu,memory.used,memory.total --format=csv
```

## GPU 1의 과거 실험 기록

다음은 이전 실험의 재현용 기록이다. GPU 0의 기본 학습은 위 [고정 4단 실험](#sequential-stair-ppo) 절차를 사용한다.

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
