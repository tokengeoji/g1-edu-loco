<!-- Author: Codex (IIC) -->
# 머리 깊이 영상을 이용하는 G1 보행 정책 재생

논문 저자들이 배포한 MuJoCo 구현인 InstinctMJ에서 사전 학습된 G1 정책을 실행한다. 목표는 가상 G1이 계단·경사면에 접근할 때 머리 깊이 영상과 관절·관성 상태가 다음 보행 동작에 반영되는지 관찰하는 것이다. 이 실험은 **별도 Ubuntu 22.04 x86_64 시뮬레이션 PC**에서 수행한다. ROS, G1 기체 연결, 재학습은 필요하지 않다. [InstinctMJ 공식 설명](https://github.com/project-instinct/InstinctMJ/tree/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb)

### 1. 환경 설치

RTX 3080은 데스크톱 모델에 따라 VRAM이 10 또는 12 GB다. mjlab 1.6.0 개발팀은 RTX 40 시리즈 이상을 권장한다. 이 경로의 RTX 3080 성능과 최대 VRAM 사용량은 미측정이다. 아래 재생 예시는 GPU 한 장에서 환경 한 개를 사용한다. 원 논문의 Isaac 기반 InstinctLab은 Isaac Sim 5.1.0과 Isaac Lab `f73c331738`를 지정하며, NVIDIA가 제시한 Isaac Sim 5.1.0 최소 GPU는 RTX 4080, VRAM은 16 GB다. [GPU 제원](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3080-3080ti/) · [mjlab 권장 GPU](https://mujocolab.github.io/mjlab/v1.6.0/source/faq.html#what-gpu-do-you-recommend) · [InstinctLab](https://github.com/project-instinct/InstinctLab) · [Isaac Sim 5.1.0 요구사항](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)

**시뮬레이션 PC 터미널 · 최초 1회**

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
sudo apt-get update
sudo apt-get install -y git python3-venv libgl1 libegl1 libglfw3 libglib2.0-0
mkdir -p "$HOME/g1-parkour"
cd "$HOME/g1-parkour"
python3 -m venv tools
tools/bin/pip install 'uv==0.13.10'
git clone --depth 1 --branch v1.6.0 https://github.com/mujocolab/mjlab.git
git clone https://github.com/project-instinct/InstinctMJ.git
git -C InstinctMJ checkout --detach 6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb
cd InstinctMJ
../tools/bin/uv sync --locked --python 3.10
../tools/bin/uv run --locked instinct-list-envs
../tools/bin/uv run --locked python -c 'import torch, warp as wp; print(torch.cuda.get_device_name(0), wp.get_device("cuda:0"))'
```

마지막 두 명령에서 `Instinct-Parkour-Target-Amp-G1-Play-v0`와 GPU 이름이 보여야 한다. `nvidia-smi`부터 실패하면 시뮬레이션 PC의 NVIDIA 드라이버를 먼저 설정한다. mjlab 체크아웃을 InstinctMJ와 나란히 두어야 공식 잠금 파일의 `../mjlab` 경로가 맞는다. 이 버전은 MuJoCo와 MuJoCo Warp 3.11.0, PyTorch 2.10.0을 사용한다.

### 2. 가중치와 참조 동작 받기

아래 Google Drive는 **InstinctMJ용**이다. 원래 Isaac용 모델은 관절 순서가 다르다. 폴더 전체를 받으면 `model_57000.pt`, `params/`, `parkour_motion_reference/`가 함께 내려온다. [저자가 배포한 MuJoCo용 가중치와 데이터](https://drive.google.com/drive/folders/1B2AP5MEC5hDF7w5ws9oIiRKStL_gRxhE) · [체크포인트 호환성 안내](https://github.com/project-instinct/InstinctMJ/tree/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb#attention)

**시뮬레이션 PC 터미널**

```bash
cd "$HOME/g1-parkour"
tools/bin/uvx --from 'gdown==6.5.2' gdown \
  'https://drive.google.com/drive/folders/1B2AP5MEC5hDF7w5ws9oIiRKStL_gRxhE' -O parkour
ls -lh parkour/model_57000.pt parkour/params/{agent,env}.yaml \
  parkour/parkour_motion_reference/parkour_motion_without_run{.yaml,_retargetted.npz}
sha256sum -c <<'SUMS'
ecc8adc5beb2c1a3a7acf1b6640fa2759dd8227f49773d31fdc2fc53e0136fd7  parkour/model_57000.pt
7cfb7c1dcaa6f2a55a13c4849be9e17b4c960ce4015c500ac0ddfb9d77f4ba5b  parkour/parkour_motion_reference/parkour_motion_without_run_retargetted.npz
SUMS
cd InstinctMJ
sed -i 's|^_PARKOUR_DATASET_DIR = .*|_PARKOUR_DATASET_DIR = os.path.expanduser("~/g1-parkour/parkour/parkour_motion_reference")|' \
  src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py
```

SHA-256 두 개는 이 안내를 작성하면서 저자의 공개 폴더에서 받은 파일로 계산했다. 둘 다 `OK`인지 확인한다. Drive가 다운로드를 제한하면 위 공개 폴더를 브라우저에서 내려받아 `~/g1-parkour/parkour/`에 같은 구조로 푼다. 마지막 명령은 저자가 지정하도록 한 로컬 데이터 경로 한 줄을 설정한다.

### 3. 체크포인트 로드와 지형별 재생

**시뮬레이션 PC 터미널 · 화면 없이 300 제어 스텝 실행**

```bash
cd "$HOME/g1-parkour/InstinctMJ"
run="$HOME/g1-parkour/parkour"
../tools/bin/uv run --locked instinct-play Instinct-Parkour-Target-Amp-G1-Play-v0 \
  --load-run "$run" --checkpoint-file "$run/model_57000.pt" \
  --device cuda:0 --num-envs 1 --viewer none --max-steps 300
```

저자의 기본 장면에는 여러 종류의 지형이 섞인다. 아래 함수는 원하는 지형의 생성 비율만 100%로 지정한 후 같은 공식 재생 함수를 호출한다. 각각의 창을 닫거나 `Ctrl+C`로 마치면 다음 지형을 열 수 있다.

**시뮬레이션 PC 그래픽 데스크톱의 터미널 · 오르막 계단과 경사면**

```bash
cd "$HOME/g1-parkour/InstinctMJ"
play_terrain() {
  local run="$HOME/g1-parkour/parkour"
  G1_PLAY_TERRAIN="$1" ../tools/bin/uv run --locked python - \
    Instinct-Parkour-Target-Amp-G1-Play-v0 --load-run "$run" \
    --checkpoint-file "$run/model_57000.pt" --num-envs 1 --device cuda:0 --viewer native <<'PY'
import os
from instinct_mj.tasks.parkour.config.parkour_env_cfg import ROUGH_TERRAINS_CFG_PLAY
from instinct_mj.scripts.instinct_rl.play import main

name = os.environ["G1_PLAY_TERRAIN"]
terrain = ROUGH_TERRAINS_CFG_PLAY.sub_terrains[name]
terrain.proportion = 1.0
ROUGH_TERRAINS_CFG_PLAY.sub_terrains = {name: terrain}
main()
PY
}
play_terrain pyramid_stairs
play_terrain hf_pyramid_slope_inv
```

내리막 계단은 같은 터미널에서 `play_terrain pyramid_stairs_inv`로 선택한다. 첫 번째 계단 프리셋의 설계값은 단높이 범위 5–23 cm, 디딤판 깊이 30 cm다. 이 값은 시뮬레이터 지형 생성 파라미터다. [공식 지형 설정](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/src/instinct_mj/tasks/parkour/config/parkour_env_cfg.py)

### 확인할 결과

| 확인 항목 | 재생 결과를 해석하는 기준 |
|---|---|
| 깊이 입력 | 공식 설정은 상체에 머리 카메라의 상대 위치를 적용하고 64×36 광축 깊이를 렌더링한다. 하단 중앙 32×18을 잘라 흐림·정규화를 적용한 뒤 깊이 이력 8장을 정책 관측에 넣는다. G1 실물의 USB 센서·노출·누락 픽셀은 별도 검증 대상이다. |
| 정책 보행 | 한 시도마다 지형, 진입 방향, 목표 지점 도달, 넘어짐·리셋을 함께 기록한다. `--max-steps 300` 종료는 프로그램 초기화·추론 여부를 검사한다. 실제 통과는 해당 장면에서 확인한다. |
| 치수와 통과 가능성 | 저자의 정책은 깊이·기체 상태에서 관절 동작을 계산한다. 특정 단높이 허용 기준이나 실기체 통과 판정값을 반환하지 않는다. 치수 오차는 프로젝트의 깊이 분석 결과와 지형 설계값으로 비교한다. |

이 문서의 체크포인트 파일명, 데이터 집합, 잠금 버전 및 CLI 인자를 공식 배포물과 대조했다. 위 정책의 RTX 3080 재생, 해당 PC의 프레임률과 계단·경사 통과율은 현장 검증 전이다. InstinctMJ 코드의 라이선스는 CC BY-NC 4.0이다. [정책 관측 설정](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py) · [공식 재생 소스](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/src/instinct_mj/scripts/instinct_rl/play.py) · [이용 조건](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/LICENSE)
