<!-- Author: Codex (IIC) -->
# Ubuntu 22.04 시뮬레이션 PC에서 G1 보행과 머리 깊이 카메라 시험하기

모든 명령은 **별도 Ubuntu 22.04 x86_64 시뮬레이션 PC (RAM 64 GB, RTX 3080)**에서 실행한다. 로봇 전원을 끈 상태에서도 실험할 수 있다. MuJoCo가 물리와 센서를 계산하고, Unitree의 공개 모델과 보행 정책을 사용한다. ROS 2·DDS·Docker·실물 카메라 연결은 설치 과정에 필요하지 않다.

| 해볼 실험 | 사용하는 모델·입력 | 확인할 결과 |
| --- | --- | --- |
| [키보드 보행](teleop/README.md) | Unitree 공개 12관절 평지 정책에 기존 텔레옵과 같은 키로 목표 속도 입력 | 전진·후진 변위, 정지, 키 입력 만료, Ctrl+C 종료 |
| [실시간 모니터와 로그 재생](monitoring/README.md) | 모의 관절 각도·각속도·토크를 기존 웹 화면에 표시 | 모의 기록 저장·표시. 실측 온도 표시를 시험하려면 기존 PC2 온도 기록을 재생 |
| [고정 자세에서 계단·언덕 측정](mujoco/README.md) | 29관절 G1 머리 위치에서 렌더링한 깊이 → 3차원 점 → 계단 치수 또는 경사각 | 터미널의 측정값, RGB·깊이 영상, 장면 설계값과의 오차 |
| [움직이는 로봇에서 논문 정책 평가](policy/README.md) | 머리와 함께 움직이는 가상 카메라의 깊이 이력과 몸 상태 → 공개 Stair ONNX → 29개 관절 목표 | 평지 이동, 경사로 상단 접촉, 계단 등반 또는 낙상. 정책이 본 깊이 8장, 궤적과 종료 원인을 기록 |
| [논문 저자들의 공식 MuJoCo 포팅](policy/instinctmj-ko.md) | InstinctMJ 전용 체크포인트·환경·GPU | 저자가 구성한 장면에서 GPU로 별도 재생 |

## 1. 처음 한 번 설치

**Ubuntu 시뮬레이션 PC · 터미널**

```bash
uname -m
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
sudo apt-get update
sudo apt-get install -y git ca-certificates python3.10-venv libgl1 libegl1 libglfw3 libosmesa6
git clone --branch jsj --single-branch https://github.com/tokengeoji/g1-edu-loco.git
cd g1-edu-loco
bash simulation/setup.sh
source simulation/.venv/bin/activate
```

`uname -m` 출력은 `x86_64`다. 설치 스크립트는 저장소 안의 `simulation/.venv`에 MuJoCo 3.3.7, CPU PyTorch, ONNX Runtime과 깊이 처리 의존성을 설치하고 `simulation/vendor/`에 버전을 고정한 Unitree 모델을 받는다. 이미 복제해 둔 경우 저장소에서 `git pull --ff-only origin jsj` 후 같은 설치 명령을 실행한다. 다른 터미널을 열 때도 저장소 루트로 이동하고 `source simulation/.venv/bin/activate`를 실행한다.

RTX 3080에서는 MuJoCo를 기본으로 사용한다. 논문 저자의 InstinctLab 설치 조합은 Isaac Sim 5.1을 사용하며 NVIDIA가 명시한 최소 GPU는 RTX 4080, VRAM 16 GB다. 이 가이드의 기본 실험은 CPU에서 물리·보행 추론을 수행한다. 화면은 OpenGL, 창 없는 깊이 렌더링은 EGL을 사용한다. [NVIDIA 요구 사양](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html) · [InstinctLab](https://github.com/project-instinct/InstinctLab) · [Unitree RL Gym](https://github.com/unitreerobotics/unitree_rl_gym) · [Unitree MuJoCo](https://github.com/unitreerobotics/unitree_mujoco)

**Ubuntu 시뮬레이션 PC · 새로 설치한 데스크톱에서 NVIDIA 드라이버가 없을 때만**

```bash
sudo apt-get install -y ubuntu-drivers-common
ubuntu-drivers list
sudo ubuntu-drivers install
```

작업을 저장하고 시뮬레이션 PC를 재부팅한 뒤 위의 `nvidia-smi`로 RTX 3080과 드라이버가 표시되는지 확인한다. 이미 정상 동작하는 NVIDIA 드라이버는 그대로 사용한다. [Ubuntu 공식 그래픽 드라이버 설치](https://documentation.ubuntu.com/server/how-to/graphics/install-nvidia-drivers/)

## 2. 키보드로 걷고 관절 로그 보기

**Ubuntu 시뮬레이션 PC · 터미널 1 · 저장소 루트**

```bash
python simulation/teleop/walk.py --smoke
python simulation/teleop/walk.py --run-dir simulation/runs/keyboard-01
```

첫 명령의 `"passed": true`와 전진·후진 구간의 변위를 확인한다. 다음 명령으로 MuJoCo 창이 열리면 **키 입력은 실행한 터미널에서** 한다. `i` 전진, `,` 후진, `j/l` 회전, `k` 또는 Space 정지, Ctrl+C 정지 명령 후 종료다. 이동 키를 놓으면 마지막 입력 후 1초에 목표 속도가 0이 된다. 다음 실험에는 `keyboard-02`처럼 새 기록 이름을 쓴다.

**Ubuntu 시뮬레이션 PC · 터미널 2 · 저장소 루트**

```bash
source simulation/.venv/bin/activate
PYTHONPATH=src python -m simulation.monitoring --run-dir simulation/runs/keyboard-01
```

브라우저에서 <http://127.0.0.1:8765/>를 열어 걸을 때 관절 상태가 변하는지 확인한다. 터미널로 보려면 같은 명령에 `--tty`, 종료한 기록을 슬라이더로 보려면 `--replay`를 붙인다. 모델이 제공하는 관측값은 관절 각도·속도·구동 토크다. **온도·배터리·전압은 미제공**으로 표시한다. 열 경보나 온도 추이를 확인하려면 [실제 G1 로그 재생 절차](monitoring/README.md)를 사용한다. 실기체 FSM 501·802와 제조사 고수준 서비스의 검증 기록은 [실기체 보행 가이드](../docs/teleop-802-501-comparison.md)에 있다.

## 3. 깊이 영상으로 계단 치수와 언덕 기울기 확인

**Ubuntu 시뮬레이션 PC · 저장소 루트**

```bash
MUJOCO_GL=egl python simulation/mujoco/terrain_depth.py --terrain stairs --run stairs-01
MUJOCO_GL=egl python simulation/mujoco/terrain_depth.py --terrain ramp --run ramp-01
xdg-open simulation/runs/stairs-01/depth/depth_preview.png
```

두 명령 모두 깊이에서 측정한 값과 장면에 설정한 정답을 출력한다. 각 기록에 원본 깊이 배열과 카메라 보정값, RGB 영상, `comparison.json`을 보관한다. 아래는 같은 명령으로 만든 고정 자세의 가상 머리 카메라 영상이다. 오른쪽에서 밝을수록 가깝고 검정은 유효 거리 범위 밖이다. 손도 실제 렌더링에 들어온다. 실물 D435i의 장착 오차, 스테레오 노이즈, 반사·가림에 따른 결측은 별도로 실측해야 한다.

![MuJoCo에서 촬영한 계단 및 언덕의 RGB와 광축 깊이 영상](docs/head-depth.png)

## 4. 논문 가중치로 계단·언덕 걸어보기

**Ubuntu 시뮬레이션 PC · 저장소 루트**

```bash
python simulation/policy/prepare.py
python simulation/policy/rollout.py --terrain stairs --speed 0.5 --output simulation/runs/policy-stairs-01
python simulation/policy/rollout.py --terrain ramp --speed 0.5 --output simulation/runs/policy-ramp-01
```

시각적으로 보려면 해당 명령에 `--viewer`를 붙이고 새 출력 이름을 사용한다. Google Drive가 자동 다운로드를 막으면 [저자 공개 ZIP](https://drive.google.com/file/d/10tQylYHdKLVDVnmVHrygLB70neHnPdoF/view)을 내려받아 `python simulation/policy/prepare.py --archive "$HOME/Downloads/파일명.zip"`을 실행한다. 설치기가 SHA-256을 검사한다. 출력 디렉터리의 `trajectory.csv`에 시간별 위치와 발 접촉, `result.json`에 상단 도달·낙상·시간 종료 여부가 기록된다. 계단에 접근할 때 정책에 입력된 깊이 8장은 `depth_approach.png`, 마지막 보행 판단에 사용한 8장은 `depth_last8.png`로 볼 수 있다. 같은 이름의 NPZ에는 원래 텐서가 들어 있다.

논문은 순정 머리 D435i로 촬영한 480×270 깊이를 64×36으로 줄이고 32×18로 잘라 정책에 넣었다. 여기서도 정책은 보행 중 촬영한 깊이 이력을 받아 관절 목표를 출력한다. 3단계에서 계산한 계단 높이는 정책에 입력되지 않는다. 4단계는 저자의 공개 ONNX를 Unitree MJCF에 연결한 실험이고, 저자가 직접 제공하는 MuJoCo 장면·체크포인트로 비교하는 경로도 있다. [논문 부록의 카메라·제어 사양](https://arxiv.org/html/2601.07718v2) · [이 저장소의 전처리·정책 차이](policy/README.md) · [저자 공식 InstinctMJ 실행](policy/instinctmj-ko.md)

아래는 15 cm 계단에 접근한 시뮬레이션 시각 2.38초에 인코더에 들어간 8장이다. 왼쪽 위가 가장 오래된 영상, 오른쪽 아래가 최신 영상이다. 여기서는 정책의 정규화 규칙에 따라 밝을수록 멀다.

![계단 접근 때 움직이는 머리 카메라에서 가져온 정책 입력 8장](docs/stair-policy-input.png)

## 이 버전에서 확인한 결과

Debian 13 x86_64, CPython 3.10, MuJoCo 3.3.7, Mesa·CPU 추론으로 실행했다. Xvfb에서 실제 MuJoCo 창을 열고 터미널 입력의 전진·후진, 입력 만료, Ctrl+C 정상 종료를 확인했다. Chromium에서도 관절 12행이 표시되고 기록 슬라이더가 1번에서 140번 샘플로 이동하는 것을 확인했다. 사용자 Ubuntu 22.04·RTX 3080에서의 화면과 프레임률은 현장 확인 항목이다.

| 실험 | 결과 |
| --- | --- |
| Unitree 평지 보행 | 목표 전진 4초에 +1.089 m, 후진 4초에 −0.980 m. 14초 동안 하체 12관절 상태 140개 시점 기록 |
| 계단 치수 | 설계 단높이 15 cm, 디딤 깊이 35 cm. 깊이 영상에서 단높이 15.00 cm, 수평 단 간격 34.77 cm. 단높이 차이 2개와 수평 간격 1개를 관측 |
| 경사각 | 설계 12°. 보이는 약 1.43 m 구간에서 11.95° 측정 |
| 공개 Stair ONNX · 0.5 m/s · 경사로 | 시뮬레이션 시간 5.66초에 상단 도달. 양발의 상단 접촉 확인 |
| 같은 정책·속도 · 15 cm × 4단 계단 | 3.28초에 낙상, 최대 전진 1.337 m, 상단 접촉 없음. 속도만 0.65 m/s로 바꾼 경우도 3.02초에 낙상 |

## 실행 문제

| 증상 | 확인할 항목 |
| --- | --- |
| 창이 열리지 않음 | Ubuntu 그래픽 데스크톱 터미널에서 실행하고 `echo "$DISPLAY"`를 확인한다. SSH 세션에서는 `--smoke`와 창 없는 정책 실험부터 실행한다. |
| 깊이 렌더링에서 EGL 초기화 오류 | `nvidia-smi`와 시스템 EGL 설치를 확인한다. 위 설치 명령의 Mesa 패키지를 갖춘 뒤 해당 측정 명령의 `MUJOCO_GL=egl`을 `MUJOCO_GL=osmesa`로 바꿔 소프트웨어 렌더링을 시험한다. |
| 기존 기록 경로 오류 | 명령의 `--run`, `--run-dir` 또는 `--output`에 새 이름을 준다. 이전 실험의 기록은 보존된다. |
| GUI는 뜨는데 키 입력에 반응하지 않음 | 보행 창 옆의 실행 터미널을 클릭하고 `i`를 누른다. 웹 모니터와 뷰어는 표시용이다. |
