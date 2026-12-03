<!-- Author: Codex (IIC) -->
# Sim · MuJoCo에서 G1 개발하기

## 이 PC에서 MuJoCo 열기

**Ubuntu 데스크톱 터미널**에서 작업 컨테이너에 접속한다. 이 PC의 시뮬레이션에는 `jsj-g1-mujoco-official` 하나를 사용한다. 멈춰 있으면 먼저 `docker start jsj-g1-mujoco-official`을 실행한다.

```bash
docker exec -it jsj-g1-mujoco-official bash
```

**MuJoCo 자체를 빈 창으로 열려면** 컨테이너 셸에서 다음 명령을 실행한다. 창을 닫으면 같은 셸로 돌아온다.

```bash
python -m mujoco.viewer
```

**G1을 띄우고 시작하려면** 같은 셸에서 다음 명령을 실행한다. 이 PC에는 편집용 장면이 준비돼 있다. 새 PC에서는 먼저 [개발 폴더 준비](development.md#prepare)를 진행한다.

```bash
cd /workspace/runs/g1-dev
python -m mujoco.viewer --mjcf=resources/robots/g1_description/scene.xml
```

이 창에서는 보행 제어기가 없어 물리가 진행되면 G1이 넘어질 수 있다. 처음 자세를 살펴보려면 `Space`로 멈춘 뒤 `Backspace`로 초기화한다. 다른 장면도 같은 명령의 `--mjcf=` 뒤에 컨테이너에서 보이는 XML 경로를 넣어 열 수 있다. [MuJoCo 공식 뷰어](https://mujoco.readthedocs.io/en/3.2.3/python.html#standalone-app)

<a id="viewer-controls"></a>

## G1 장면에서 뷰어 조작하기

| 하고 싶은 일 | 뷰어에서 할 일 |
| --- | --- |
| 로봇 둘러보기 · 확대 | 마우스 왼쪽 버튼을 누르고 드래그해 시점을 돌린다. 휠로 확대·축소한다. |
| 시점 이동 · 로봇에 중심 맞추기 | 오른쪽 드래그로 시점을 이동한다. 몸통을 오른쪽 더블클릭하면 그 지점이 화면 중심이 된다. |
| 물리 일시정지 · 한 스텝씩 진행 | `Space`로 정지·재개한다. 정지 중 `→`를 누르면 한 스텝 진행한다. |
| 관절 자세 직접 바꿔 보기 | 정지 중 오른쪽 **Joint** 패널을 열고 무릎 등 관절 슬라이더를 움직인다. 오른쪽 패널은 `Shift+Tab`으로 표시한다. |
| 처음 자세로 되돌리기 | `Backspace` 또는 **Simulation → Reset**. 현재 모델의 물리 상태가 초기화된다. |
| 편집한 XML 다시 읽기 | 파일을 저장하고 `Ctrl+L` 또는 **Simulation → Reload**. 새 장면을 초기 상태로 연다. |
| 전체 단축키 보기 | `F1`로 도움말을 열고 닫는다. |

위 조작은 `python -m mujoco.viewer`로 연 독립 뷰어 기준이다. [MuJoCo 3.2.3 조작표](https://github.com/google-deepmind/mujoco/blob/3.2.3/simulate/simulate.cc#L130-L177) · [Reset·Reload 키](https://github.com/google-deepmind/mujoco/blob/3.2.3/simulate/simulate.h#L289-L295)

## 개발한 내용 적용하기

Ubuntu의 편집기에서 `~/g1-edu-loco-sim/runs/g1-dev`를 연다. 컨테이너에서는 같은 파일이 `/workspace/runs/g1-dev`에 보인다.

- **장면·로봇 XML**을 수정하면 저장 후 독립 뷰어에서 `Ctrl+L`을 누른다.
- **보행 설정(YAML)이나 Python 제어 코드**를 수정하면 저장하고 실행 중인 제어 프로그램의 창을 닫은 뒤, 같은 컨테이너 셸에서 작업 복사본을 다시 실행한다. 새 Python 파일도 이 공유 폴더에서 바로 실행할 수 있다. [파일별 실행 명령과 예제](development.md#apply-changes)

**Unitree 공식 보행과 비교할 때**는 컨테이너 셸에서 `g1-play`를 실행한다. 공식 원본 정책과 설정으로 평지에서 전진 목표 0.5 m/s를 60초간 적용한다. [공식 예제와 영상](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/README.md#3-sim2sim-mujoco)

<a id="sim-versions"></a>

## 시뮬레이터 버전과 실행 환경

2026년 12월 3일 연구실 PC의 호스트와 실행 중인 컨테이너에서 확인했다. [버전 재확인 명령](reference.md#version-check) · [Dockerfile](../../simulation/mujoco/official/Dockerfile)

| 항목 | 확인한 버전·구성 |
| --- | --- |
| 시뮬레이터 엔진 | **MuJoCo 3.2.3**. 로드된 물리 엔진과 Python 패키지 모두 `3.2.3` |
| 설치된 예제 | Unitree RL Gym [`276801e46c5d`](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b), G1 설정 `g1.yaml`, 가중치 `motion.pt` |
| 컨테이너 | 이미지 `g1-jsj:unitree-rl-mujoco`, Ubuntu 20.04.6 LTS x86-64, Python 3.8.10 |
| 추론·수치 계산 | PyTorch `2.3.1+cu121` (CUDA 12.1 빌드), NumPy 1.20.0, PyYAML 6.0.2 |
| 호스트 | Ubuntu 22.04.5 LTS x86-64, Docker Engine 29.1.3 |
| 그래픽과 연산 | X11·OpenGL, GeForce RTX 3080, NVIDIA 드라이버 595.99.02. 공식 예제는 CPU에서 물리·정책을 계산하고 GPU로 화면을 그린다. |

## 새 PC에 설치

Git과 Docker Engine이 설치된 x86-64 Ubuntu 데스크톱에서 처음 한 번 실행한다. 그래픽 세션은 X11 또는 XWayland를 사용한다. [Docker Engine 설치](https://docs.docker.com/engine/install/ubuntu/)

**Ubuntu 데스크톱 터미널**

```bash
git clone --branch jsj https://github.com/tokengeoji/g1-edu-loco.git ~/g1-edu-loco-sim
cd ~/g1-edu-loco-sim
./simulation/mujoco/official/setup-container.sh
```

설치가 끝나면 컨테이너 셸에 접속해 [개발 폴더 준비](development.md#prepare)를 진행한다.

<a id="어떤-모델과-가중치가-동작하나"></a>

[Unitree 공식 G1 모델·보행 정책·학습 구성](../locomotion-training-data.md) · [이 PC의 환경 점검과 문제 해결](reference.md) · [실기체 사용 가이드](../real/README.md)
