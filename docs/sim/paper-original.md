<!-- Author: Codex (IIC) -->
# Hiking in the Wild · 저자 배포물로 실행하기

논문 프로젝트 페이지는 **Isaac 기반 InstinctLab** 코드와 **G1용 ONNX 가중치**를 공개한다. 저자가 따로 공개한 **MuJoCo용 InstinctMJ**는 전용 PyTorch 체크포인트를 사용한다. 두 환경의 관절 순서가 달라 저자도 가중치를 구분하도록 안내한다. [논문 프로젝트·코드·데이터](https://project-instinct.github.io/hiking-in-the-wild/) · [InstinctMJ의 체크포인트 호환성 안내](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/README.md#attention)

| 확인하려는 것 | 사용한 코드와 모델 | 결과를 볼 곳 |
| --- | --- | --- |
| 논문 페이지에서 받은 계단 정책으로 연구실 G1 시뮬레이션을 구동하면 어떻게 되는가 | InstinctLab 원본 `onnxer.py` + `parkour_onboard_preview_stair`의 `0-depth_encoder.onnx`, `actor.onnx` | 5 cm 4단을 5.10초에 올랐다. 255회 × 29축에서 연구실 추론 경로와 원본 행동 출력의 최대 절대차는 0이었다. [이번 실행 JSON](../experiments/2026-12-07-paper-original/onnx-check.json) |
| 저자가 제공한 MuJoCo 환경에서 정책을 재생하면 어떻게 되는가 | InstinctMJ의 `Instinct-Parkour-Target-Amp-G1-Play-v0` + 저자가 해당 환경용으로 공개한 `model_57000.pt` | 체크포인트를 불러와 첫 행동을 계산했다. 왼쪽 무릎의 지연된 목표각 변화가 연구실 한계를 넘어 0.000초에 중단됐다. [명령·초기 상태·환경 기록](../experiments/2026-12-07-paper-original/native-play.json) |
| 연구실 G1 EDU 관절·센서 한계 안에서 지정한 계단을 올랐는가 | 연구실 MuJoCo 실행기 `g1 stairs run` + 논문의 Stair ONNX | 5 cm 4단 5.10초 상단 도달, 나머지 17개 조건은 관절 한계에서 정지. [계단 높이별 결과·접촉 시각·그림](../experiments/2026-12-07-stair-policy/README.md) |
| 연구실의 실제 G1에서 무엇을 할 수 있는가 | PC2의 `g1 teleop`으로 내장 보행기를 조종하고 D435i 영상과 관절 상태를 수집한다. | 실제 PC2에 이 연구 정책을 배포한 계단 시험은 아직 없다. [실기체 조작 순서](../real/README.md) |

## 저자 MuJoCo 프로그램 재생

저자의 재생 명령은 `instinct-play`다. 이 PC에서는 저장소에서 사용하던 저자 리비전 `6edbc19`를 고정했다. Play는 여러 지형이 섞인 4×10 격자를 생성한다. 지형 생성과 시작 위치는 원본 코드를 사용하므로, 재생 시간만으로 특정 계단의 완주를 판정할 수 없다. [저자 실행 안내](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/README.md#quick-start) · [원본 재생 코드](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/src/instinct_mj/scripts/instinct_rl/play.py) · [저자 체크포인트·참조 동작 폴더](https://drive.google.com/drive/folders/1B2AP5MEC5hDF7w5ws9oIiRKStL_gRxhE)

**Ubuntu 시뮬레이션 PC · 저장소 루트 / 최초 1회**. NVIDIA GPU가 있는 개발 PC에서 실행한다. 체크포인트·설정·참조 동작 5개의 해시를 검증한다. Docker 이미지는 저자의 소스 리비전과 의존성 잠금 파일을 사용한다. 데이터는 저자 코드가 찾는 경로에 연결한다. 이번 실행 환경은 RTX 3080 12 GB, Python 3.11.18, MuJoCo·MuJoCo Warp 3.11.0, mjlab 1.6.0, PyTorch 2.10.0이다. [시뮬레이션 환경표](README.md#sim-versions)

```bash
python3 simulation/policy/upstream/fetch.py runs/instinctmj-author/assets/parkour
docker build -t g1-jsj:instinctmj-6edbc19 simulation/policy/upstream
```

**같은 Ubuntu 터미널 · 저자 체크포인트로 재생**. 원본 Play의 환경 하나를 최대 300 제어 스텝(6초) 동안 실행한다. 매 5 ms 물리 스텝 직전에 별도 관측기가 29축의 목표각·변화율·목표 각속도와 토크를 검사한다. 물리 스텝 전후에는 계산된 관절각·각속도·구동 토크도 검사한다. 한계를 처음 벗어난 명령이나 상태에서 실행을 끝내고 마지막 허용 상태와 거부 사유를 저장한다. 저자의 정책 출력·물리 설정은 그대로 사용한다. 이미지와 모델은 재사용하고 임시 컨테이너는 실행이 끝나면 제거된다.

```bash
./simulation/policy/upstream/play.sh
```

매번 터미널에 `Recording` 경로가 출력된다. 그 폴더의 `joints.json`에서 `accepted_physics_steps`와 `result`를 확인한다. `stopped_at_joint_limit`이면 관절 한계로 정지한 것이며 셸 종료 코드는 3이다. 관측기는 물리 스텝 안쪽의 연속시간 상태, 모터 발열, 배터리, 계단 정상 도달 여부까지 판정하지 않는다. [실행 명령](../../simulation/policy/upstream/play.sh) · [물리 스텝 관측기](../../simulation/policy/upstream/audit_play.py) · [사용한 29축 한계 스냅샷](../experiments/2026-12-07-paper-original/edu29-limits.json)

**12월 7일에 실제로 실행한 명령**은 아래와 같다. 같은 재생에서 초기 장면 PNG도 기록한다.

```bash
./simulation/policy/upstream/play.sh --video True --video-dir /output --video-length 300
```

원본 환경에서 저자의 체크포인트를 읽어 첫 행동을 계산했다. 시작 위치는 4×10 지형 격자의 (0, 0), 요철 지면 `perlin_rough`였다. 초기 왼쪽 무릎 각도는 **0.669 rad**, 지연 버퍼에서 구동기로 나갈 목표는 **0.000 rad**였다. 목표각 변화량 **−0.669 rad**가 연구실 기준인 제어 주기당 **±0.400 rad**(20 rad/s × 0.020 s)를 넘었다. 화면 기록을 켠 실행과 기본 명령으로 다시 실행한 경우 모두 첫 5 ms 물리 스텝 전에 정지했다. 둘 다 수락한 스텝은 **0회**였고 계단 등반을 평가할 수 없었다. [화면 기록을 켠 실행 JSON](../experiments/2026-12-07-paper-original/native-play.json) · [기본 명령으로 반복한 실행 JSON](../experiments/2026-12-07-paper-original/native-headless.json) · [무릎 속도 상한 출처](hardware-limits.md)

아래는 첫 물리 스텝 전에 저장한 저자 환경의 외부 카메라 화면이다. 정책이 받은 깊이 8장은 [연구실 5 cm 계단 실험의 입력 기록](../experiments/2026-12-07-stair-policy/README.md#카메라에서-확인한-값)에서 따로 볼 수 있다.

![저자 MuJoCo 초기 지형 격자의 외부 시점](../experiments/2026-12-07-paper-original/initial.png)

## 중력·노이즈·지연이 적용되는 위치

아래 수치는 **저자의 InstinctMJ 재생 과제** 기준이다. 물리 중력, 센서 관측, 관절 명령은 서로 다른 단계에서 계산한다.

| 항목 | 원본 재생의 동작 |
| --- | --- |
| 물리 중력 | 월드 좌표의 가속도 `(0, 0, −9.81) m/s²`. 물리 스텝은 5 ms, 정책 주기는 20 ms다. [중력 적용 코드](https://github.com/mujocolab/mjlab/blob/0fb8a681136be94ffc636a3dd423cabb97d91f10/src/mjlab/sim/sim.py#L119-L136) · [스텝 설정](https://github.com/mujocolab/mjlab/blob/0fb8a681136be94ffc636a3dd423cabb97d91f10/src/mjlab/tasks/tracking/tracking_env_cfg.py#L302-L312) |
| 몸·관절 관측 노이즈 | 정책에 줄 몸통 각속도에 ±0.2 rad/s, 몸통 좌표의 중력 방향 성분에 ±0.05, 관절각에 ±0.01 rad, 관절속도에 ±0.5 rad/s의 균등 노이즈를 적용한다. 중력 **방향 관측**이 흔들려도 물리 중력은 그대로다. [관측 항목·범위](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py#L424-L485) |
| 깊이 영상 | 몸통의 64×36 광선으로 0.1~2.5 m 범위를 관측한다. 하단 중앙 32×18을 잘라 3×3 가우시안 흐림(σ=1)과 정규화를 적용한다. 이 흐림은 주변 화소를 평균하는 필터다. [카메라·전처리](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py#L333-L374) |
| 카메라 지연 | 제어 5주기 간격으로 깊이 8장을 읽는다. 리셋할 때 영상 지연 범위 `(0, 1)`에서 실수 오프셋을 뽑고 과거 버퍼의 정수 인덱스로 변환한다. 이 구현은 보통 한 프레임 이전 영상을 선택한다. 실제 G1의 노출 시각부터 USB·ROS 수신까지 걸리는 시간은 별도로 측정해야 한다. [영상 이력·인덱스 계산](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/src/instinct_mj/envs/mdp/observations/exteroception.py#L168-L215) |
| 모터 명령 지연 | 에피소드마다 액추에이터 그룹별로 0·1·2 물리 스텝을 뽑는다. 이 설정에서 명령이 적용되기까지 0·5·10 ms의 차이가 생길 수 있다. [지연 모델](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/src/instinct_mj/assets/unitree_g1.py#L349-L440) |
| 마찰·시작 자세 | 학습에서 사용한 발 마찰 무작위화는 Play에서 꺼지고, 초기 관절 위치·속도의 무작위 오프셋은 0이다. 정책의 몸·관절 관측 노이즈는 켜져 있다. [Play 설정](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py#L942-L965) |

논문은 거리 의존 깊이 노이즈, 스테레오 오차와 지연을 사용하는 학습 방법을 설명한다. 저자는 공개 학습 설정에서 일부 노이즈·무작위화 항목을 생략했고 배포한 계단 정책은 계단에서 추가 학습했다고 설명했다. 실물 실험의 D435i는 480×270, 60 Hz로 비동기 촬영했고 정책은 50 Hz로 실행했다. 위 표는 다운로드한 MuJoCo판에서 실제로 적용하는 공개 설정을 보여준다. [논문 §3.2](https://arxiv.org/html/2601.07718v2#S3.SS2) · [논문 부록의 실물 센서·정책 주기](https://arxiv.org/html/2601.07718v2#A2) · [저자의 공개 범위 설명](https://github.com/project-instinct/InstinctLab/issues/26#issuecomment-3809805289)

**연구실 기체에 적용할 때의 한계.** 저자 MuJoCo 모델은 무릎 토크에 139 N·m를 설정한다. 연구실의 G1 EDU 시험은 120 N·m로 제한하고 2 ms마다 관절각·각속도·토크를 검사한다. 원본 프로그램 재생만으로 연구실 기체의 하드웨어 한계·열·배터리·실제 계단 보행을 검증할 수 없다. [저자 액추에이터 설정](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/src/instinct_mj/assets/unitree_g1.py#L371-L380) · [G1 EDU 29축 한계](hardware-limits.md) · [연구실 센서 한계](sensor-limits.md)

## 논문 원본 ONNX로 연구실의 5 cm 계단 오르기

논문의 ZIP에는 Stair·Stand 각각의 ONNX 두 개와 설정, 참조 모션이 있다. 위에서 쓰는 InstinctMJ 전용 체크포인트는 다른 배포 폴더에 있다. 논문의 Isaac 재생 스크립트에서 문서화한 `--load_run` 절차는 먼저 학습 체크포인트를 읽는다. 아래 명령은 **연구실 MuJoCo**에서 센서 관측을 만들고, 저자의 ONNX 추론 함수가 낸 행동으로 해당 시뮬레이션의 G1을 움직인다. [논문 ZIP](https://drive.google.com/file/d/10tQylYHdKLVDVnmVHrygLB70neHnPdoF/view) · [Isaac 재생 코드](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/source/instinctlab/instinctlab/tasks/parkour/scripts/play.py#L150-L180)

**Ubuntu 시뮬레이션 PC · 저장소 루트**에서 기존 `jsj-g1-mujoco-official` 컨테이너와 [계단 가중치](README.md#install)를 준비한 뒤 실행한다.

```bash
mkdir -p runs/instinctlab-original
curl -fL https://raw.githubusercontent.com/project-instinct/InstinctLab/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/source/instinctlab/instinctlab/tasks/parkour/scripts/onnxer.py -o runs/instinctlab-original/onnxer.py
docker exec jsj-g1-mujoco-official python /workspace/simulation/policy/upstream/check_paper_onnx.py /workspace/runs/instinctlab-original/onnxer.py
```

검증기는 원본 로더와 가중치의 SHA-256을 확인하고, 같은 관측을 받은 두 경로의 행동을 관절 목표로 변환하기 전에 비교한다. 원본 출력을 받은 연구실 제어기는 5.10초 동안 **축별 목표각 93회, 목표각 변화율 10회**를 제한했다. 각 2 ms 스텝에서 실제 시뮬레이션 관절각·각속도·토크는 한계 이내였다. 양발의 단별 첫 접촉 시각, 상단 도달 시각, 몸통 끝 위치까지 기존 기록과 일치했다. [이번 실행의 제한 횟수·접촉·판정](../experiments/2026-12-07-paper-original/onnx-check.json) · [실행 코드](../../simulation/policy/upstream/check_paper_onnx.py) · [깊이 입력·발 접촉 화면](../experiments/2026-12-07-stair-policy/README.md)
