<!-- Author: Codex (IIC) -->
# 후속 Isaac Lab 계단 상승 학습 설계안

**상태는 PROPOSED다.** 이번 연구에서 실행한 범위는 고정된 공개 정책의 추론과 SIM 검증이다. 사용자가 GATE A 결과를 검토하고 승인한 뒤 별도 과제로 A6000 서버의 SSH·Docker 환경을 준비한다.

12월 10일에는 이 설계를 바탕으로 중간 높이 실험·접촉 분석·보상 재생·PyTorch 이식과 export를 무학습으로 시험했다. 파일럿의 실제 검증 범위와 새 수치 제안은 후속 보고서에 있다. [후속 실험](../2026-12-10-stair-rl-prep/README.md) · [파일럿 설계안](../2026-12-10-stair-rl-prep/pilot-design.md)

## 어떤 실패를 개선할 것인가

M0는 5 cm 기준 3/3, 나머지 17조건 0/51이었다. 좌우 출발 위치만 바꾼 M1은 5 cm 9/10, 7.5~15 cm에서 각 0/10이다. M2의 5 cm·4단에서는 going 0.25/0.30/0.35 m에서 2/5, 3/5, 4/5였다. 15 cm는 단수·going을 바꾸어도 0/25였다. M5의 9 cm holdout는 두 접근 거리에서 모두 0/3이었다. 최초 위반에는 허리 pitch·고관절 roll·발목 각도와 무릎 각속도가 포함됐다. 실패 전 foot clearance, 모서리/수직면 접촉, 목표·토크 clip과 guard 여유를 훈련 환경의 진단 지표로 옮긴다. 특정 관절의 초과 자체로 센서나 정책을 원인으로 단정할 수 없다. [조건별 결과](conditions.csv) · [실패 후보와 ID](trials.csv)

기존 상단 도달 판정은 최근 0.5 s에 양발이 각각 접촉했는지 본다. 도달 35회 중 35회 모두 해당 창에서 각 발의 실제 양(+)의 법선력을 확인했다. 마지막 물리 구간에서 양발이 동시에 하중을 지탱한 사례는 정지 시험 1회였다. 별도 M4 5 cm 시험은 5.10 s 도달 후 0 지령으로 바꿔 7.28 s에 연속 1 s 정지 기준을 충족했다. 후속 학습에는 접근, 첫발, 교대 상승, 상단 도달, 정지를 별도 목표로 둔다. [하중 접촉](landing-support.csv) · [판정과 사전등록](preregistration.md)

원본 PT의 정면(+X) 계단 시작은 지연 목표가 초기 왼쪽 무릎에서 −0.669 rad 바뀌어 0스텝에서 끝났다. 시작 목표 버퍼를 reset 자세로만 채운 진단에서 5 ms 스텝 4개가 수락됐고, 다음 raw 왼쪽 발목 roll 목표 0.28514421 rad가 상한 0.2618 rad를 넘었다. 후속 환경은 reset 시 관절·PD 이전 목표·영상·전 관측 이력·지연 버퍼의 기준 시각을 고정한다. 첫 행동부터 원본 목표와 제한 후 목표를 따로 검증한다. native의 엄격한 raw 명령 거부와 LAB의 명령 clipping을 별도 지표로 관리한다. [원본 진단](native/README.md)

전체 167개 LAB 실행에서 28,964개 같은 입력을 재생하자 저자 함수와 연구실 함수의 embedding, Actor 전체 입력과 출력의 최대 절대차가 모두 0이었다. 이 결과는 학생 모듈과 export의 수치 회귀 기준이 된다. 독립 640×480 가상 카메라의 6개 정지 프레임은 디딤면 고도 20/24개를 찾았지만 단높이 0/24, going 0/18, 폭 3/24만 산출했다. 관측 부족 시 치수를 null로 유지하고 진단에서는 노출·가림·거리·표면별 검출률을 집계한다. 학생 Actor는 기존의 실제 취득 가능한 깊이·신체 채널을 사용한다. [동일 입력 비교](matrix-replay.json) · [별도 VGA 측정](front-depth.md)

## 서버와 환경 계약

- **버전 후보.** UNITREE의 고정 리비전 4960b84는 Isaac Lab 2.3.0을 제시한다. Isaac Lab v2.3.X 호환표에는 Isaac Sim 4.5/5.0/5.1이 있다. 초기 후보를 Isaac Lab v2.3.0 + Isaac Sim 5.1 계열로 두고, 승인 후 서버의 드라이버/CUDA, NVIDIA Container Toolkit, GPU·VRAM, 컨테이너 이미지 digest, PyTorch·RSL-RL 버전, 자산/코드 hash를 기록한다. 서버의 구동 가능성, 예상 병렬 환경 수, 속도, 학습 시간·예산은 UNKNOWN이다. 설정 확정 전 1개 환경에서 무학습 reset·센서·guard·내보내기 검사를 통과해야 한다. [Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/README.md) · [Isaac Lab 호환표](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/README.md#isaac-sim-version-dependency) · [공식 Docker 안내](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/docs/source/deployment/docker.rst)
- **계단 전용 환경.** 기존 Unitree 29축 velocity 예제는 5시점 신체 이력과 고정 action scale 0.25를 쓴다. 이 예제의 로봇 로딩·환경 등록·PPO runner를 참고하되, 계단용 독립 task에 아래 관측과 축별 PD를 구현한다. 실제 FSM 501, 텔레옵 및 기존 평지·경사 정책은 기존 진입점으로 유지한다. 손 제어/적재물, 하강, LiDAR·SLAM·센서 융합은 훈련 입력에서 제외한다. [공식 29축 velocity 설정](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py)

## 공개 가중치의 사용 경로

| 선택 | 구현과 검증 |
|---|---|
| 고정 Stair ONNX 교사 | 원본 ONNX와 해시를 보존한다. Isaac의 학생 방문 상태에서 같은 768차원 이력·depth history를 넣어 교사 행동을 질의한다. 별도 학생에 유한한 사전 모방 또는 PPO와 구분되는 보조 손실을 비교한다. 교사의 실패·반복 clip도 annotations로 보존하며 성공 시범으로 간주하지 않는다. |
| 학생의 파라미터 초기화 | 배포 MLP/Conv의 initializer를 읽어 동일 구조인 별도 trainable 모듈로 복사하는 방안이다. ONNX Gemm 전치·bias, NCHW, padding, ReLU/ELU, reshape, float32, 출력 순서를 확인한다. 대표 성공·실패·padding 입력에서 encoder/actor 양쪽의 최대 절대차 ≤1e−5를 만족한 경우에만 사용한다. critic, 확률정책의 분산, optimizer, AMP 판별기는 새로 정의한다. ZIP은 Stair의 optimizer 상태나 호환 훈련 체크포인트를 제공하지 않는다. encoder 고정과 해제는 같은 seed·예산에서 한 요인씩 비교한다. |
| 독립 초기화 PPO | 가중치 일치·사용 조건을 확보하지 못하거나 모방 편향을 검토할 때 같은 관측·action 계약의 별도 학생을 새로 초기화한다. 동일 rollout 예산·holdout·판정으로 전이 경로와 비교한다. |
| InstinctMJ PT | model_57000.pt에는 4-expert MoE actor/critic, 정규화, 판별기, optimizer가 있다. Stair ONNX는 단일 actor MLP다. 원본 PT 재개의 선결 조건은 해당 환경·관절 순서·정규화·학습 알고리즘·버전·optimizer 구성이 같다는 검증이다. 이번 Isaac 설계에 이 PT를 직접 resume하는 호환성은 UNKNOWN이다. 별도 oracle로 쓸 때에도 native의 0.02 s 이후 거부를 반영한다. |

각 경로의 출처·허가와 새 학생 파일명을 manifest에 남긴다. 배포 원본에는 쓰지 않는다. ONNX inference 시각의 encoder 출력 일치와 환경 간 보행 성공은 각각 수치로 검증한다. [모델·체크포인트 구조](model-audit.md) · [해시와 라이선스 조사](model-manifest.json)

## 관측·행동과 PPO

- **Actor.** 20 ms마다 torso 로컬 각속도×0.25, projected gravity, 전방 속도 지령, 기본각 대비 q, dq×0.05, 직전 raw action의 여섯 항목을 각 8시점씩 펴서 768개를 만든다. 깊이는 독립 30 Hz로 노출하고 시각이 지난 최근 프레임만 사용한다. 8×18×32의 이력에서 128개 특징을 얻어 896개 입력으로 합친다. 깊이의 5정책 tick 간격(명목 100 ms), 결측/포화, 초기 첫 샘플 padding을 LAB와 맞춘다. 계단 치수, 월드 위치, 접촉 정답은 평가/critic용 채널에 둔다. [관측 수치 계약](inference.md)
- **Critic과 보상용 접근 권한.** 학생 actor 채널에 별도 필드를 추가하지 않고 critic에는 실제 시뮬레이션 속도, 현재 발 지지/힘, 지형 geometry와 필요한 높이 단면을 허용한다. 정책 export 그래프의 입력 포트와 치환 시험으로 privileged 채널의 누출을 검사한다. 이미지에서 보이지 않은 계단을 설계 정답으로 채우지 않는다.
- **Action과 물리.** 양팔·허리 포함 29축 raw action에 축별 q_default와 scale을 적용한다. 이름·영점·허리 부호를 매핑한 뒤 20 ms당 목표 변화와 각도 범위, 2 ms당 PD·구동 토크·속도 제한 및 적분 후 후보 검사를 적용한다. 직접 토크로 구성할 때 implicit drive의 중복 PD를 막는다. 후보가 처음 위반한 시각에 terminal failure를 기록하고 에피소드를 끝낸다. 전이 버퍼에는 불허 후보를 유효 관절 상태로 넣지 않는다. 초기화 실패·기록 결함은 INVALID로 분리한다. [관절별 수치](hardware-capability.csv) · [guard](../../../simulation/mujoco/g1_hardware.py)
- **PPO rollout.** 현재 확률 정책으로 병렬 Isaac 환경에서 새 전이를 수집한다. 정책 호출 시 샘플링한 raw action, 그 분포에서의 old log probability, critic value, reward, terminated/truncated, 유효 마스크, 초기화/시드와 clip 여부를 함께 저장한다. log probability와 PPO ratio는 같은 raw action을 대상으로 계산한다. 유효 시간 제한에는 최종 상태 가치로 bootstrap하고, 낙상·안전 위반에는 실패 종료를 적용한다. GAE와 PPO update를 완료하면 다음 rollout은 갱신한 정책에서 생성한다. 기존 MuJoCo NPZ는 입력 parity·접촉/보상 설계·선택적 지도 모방에 사용한다. [저자 PPO/AMP 설정](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/source/instinctlab/instinctlab/tasks/parkour/config/g1/agents/instinct_rl_amp_cfg.py)
- **AMP 선택 실험.** 50 Hz·18,982프레임의 배포 보행 NPZ는 이름이 있는 29축 자세와 root pose를 담는다. 사용 허가를 확인한 뒤 관절 열·부호, root frame, quaternion 순서와 샘플 경계, 속도 산출을 맞춘다. 379.62 s는 첫 표본~마지막 표본 간 시간이다. 참조·정책에서 동일한 body-motion window를 구성해 판별기를 학습하고, task reward에 제한된 style 항을 더한다. AMP off/on을 같은 기준에서 비교해 모방으로 인한 무릎 과속·발 끌림·계단 성능 저하를 확인한다. 개별 가중치/모션의 사용 조건은 UNKNOWN이며 확인 전에는 AMP 없는 경로를 사용한다. [공개 참조 자료 범위](model-audit.md#amp-참조-동작)

## 보상·커리큘럼·평가

| 항목 | 설계와 검증 지표 |
|---|---|
| 진행과 발 디딤 | 정면 접근 지령 추종, 허용 영역 안에서 수평·상향 진행, 위쪽 디딤면의 발 접촉과 교대 지지를 보상한다. 한 디딤면에 발을 반복해서 대는 것으로 보상이 누적되지 않게 단·발별 첫 지지 이벤트를 기록한다. 지지 여부는 면 법선·하중·지속시간으로 평가하고 스침을 따로 집계한다. |
| 물리적 여유 | 발 수직면 충돌, 하중 중 접선 미끄러짐, 발끝 간섭, 과도한 몸통 기울기·편향, 행동 변화, 관절·토크·목표 변화율 clip, 안전 여유 감소를 비용으로 둔다. 긴 스윙이나 큰 발 들어올림 자체가 보상이 되지 않게 진행·지지·넘어짐과 함께 비교한다. 위반 hard guard는 보상과 별개로 적용한다. |
| 상단 정지 | LAB parity에는 기존 최근 양발 접촉 기준을 그대로 쓴다. 별도 지표는 실제 상단 양발 하중 지지, 낮은 몸통 수평 속도, 0 지령 이후 지속시간과 낙상·한계 초과 여부다. 목표 안정화의 초기 후보로 M4의 1.0 s/0.10 m/s를 사용하고, 시간 초과/정지 실패와 보행 중단을 따로 기록한다. |
| 난도 | 계단 전방의 짧은 평탄 접근 → 5 cm 1/2단 → 같은 높이 4단·going 변화 → 7.5 cm 이상 → 확보된 근거 범위 내 접근 거리·속도 변화. 성공률, 양발 하중, 실패 종류, clip 비율의 승급 기준을 학습 전에 등록한다. M1/M2는 상관된 짝 비교이므로 조건별 독립 seed의 결과를 보고한다. |
| 랜덤화 | 1차에는 공개 reset y 범위, 출발 자세·이력 지연을 각각 분리한다. release에서 온 범위는 민감도 시험으로 표시한다. 신발/계단 마찰쌍과 카메라 실측 장착 오차·지연 분포, 링크 결합 여유가 확보될 때까지 이들에 실물 분포를 부여하지 않는다. 실제 범위를 조사할 수 없는 항목은 UNKNOWN으로 유지한다. |
| Holdout | 기존 9 cm M5는 이미 이번 보고서에서 열람했으므로 후속 단계에서는 고정 회귀시험에 쓴다. 새 평가 전용 계단 치수·접근·시드 조합을 훈련 이전에 잠그고 모델 선택과 reward 조정에서 제외한다. height/going별 독립 반복, 성공/실패/INVALID 분모, 적절한 구간추정과 paired 결과를 기록한다. |

**GATE C 제안.** 선택한 학생의 encoder·actor 및 모든 설정을 고정하고 SHA-256을 기록한다. (1) padding, 축·부호·단위·이력·동일 텐서 추론 parity, (2) Isaac/MuJoCo에서 매 물리 스텝의 안전 종료·실제 지지·정지 시험, (3) holdout에서 사전 합의한 조건별 성공률·여유·stop/stability, (4) SIM에서 기존 보행기의 접근→계단 제어권 단일 인계→상단 안정화와 반환, 실패 시 정지 및 중복 명령 없음까지 검증한다. 실물에서 추론 가능한 입력으로 전환 조건을 구성한다. 정답 지형 ID는 평가에만 쓴다. 합격 수치와 후속 단계 승인은 사용자에게 있으며, UNKNOWN인 핵심 물리 한계가 남으면 실기체 적용은 보류한다. A6000 SSH 접속, 컨테이너 설치, 학습·실기체 제어는 이번 단계에서 실행하지 않았다.
