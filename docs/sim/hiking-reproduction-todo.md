<!-- Author: ChatGPT (IIC, 2026-12-09) -->
# Hiking in the Wild — 학습 전 SIM 검증 TODO / Agent 실행 계약

검토 기준: jsj 커밋 ac0482e83f2c6d48833bf92d028d11b842b11dcb, 2026-12-07 실험 기록. 2026-12-09 실행 증거와 12월 9~10일 후속 수집본을 아래에 연결했다. 완료 표시는 검증한 범위에 적용한다.

## 0. 연구 목적과 절대 규칙

기존 공개 정책 재현(A0~A6)의 측정 대상은 계단 상승이다. 후속 학습은 사용자 요청에 따라 G1 EDU 29축, 기본 D435i와 신체 상태로 정면 상승·하강을 함께 수행하는 보행을 목표로 한다. 단일 정책과 방향별 전문 정책·전환기 구성을 같은 조건에서 비교한다. 정면 진행, 좌우 교대 보행, 팔·허리 사용, 손 제어 제외. MID360/LiDAR, SLAM, 센서 융합, 독립 평지·경사 재학습은 범위 밖이다.

- [AGENTS.md](../../AGENTS.md)를 우선 준수한다. 현 단계는 **SIM 전용**이다. PC2 SSH/ROS/DDS 접속, 실제 로봇 센서 신규 수집, 모터 제어, 펌웨어·호스트 변경 금지. 기존 실측 기록은 읽기만 한다. 자체 계단 정책의 Isaac Lab → MuJoCo Sim-to-Sim 합격 및 사용자 승인 후에만 REAL 단계를 별도로 시작한다.
- 기존 FSM 501 텔레옵, 실기체 운영 환경, 모니터링, 기존 실험 및 공개 가중치는 보존한다. 기존 개발 PC MuJoCo 컨테이너와 저자 원본 InstinctMJ 환경을 분리한다. 타인의 이미지·컨테이너·파일에 손대지 않는다. `dev` 브랜치만 작업한다. main 직접 반영 금지.
- **실제 기체에서 구현 가능한 조건만 연구용 SIM 성공으로 인정한다.** [관절별 하드웨어 한계](hardware-limits.md) 및 Unitree 공식 모델/제품 문서, 기존 실제 기체 확인 기록을 근거로 29축 각도·각속도·토크·행동 변화율·제어 주기·관절 방향·질량·관성·발 형상·충돌·센서 장착을 검증한다. 목표 명령과 물리 스텝의 결과를 모두 검사하고 초과 후보 상태는 폐기한다. 원본보다 제한 확대, 모터 출력 임의 증대, 충돌 제거, 보행 보조/외력/가상 지지, 순간이동, 실제 없는 센서·액추에이터·정답 입력 금지. 정책 동작 중 리셋이나 수동 관절 조작으로 성공시키지 않는다.
- 관절별 제한만으로 기체의 실제 가능성이 입증되지는 않는다. 병렬 링크(발목·허리)의 결합 가동 범위, 토크-속도 곡선, 연속/순간 토크, 전류·열·전압, 기계적 간섭, 센서 지연·가림·노이즈, 실제 추론 시간도 고려한다. 기존 자료에서 확인되지 않은 안전 핵심 조건은 UNKNOWN으로 표시하고, 근거 있는 보수적 한도가 없으면 해당 시험은 BLOCKED 또는 진단 전용으로 분류한다. SIM 통과는 실제 기체 안전 보증이 아니다. 상충하는 공식 자료는 적용 근거와 보수적인 선택을 명시한다. 예: 연구실 무릎 120 N·m 제한과 저자 모델 139 N·m 차이; 저자 설정을 그대로 사용해 한계를 완화하지 않는다.
- Actor에 실기체에서 취득 불가능한 시뮬레이터 정답(계단 치수·미래 접촉·월드 정답 위치·완벽한 높이 지도 등)을 주지 않는다. Height Map/계단 치수·접촉 정답은 별도 분석·평가용이며, 후속 학습의 Critic/Reward 사용 여부를 별도 기록한다. 가상 센서 데이터는 SIM 데이터라고 표시한다.
- 값마다 PAPER(논문), RELEASE(저자 배포), LAB(기존 구현·기록), PROPOSED(새 시험 설계), UNKNOWN(미확인)으로 구분. 아래 제안된 반복 수나 계단 치수는 시험 설계일 뿐 제조사 사양·실측값이 아니다. 알 수 없는 값을 임의로 넣지 않는다. 진단 패치는 원본과 분리하고 diff·근거·시험을 보존한다.
- **이번 Agent의 종료 범위는 GATE A까지**. 새 가중치 학습/서버 설치/강화학습 실행/실기체 작업은 하지 않는다. 실패한 시험을 삭제하거나 성공으로 바꾸지 않는다.

## 1. TODO — 현재 확인된 증거

- [x] FSM 501 실기체 전후진·정지 성공 기록 확보 ([12/7 기록](../teleop-802-501-comparison.md)). 802는 사용하지 않음.
- [x] MuJoCo 3.2.3 G1 29축, D435i 기하학적 모델, 하드웨어 제한 검사 구현.
- [x] Stair ONNX actor/encoder/env.yaml 확보 및 SHA-256 확인 코드.
- [x] 5 cm × 4단, going 0.35 m, width 1.30 m, 접근 0.85 m, vx 0.50 m/s에서 5.10 s 상단 도달.
- [x] 저자 ONNX 로더와 연구실 추론 비교: 255개 관측 × 29개 행동, 최대 절대차 0, 허용오차 1e-5. 한 궤적의 비교임.
- [x] 18개 계단 조건: 1개 성공, 17개 관절각/각속도 한계 정지. 15 cm에서 속도·접근 거리 변화 포함. 반복 성공률 아님.
- [x] 저자 InstinctMJ Play의 PT 로드 및 첫 행동 계산. 첫 물리 스텝 전 정지(accepted_physics_steps=0, perlin_rough에서 시작). 원본 계단 재현 성공 아님.
- [x] 가상 카메라에서 15/30/45/60 cm 수평면 관측, 계단 경계·치수 미확인. 일부 Depth 이력 및 10 Hz 상태 기록.
- [x] A0. [모델 파일 감사](../experiments/2026-12-09-hiking-reproduction/model-audit.md), [환경 비교](../experiments/2026-12-09-hiking-reproduction/paper-vs-lab.md), [29축·기체 제약표](../experiments/2026-12-09-hiking-reproduction/hardware-capability.csv). 미확인 실기체 제약을 UNKNOWN으로 기록.
- [x] A1. [이력·축·단위·매핑 검증](../experiments/2026-12-09-hiking-reproduction/inference.md), [원본 ONNX 255회 재실행](../experiments/2026-12-09-hiking-reproduction/a1-original.json).
- [x] A2. [매 노출·추론·물리 후보 기록 및 회귀시험](../experiments/2026-12-09-hiking-reproduction/recording.md). 5/15 cm 로그 on/off 비교, 0스텝·거부 후보 검증. [후속 전수 감사](../experiments/2026-12-09-hiking-data-collection/lab-audit.md)에서 167회 × 80개 NPZ 필드, 132회 거부 및 복원 확인. [전체 데이터·ZIP·재현 경로](../experiments/2026-12-09-hiking-data-collection/README.md).
- [x] A3. [18조건 3회씩 대조](../experiments/2026-12-09-hiking-reproduction/m0-comparison.csv). [사전등록한 M0~M5](../experiments/2026-12-09-hiking-reproduction/preregistration.md) 중 실행 가능 조건 167회, M3 기존 실행 42건 참조. [조건별 결과와 BLOCKED 항목](../experiments/2026-12-09-hiking-reproduction/conditions.csv).
- [ ] M4의 연구실 신발–계단 실측 마찰·카메라 장착 오차·실물 깊이 오차 분포 시험. 해당 범위는 UNKNOWN으로 세 항목 모두 BLOCKED. [기존 현장 기록별 확인 범위](../experiments/2026-12-09-hiking-data-collection/field-evidence.md).
- [ ] A4. [저자 타일에서 정면 상승 시험 수행](../experiments/2026-12-09-hiking-reproduction/native/README.md). 원본 무릎 지연 목표에서 0스텝, reset 목표 진단에서 4스텝 후 발목 roll 요청 초과. 계단 보행 재현 BLOCKED. [저자 센서·PT·물리 후보 후속 계측](../experiments/2026-12-09-hiking-data-collection/native/README.md).
- [x] A5. [167회·28,964개 입력 원본 재생](../experiments/2026-12-09-hiking-reproduction/matrix-replay.json), [640×480 별도 6프레임 측정](../experiments/2026-12-09-hiking-reproduction/front-depth.md). 후속 수집에서 [167회 전체의 독립 VGA RGB·깊이 739장](../experiments/2026-12-09-hiking-data-collection/front-coverage.csv), [28,964회 CPU 추론 시각과 출력 재검증](../experiments/2026-12-09-hiking-data-collection/front-timing-summary.json) 확보. 관측 불충분 치수는 null.
- [x] A6. [132회 제한 정지와 단일 요인 대조](../experiments/2026-12-09-hiking-reproduction/failure-analysis.md), [SIM 연구 결과 보고서](../experiments/2026-12-09-hiking-reproduction/README.md), [후속 학습 설계](../experiments/2026-12-09-hiking-reproduction/training-design.md).
- [x] 학습 준비 추가 검증. [40회 단높이 실험·접촉 원인·207회 보상 재생](../experiments/2026-12-10-stair-rl-prep/README.md), [PyTorch 이식 및 MuJoCo 폐루프](../experiments/2026-12-10-stair-rl-prep/preflight/README.md), [첫 PPO 설계](../experiments/2026-12-10-stair-rl-prep/pilot-design.md). A6000의 Isaac 무학습 환경 시험은 대기.
- [x] 5.0·5.5·6.0 cm의 기존 출발 시드에서 상단 1초 정지까지 새로 30회 기록. 도달 9·7·2회, 정지 성공 7·7·0회(각 10회). [원자료·짝 대조](../experiments/2026-12-10-stair-rl-prep/landing-hold/README.md), [물리 스텝 하중·상단 이탈](../experiments/2026-12-10-stair-rl-prep/landing-load/README.md), [237개 기록의 할인 보상 검산](../experiments/2026-12-10-stair-rl-prep/discount-audit/README.md), [파일럿 착수 전 연구 판단](../experiments/2026-12-10-stair-rl-prep/research-review.md).
- [ ] GATE A. [학습 전 결과 제출](../experiments/2026-12-09-hiking-reproduction/README.md). 제한과 UNKNOWN 항목을 포함해 사용자 검토·승인 대기.
- [x] [정면 상승·하강 공동 PPO 설계](../experiments/2026-12-10-stair-rl-prep/bidirectional-pilot.md). 방향·높이 혼합, 하강 시작 상태·센서 가시성·착지·완주 판정을 설계했다.
- [x] 단독 정면 하강 지형·순차 지지·코스 이탈·하단 정지를 구현하고 공개 정책으로 9개 단높이 × 10회 측정. 완주 29, 발목 각도 한계 54, 코스 이탈 6, 순서 미충족 1, 무효 0. [실험·CSV·원자료](../experiments/2026-12-10-stair-descent/README.md) · [첫 모서리 깊이](../experiments/2026-12-10-stair-descent/vision/README.md) · [힘 분해 재생](../experiments/2026-12-10-stair-descent/dynamics/README.md) · [20회 지연 대조](../experiments/2026-12-10-stair-descent/delay/README.md).
- [x] [하강 240회 단일요인 짝대조](../experiments/2026-12-10-stair-descent/expanded/README.md), [선행발 사건 분리·접근거리 대조](../experiments/2026-12-10-stair-rl-prep/lead-foot/README.md), [센서·관절·행동·상태 및 기록 출처 감사](../experiments/2026-12-10-stair-descent/data-integrity/README.md). 이전 카메라 경로로 생성한 기록의 검산과 광선 간 불일치 범위를 구별한다.
- [x] [현재 SIM 정책 재export와 구조 선정 설계](../experiments/2026-12-10-stair-rl-prep/policy-comparison/README.md), [양방향 보상 수치 검산](../experiments/2026-12-10-stair-rl-prep/policy-comparison/reward/README.md). 자체 학습 정책 간 성능 우승자는 미선정이다.
- [x] [카메라 가림 오류 수정 및 정면 상승·하강 짝 비교](../experiments/2026-12-10-stair-descent/optics-comparison/README.md). 교정한 센서로 기본 하강 56/90, 확장 하강 118/240 완주를 측정했다. [교정된 기록의 무결성](../experiments/2026-12-10-stair-descent/data-integrity/README.md) · [교정 후 보상 검산](../experiments/2026-12-10-stair-rl-prep/policy-comparison/reward/scalar-optics/README.md).
- [x] 중간 reset 없는 정면 상승→상부 평탄면→하강→하단 1초 정지 50회, 16회 완주·34회 실패·무효 0회. [조건별 결과·원자료·모델 재생](../experiments/2026-12-10-continuous-stairs/README.md) · [연속 코스 보상 재생](../experiments/2026-12-10-continuous-stairs/reward/README.md).
- [x] 저자 원본과 단일 reset 변경 조건의 첫 거부를 다시 계측하고, M4에 쓸 수 있는 자료를 재점검했다. A4 완주와 M4 실측은 위의 미완료 항목으로 유지한다. [독립 원본 재검증](../experiments/2026-12-10-native-recheck/README.md).
- [x] A6000 GPU 1 전용 컨테이너에서 작업 셸 진입. 사용자 실행 로그에서 PCI 주소, Unitree RL Lab 설치, USD 레이어 4개·계단 체크포인트 검증, Codex CLI 버전을 확인했다. [서버 실행 기록·명령](../../simulation/isaaclab/README.md).
- [x] A6000 GPU에서 보존된 MuJoCo 입력 재생(`RUNTIME_AND_REFERENCE_VERIFIED`)과 PhysX 29축 자산 점검(`ASSET_INVENTORIED`)을 확인했다. [점검 결과 위치](../experiments/2026-12-10-isaaclab-ppo/README.md).
- [x] Isaac Lab 양방향 파일럿에서 20개 환경 병렬 PPO 14회, 14,921개 전이를 수집했다. 280개 에피소드 모두 하드웨어 한계로 종료됐다. [실행 로그](../experiments/2026-12-10-isaaclab-ppo/progress.jsonl).
- [ ] B. [학습 설계](../experiments/2026-12-10-stair-rl-prep/policy-comparison/README.md)의 동일 예산·다중 시드 후보 비교와 평가. 다음 학습은 사용자 승인 후 진행한다.
- [ ] C. 자체 정책 MuJoCo Sim-to-Sim 및 전환 검증 (후속).
- [ ] GATE C. Sim-to-Sim 합격 및 사용자 승인.
- [ ] D. REAL 적용은 양방향 Sim-to-Sim 검증 및 별도 사용자 승인 이후.

기존 증거: [18조건 CSV](../experiments/2026-12-07-stair-policy/trials.csv), [결과 보고서](../experiments/2026-12-07-stair-policy/README.md), [ONNX 비교](../experiments/2026-12-07-paper-original/onnx-check.json), [원본 초기화 중단](../experiments/2026-12-07-paper-original/native-play.json), [기존 데이터 흐름](stair-data.md).

## 2. A0 — 원본과 연구실 구현 비교

원문 [Hiking in the Wild v2](https://arxiv.org/html/2601.07718v2), [프로젝트/공개 모델](https://project-instinct.github.io/hiking-in-the-wild/), [InstinctLab](https://github.com/project-instinct/InstinctLab), [InstinctMJ](https://github.com/project-instinct/InstinctMJ), [기존 원본 안내](paper-original.md)를 읽는다. 논문의 방법·부록·학습/평가/실기체 조건을 표/절 번호와 함께 확인한다. 논문 일반 정책, 추가 학습 Stair 정책, Stand 정책, 별도 InstinctMJ PT를 혼동하지 않는다.

| 비교 항목 | LAB 기록 | 확인할 내용 |
|---|---|---|
| ONNX | parkour_onboard_preview_stair, InstinctLab@de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057 | actor/encoder 실제 graph, input/output name, dtype, shape, 구조(MLP/MoE 여부), 원본 함수 |
| PT | InstinctMJ@6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb, model_57000.pt | 해당 task/관절 순서/학습 조건, Stair ONNX와 동일 모델인지 여부 |
| 학습 | 공개 ONNX ZIP에 학습 재개 PT/optimizer 없음이라는 기존 기록 | 호환 학습 체크포인트 공개 여부, AMP 참조 모션·라이선스·관절·프레임·출처 |
| 로봇 | Unitree 29축 MJCF, 연구실 제한 | root frame, 질량/관성, 링크·발 충돌, actuator, joint mapping, Kp/Kd, action scale, 토크/속도 |
| 센서 | 정책용 64×36 ray → 32×18 crop, 30 Hz | 원본 camera pose, FOV, axial/range depth, clipping, noise, delay, frame rate, 이력·결측 처리 |
| 물리 | LAB 2 ms, policy 20 ms | 저자 InstinctMJ 5 ms/20 ms, Isaac 설정, 접촉·마찰·지연·초기화 |
| 지형/평가 | LAB 4단·상단 도달+제한 준수 | 논문 학습·평가의 rise/going/width/steps/speed, 성공 정의·시간·반복수·평가 모델 |

출력: model-audit.md, paper-vs-lab.md, hardware-capability.csv. 마지막 표는 관절별/결합 제한과 센서·제어 항목에 source, limit, unit, verified_scope, status, evidence를 기록한다. SIM 모델별 SHA-256, 파일 출처, 라이선스, commit, 이미지/버전과 실행 명령을 manifest에 남긴다. 기존 prepare.py/onnx-check.json 해시와 대조한다. 공개 Unitree 평지 가중치가 내장 FSM 501과 동일하다고 추정하지 않는다.

## 3. A1 — 정확한 데이터 흐름 검증

[rollout.py](../../simulation/policy/rollout.py), [stair_depth.py](../../simulation/policy/stair_depth.py), [정책 README](../../simulation/policy/README.md), [stair-data.md](stair-data.md)를 읽고 다음 기존 LAB 계약을 실제 코드와 대조한다.

1. Depth: 저자 장착 pose, 64×36 광선의 광축 깊이 m; 두 눈 공통 가시성, 0.30~3.00 m, 1 mm 양자화, 결측 NaN. 정책용으로 결측/2.5 m 이상은 2.5 m, 위 18행/좌우 16열 crop, 3×3 Gaussian sigma=1, 2.5로 나눠 정규화. 실제 순서를 확인한다.
2. 촬영 30 Hz, 추론 50 Hz, 물리 500 Hz. 최근 영상 재사용, 깊이 8장 nominal 100 ms 간격(약 0.7 s 범위), 실제 timestamp 기록. 초기 padding 검증. encoder [1,8,18,32] → 128.
3. 신체 상태: body angular velocity 3(×0.25), projected gravity 3, command 3, 기본자세 대비 q 29, dq 29(×0.05), 이전 raw action 29 = 96. 항목별 8연속 제어 시점 flatten = 768. 순서·단위·부호·초기화 검증. 신체 이력과 Depth 이력의 간격은 다르다.
4. actor input [1,896] = 768+128 → raw action 29 → q_default + scale*a → 29축 매핑/부호 변환 → 각도/변화율 제한 → PD torque → 토크/속도 제한 → 물리 스텝 → 결과 검증. PD의 목표 속도 0인 경우 torque=Kp*(q_target-q)-Kd*dq. 구현과 비교한다.
5. g1 camera start의 640×480 전방 RGB-D 측정 경로는 g1 stairs run의 정책용 카메라와 별개다. 두 경로를 자동 연결한 것처럼 기록하지 않는다.

필수 회귀시험: 관절 이름/인덱스/방향/기준 자세/제한 29축 표, 허리 부호와 몸통/골반 frame, quaternion, 중력/각속도 좌표계, 알려진 평면·계단에 대한 깊이 단위/투영/crop/정규화/결측/history/reset, 동일 관측에 대한 원본/연구실 encoder와 actor 비교(기존 허용오차 1e-5). 정확한 값/원본 출처가 없으면 UNKNOWN.

원본 초기화 실패를 별도로 분석한다: 왼쪽 무릎 초기 0.669 rad, 지연 버퍼 목표 0 rad, 목표 변화량 -0.669 rad, 연구실 기준 ±0.400 rad. 첫 물리 스텝 전에 정지했다. reset 순서, target queue, 첫 action, stand 초기화, 검사 의미(실제 속도 vs 목표 변화율)를 확인한다. 원본 무수정 결과를 먼저 기록. 필요한 경우 근거 있는 별도 초기화 패치만 회귀시험과 함께 비교하며 안전 제한 변경은 금지. 해결되지 않으면 BLOCKED.

## 4. A2 — 기록 도구 검증 후 대량 실험

기존 state/samples.jsonl은 약 10 Hz, depth_approach/last8.npz는 두 시점뿐이다. 매 추론의 896 입력/29 행동 전체 및 실패 직전 물리 스텝을 저장하는 기능을 추가·검증한다. 아래 파일명은 제안 계약이며 기존 포맷은 보존한다.

| 파일 | 필수 항목 |
|---|---|
| manifest.json / config.yaml | run_id, commit, 모델/설정 해시, seed/초기 상태, 모든 환경·제어·센서·한계·평가 설정, command line, device, 버전 |
| depth_frames.npz | 매 촬영 raw [N,36,64] m, invalid mask, processed [N,18,32], frame_id, exposure time, pose/intrinsics/extrinsics |
| policy_steps.npz | 매 추론 inference_id/time, 96 raw/normalized 및 768 history, 8장 frame ID/time/age, 정확한 encoder 입력, 128 embedding, 896 actor input, 29 raw action, 이전 action |
| commands.npz | command vx/vy/yaw, q_default, scale, raw/mapped/clipped targets, clip mask, joint names, controller |
| physics_steps.npz | 매 물리 스텝 pre/post q/dq, torque requested/applied, limit margin, 몸통 xyz/quaternion/속도, foot pose/velocity, contact ID/position/normal/force |
| rejected_step.json/npz | 최초 위반 후보 상태, 명령/실측 구분, 위반 관절·값·한도·초과량·시각, accepted=false |
| contacts.csv | 발/단/면, 접촉 시작/끝, 지지 면적 또는 명시된 proxy, slip/clearance; 스침과 지지 착지 구분 |
| terrain.json / geometry.csv | 설계 정답(평가용), 재질/마찰, 측정 추정치·confidence·unknown, camera pose |
| trajectory.csv / result.json | 기존 포맷 유지, 결과/실패 분류, 진행 거리·높이·시간, 낙상·접촉·한계·clip 횟수, 데이터 누락 |
| video / plots | 대표 성공과 모든 실패 유형, 데이터 시각과 대응; 영상은 수치 대체 불가 |

SI 단위, sim/wall clock 구분, episode_id/physics_step/inference_id/frame_id로 연결. 실제 촬영 시각과 재사용을 기록하며 timestamp를 임의 보간하지 않는다. 매 스텝 거부 전후 값을 구분하고 accepted trajectory에 거부 상태를 섞지 않는다. 로그 on/off 결과 동등성 및 0초 중단/정상 실행/실패/성공 로그 스키마를 단위·회귀시험으로 검증한다. 로그 누락은 INVALID로 기록하며 성공으로 세지 않는다. 원자료는 고유 디렉터리·체크섬·압축/분할 저장, GitHub에는 작은 대표 증거·요약·재현 경로를 커밋한다. 기존 기록 덮어쓰기/실패 삭제 금지.

## 5. A3 — 순차 시험 행렬

기존 [실행 안내](README.md#stairs)에서 실제 CLI help와 옵션을 확인한다. 필요한 seed/지형 옵션이 없으면 SIM 전용으로 추가하고 테스트한다. 아래 순서·수치는 기존 LAB 조건 또는 PROPOSED 비교 설계이다. 임의로 시험 조건을 바꿔 성공시키지 않는다.

| 단계 | 시험 | 반복/목적 |
|---|---|---|
| M0 | 기존 18개 CSV 조건 그대로 | 각 3회 동일 초기화 재현(54회), 비결정성 확인. 이전 결과와 차이 설명 |
| M1 | 5/7.5/10/12/15 cm, 4단, going .35 m, width 1.30 m, 접근 .85 m, vx .50 m/s | 각 10개 독립 seed, 반복 가능한 초기자세/관측 노이즈 등 변동 요인과 범위 기록. 실제 근거 없는 랜덤화 금지. 결정적 반복은 seed만 다르다고 독립 trial로 세지 않음 |
| M2 | M1의 대표 성공/실패 높이에서 단수 1/2/4, going .25/.30/.35 m | 한 번에 한 변수만 변경, 기존 공통 조건 유지, 각 5개 유효 초기조건. 실제 발 크기·도달 범위 검토 후 실행 |
| M3 | 기존 15 cm 접근 거리 .85/1.25/1.65/2.05 m, 속도 .45~.80 m/s의 CSV 조건 | 기존 trial 재현. 필요하면 논문 범위 내 사전 등록된 조건 추가 |
| M4 | 사전에 확보된 공식/기존 근거 범위 내 마찰·초기 자세·카메라 지연/결측/장착 오차 | 한 요인씩 바꾼 paired test 후 복합 시험. 근거 미확보 항목은 BLOCKED, 이상적인 센서로 실제 성공 주장 금지 |
| M5 | 학습/튜닝에 사용하지 않을 holdout 지형 및 접근 조건 | 실행 전에 설정을 고정하고 별도 그룹으로 저장 |

모든 수치 조건의 설계값/출처와 하드웨어 적합성 검토를 먼저 기록한다. 불확실하거나 실제 불가능한 조건은 건너뛰고 이유를 기록한다. 초기화/센서/코드 오류 때문에 정상 trial을 시작하지 못한 경우 INVALID/BLOCKED와 실제 보행 실패를 분리한다. 제한 검사를 통과하고 계단 상단 도달·양발 지지·낙상 없음의 기존 기준을 만족해야 LAB SUCCESS. 논문 성공 조건은 별도 컬럼으로 계산하고 직접 비교 가능 여부 표시. 상단 평탄면에서 정지·안정화 시험도 별도 기록한다. 정상 조건에서 안전 제한을 넘는 raw 명령이 지속적으로 잘리는 경우 clip 비율을 보고하고 후속 안전성 검토에서 제외하지 않는다.

시뮬레이션 컨테이너 내부, 기존 명령 예(실행 전 help 확인):
```bash
g1-sim limits --terrain stairs
g1 stairs run --terrain stairs --steps 4 --step-height 0.05 --step-depth 0.35 --approach-m 0.85 --speed 0.50
g1 stairs run --terrain stairs --steps 4 --step-height 0.15 --step-depth 0.35 --approach-m 0.85 --speed 0.50
```
위 명령은 연구실 SIM용이며 원본 정책/원본 환경 평가와 구별한다. 고유 output/기록 경로와 실행 인자를 확인한다.

## 6. A4/A5 — 저자 원본 재현 및 Depth 분석

- [x] [저자 정면 계단 타일을 지정하고 원본·reset 진단 비교 완료, 등반 BLOCKED](../experiments/2026-12-09-hiking-reproduction/native/README.md). [paper-original.md](paper-original.md) 기준 저자 InstinctMJ 원본 체크포인트로 명시적으로 계단 tile/초기 위치를 선택. 원본 play 설정과 달라지면 diff 기록. 0초 중단을 해결하지 못하면 계단 성능을 주장하지 않는다. 연구실 하드웨어 범위와 원본 환경이 충돌하면 제한 유지 및 BLOCKED. 다른 PT/ONNX 간 결과를 동일 가중치 비교라고 부르지 않는다.
- [x] [환경 비교표](../experiments/2026-12-09-hiking-reproduction/paper-vs-lab.md). 원본 논문/공개 코드의 센서 설정, 로봇 모델, 제어기, 계단 지형 및 평가 조건을 가능한 범위에서 비교. 논문 성공률은 실제 공개 정책·동일 시험 조건·판정 기준이 일치할 때만 직접 비교.
- [x] [전체 167개 궤적 재생 결과](../experiments/2026-12-09-hiking-reproduction/matrix-replay.json). A3의 성공/실패 및 다양한 환경에서 전체 관측을 저장하고 같은 tensor를 저자 ONNX와 연구실 ONNX에 재생하여 encoder/actor 출력의 오차를 비교한다. 추론 일치와 물리 보행 일치를 분리.
- [x] [정책 가시성](../experiments/2026-12-09-hiking-reproduction/depth-visibility.csv)과 [독립 VGA 추정치·오차](../experiments/2026-12-09-hiking-reproduction/front-depth.md). 정책용 Depth의 유효 픽셀 비율, 계단 모서리 가시성, invalid→상한 대체 영향, 근거리 사각지대, 8장 frame age, 접근/첫발/실패 시각을 분석한다. 640×480 전방 RGB-D 측정은 별도 수행해 known ground truth와 계단 높이·going·폭·edge·height map 오차/검출률을 비교한다. 불충분 관측은 null, 정답으로 채우지 않는다. 현재 Actor에는 계단 치수/Height Map을 추가하지 않는다.
- [x] [기존 실측 자료의 확인 범위와 UNKNOWN 항목](../experiments/2026-12-09-hiking-reproduction/hardware-audit.md). 실제 D435i와의 비교는 기존 실측 자료만 사용. 센서 실측 보정·지연·노이즈 등이 없으면 UNKNOWN으로 남기고 REAL 검증 완료라고 쓰지 않는다.

## 7. A6 — 원인 분석과 최종 보고서

실패 유형별 최초 이상 시점을 찾는다. raw depth → processed history → embedding → actor action → q_target (전/후 제한) → PD torque → q/dq → foot clearance/contact → 종료의 연결된 시간 그래프를 작성한다. 예: 허리 pitch 위치 제한, 무릎 속도 제한, 고관절/발목, 초기화 오류, 발 수직면 충돌·미끄러짐, 지형 사각지대, 센서 지연. 한 번에 한 요인만 바꾼 짝지은 비교로 가설을 검증한다. 한도 위반이라는 관측과 위반을 유발한 원인은 다르다. 미확정 원인은 가설로 표시한다.

결과물:
- docs/experiments/<실제날짜>-hiking-reproduction/README.md: 환경·명령·조건·결과·근거·차이·실패 분석·미해결 항목.
- trials.csv: 모든 run의 ID/seed/조건/결과/실패종류/진행거리/시간/접촉/제한 및 clip 횟수/로그 위치. 조건별 성공 n/N, INVALID/BLOCKED 분모 별도, 평균·분산 또는 적절한 분포 및 신뢰구간. 독립 반복이 아닌 경우 명시.
- model-audit.md, paper-vs-lab.md, hardware-capability.csv, 대표 입력/출력 그래프, raw artifact index/해시, 재현 명령. 기존 코드 변경의 테스트 결과와 diff.
- training-design.md: **실행하지 말고** 이후 A6000 SSH Docker / Unitree RL Lab + Isaac Lab에서 쓸 설계 제안. 호환 체크포인트 및 공개 AMP 참조 모션 검토, Actor/critic 입력과 29축 action/PD, PPO rollout 생성, 보상/종료/커리큘럼/도메인 랜덤화/holdout, 학습→MuJoCo export 계약을 명시. MuJoCo 기록은 분석·환경 설계·선택적 모방학습 근거이지 그대로 on-policy PPO 데이터가 아니다. 평지·경사 독립 학습 금지. 후속 공동 설계에는 상승·하강 접근, 단별 지지 전환과 지정 도착면 정지를 포함. 논문 구조·가중치 호환성이 불명확하면 대안과 근거를 보고한다.

## 8. GATE A / 후속 GATE C

GATE A: 위 A0~A6 각각 실제 증거 및 재현 명령, 비교표, 실패 원인 및 한계, 전체 입력/출력 기록 검증, 반복 시험 결과, 학습 계획을 제출. 아직 해소되지 않은 BLOCKED/UNKNOWN 항목은 명시. 학습 시작 여부는 사용자 승인. 모든 계단을 성공해야 학습할 수 있다는 뜻은 아니다. 기준선의 실패 자체가 학습 근거가 될 수 있지만 이식·기록 오류를 정책 실패로 혼동하면 안 된다.

후속 C: Isaac Lab에서 학습한 정책을 고정해 MuJoCo에서 같은 Observation/Action/export·물리·하드웨어 한계·다양한 holdout 계단·양방향 접근/도착면 안정화·연속 코스·제어권 전환을 검증. 성공률/안정성/안전 기준을 실험 전에 사용자와 확정한다. 원본 정책 재현이 자체 정책 Sim-to-Sim 완료를 뜻하지 않는다. GATE C에서 불합격·핵심 미검증이면 REAL 금지. 통과 및 사용자 승인 후에도 실기체 적용은 별도 안전 절차와 숙련자 감독, 제어권 충돌 방지 및 실제 동작 전 확인이 필수다.

마지막으로 이 TODO를 실제 실행 증거 링크로 갱신하고 GitHub jsj에 커밋한다. 하지 않은 실험은 체크하지 않는다. 학습이나 REAL 단계로 자동 진행하지 않는다.
