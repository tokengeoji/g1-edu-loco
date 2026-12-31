<!-- Author: Codex (IIC) -->
# 계단 정책은 어떻게 바뀌었나

[개요](../README.md) · [검증 방법](../evaluation/README.md) · [가중치와 원자료](records.md)

## 학습 계보

| 단계 | 달라진 점 | 확인할 자료 |
|---|---|---|
| 공개 Stair | *Hiking in the Wild*의 G1 모델, 깊이 인코더와 보행 정책에서 출발했다. 논문 성공 판정과 이 프로젝트의 안전 완주 기준은 다르다. | [공개 설정 대조표](experiments/2026-12-27-stairs/reference.md) · [원본 재현](sim/paper-original.md) |
| 서버 학습 | GPU 0은 여러 규격의 4단, GPU 1은 목표 규격의 10단을 중심으로 학습했다. 같은 갱신 번호라도 학습 환경이 다르다. | [초기 학습 비교](experiments/2026-12-23-stair-training/README.md) · [두 실행의 평가표](experiments/2026-12-27-stairs/three_runs_tables_20261229.md) |
| B0 | GPU 1의 U346에 목표각 제한과 F200 피드백을 적용한 로컬 PPO 시작점이다. 12월 30일 실기 기록은 이 계열의 제어기를 사용했다. | [보정 분리 시험](experiments/2026-12-27-stairs/stop_reference_20261229.md) · [실기 기록](experiments/2026-12-30-pc2/README.md) |
| 로컬 PPO | B 번호는 U346 이후 로컬에서 추가한 갱신 횟수다. B12750은 U13096에 해당한다. 개발본의 모드 이름만으로 정책을 식별할 수 없다. | [정책별 결과](experiments/2026-12-31-b0-adaptation/README.md) · [제어기 구성](real/stair-policy.md#b12750) |
| 실측 조건 적응 | B0에서 별도 후보를 학습해 정지 자세, 명령 시차와 발목 응답을 바꿔 비교했다. | [정지 인계](experiments/2026-12-31-b0-adaptation/handoff.md) · [기존 보행 보존](experiments/2026-12-31-b0-adaptation/retention.md) |

## 센서에서 관절 목표까지

1. **관측**은 깊이 영상 이력, 몸통 IMU, 관절 상태, 직전 행동과 속도 명령을 사용한다. [센서 처리](sim/stair-data.md)에서 영상 시각, 단위와 관측 주기를 확인할 수 있다.
2. **추론**에서는 깊이 인코더와 Actor가 행동을 계산한다. PPO 학습에서 가치를 추정하는 Critic과 optimizer는 배포 추론에 쓰지 않는다. [정책 코드](../simulation/policy/) · [훈련 코드](../simulation/isaaclab/)
3. **목표 생성**에는 기준 자세, 관절별 행동 배율, 축 순서와 부호가 관여한다. [F200](../evaluation/local_mujoco/milestones/residual.py)은 시작·현재 깊이 평균, 경과 시간과 관절 상태를 사용하는 42개 계수의 피드백이다. Actor와 구분해 [내보내기](../evaluation/local_mujoco/milestones/export_residual.py)와 [제거 실험](experiments/2026-12-31-f200-ablation.md)을 확인한다.
4. **제어와 기록**에서는 목표각, PD가 요구하는 토크, 적용 토크, SDK 추정 토크를 구분한다. 각도 제한을 적용한 명령을 보냈더라도 실제 각도와 속도는 별도로 검사한다. [한계표](sim/hardware-limits.md) · [기록 검산](../evaluation/hardware/analyze_handoffs.py)

## 결과를 바꾼 요인

- 고정 자세에서 B0의 F200을 끄면 상행 일반 완주가 92회에서 51회로, 안전 완주가 90회에서 0회로 줄었다. 방향별 각 100회 시험이며 목표각 제한은 유지했다. [800회 대조 시험](experiments/2026-12-31-f200-ablation.md)
- 추가 학습 중 상행과 하행의 변화가 달랐다. 같은 관측을 넣어도 목표각이 달라진 정도는 [정책 출력 비교](experiments/2026-12-27-stairs/b7500_drift_20261229.md), 실제 이동 결과는 [고정 정책 재시험](experiments/2026-12-27-stairs/b7500_policy_20261229.md)에서 확인한다.
- 정지 자세에서 높은 점수를 얻은 제어기도 실측 인계 조건에서는 성능이 달라졌다. [인계 지연](experiments/2026-12-31-b0-adaptation/response.md)과 [모의 발목 응답](experiments/2026-12-31-b0-adaptation/balance.md)의 영향을 실기 측정과 구분한다.
