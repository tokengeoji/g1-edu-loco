<!-- Author: Codex (IIC) -->
# 계단 보행 검증

[개요](../README.md) · [학습과 알고리즘](../docs/learning.md) · [실기 영상](../docs/experiments/2026-12-30-pc2/replay.md) · [원자료](../docs/records.md)

## 판정 기준

**일반 완주**는 해당 평가기의 도착 판정이다. **안전 완주**는 아래 조건을 모두 통과한 시행만 센다. 이전 실험에서 사용한 ‘무경고’와 ‘마지막 단 통과’는 당시 정의대로 읽는다.

| 검사 | 조건 | 검산 코드 |
|---|---|---|
| 계단 지지 | 10개 단을 순서대로 밟고 각 단 윗면에 같은 한 발로 체중의 35% 이상을 40 ms 이상 연속 지지 | [지지면과 하중](local_mujoco/milestones/support_geometry.py) |
| 관절·접촉 | URDF와 EDU 각도, 각속도, 적용 토크 한계 준수. 발 이외 링크의 지형 접촉, 전도, 경계 이탈이 없어야 한다. | [물리 틱 검산](local_mujoco/milestones/verify_ticks.py) · [한계표](../docs/sim/hardware-limits.md) |
| 도착 평지 | 양발의 정상 지지, 마지막 단 이후 1 m 추가 전진, 직립과 전진 유지 | [완주 판정](local_mujoco/milestones/strict.py) |

기본 시험은 높이 18 cm, 깊이 29 cm, 폭 1.3 m, 10단, 출발·도착 평지 1 m와 2.5 m다. 첫 단까지 0.40~0.70 m, 좌우 ±0.10 m, 초기 yaw 0이다. 기본 속도는 0.50 m/s로 고정하고 0.45·0.55 m/s 결과는 따로 본다.

한 평가에서 **동일한 정책**으로 상하행을 각각 100회 이상 시험한다. 50회 갱신 간격의 연속 세 평가에서 두 방향 모두 안전 완주율 80% 이상이고 미사용 초기 조건에서도 재현돼야 한다. [평가 원문](../docs/experiments/2026-12-27-stairs/README.md#동일-조건과-판정)

## 실험별로 달랐던 조건

| 시험 | 관찰한 결과 | 해석할 때 주의할 점 |
|---|---|---|
| [MuJoCo 고정 자세](../docs/experiments/2026-12-31-b0-adaptation/README.md) | B0 안전 완주 상행 90/100, 하행 77/100 | 초기 자세 고정. 실제 제어권 인계는 생략했다. |
| [정지 후 모드 전환](../docs/experiments/2026-12-27-stairs/stop_switch_v3_20261229.md) | 별도 100쌍에서 상행 97회, 하행 82회 안전 검사 통과 | 추가 관절 제어와 전환 절차를 포함한 한 시험이다. |
| [실측 자세로 시작한 모의시험](../docs/experiments/2026-12-31-b0-adaptation/response.md) | 적응 후보 `mapped1_450` 상행 61/102, 하행 8/102 안전 완주 | 개발용 자세 3개와 시작점·지연 34개 조합을 사용했다. |
| [실기 인계](../docs/experiments/2026-12-30-pc2/transfer.md) | 최근 7건 중 6건이 관절 관련 검사로 종료 | 발별 하중·외부 지지력이 없어 완주율을 계산할 수 없다. |
| [기록 재생](../docs/experiments/2026-12-30-pc2/replay.md) | 실측 9,887표본과 저장된 8,544개 제어 명령을 양쪽 엔진에서 대조 | 정책이 스스로 완주하는 시험과 구분한다. |

## 세부 기록

- [서버 학습과 체크포인트별 재평가](../docs/experiments/2026-12-27-stairs/README.md) · [고정 입력에서의 정책 변화](../docs/experiments/2026-12-27-stairs/b7500_drift_20261229.md)
- [MuJoCo와 Isaac Sim 비교](local_mujoco/README.md) · [물리·접촉 재검산](local_mujoco/milestones/README.md) · [PhysX 시험](local_mujoco/milestones/physx/README.md)
- [실기 기록 분석](hardware/) · [실측 조건 적응 코드](local_mujoco/milestones/b0_adaptation/) · [실험별 색인](../docs/experiments/README.md)
