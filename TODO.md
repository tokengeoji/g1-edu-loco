<!-- Author: Codex (IIC) -->
# 계단 보행 검증 과제

[연구 개요](README.md) · [실기 기록](docs/experiments/2026-12-30-pc2/README.md) · [검증 결과](evaluation/README.md)

| 우선순위 | 남은 질문 | 확인할 기준과 근거 |
|---|---|---|
| 1 | 전환부터 종료까지 어느 명령이 적용됐는가? | 관절·IMU·깊이·목표·실제 송신 시각과 종료 후 FSM을 같은 시간축에 기록한다. [L7과 P11의 공백](docs/experiments/2026-12-30-pc2/replay.md)을 기준으로 누락을 검산한다. |
| 2 | 정지 명령 중 왜 발이 들리는가? | 인계 직전 자세와 하중, 첫 목표의 차이, 실제 송신 간격을 분리한다. [실측과 모의 인계 비교](docs/experiments/2026-12-30-pc2/transfer.md) |
| 3 | 처음 발을 올린 뒤 뒷발을 회수할 수 있는가? | [한 단 기록](docs/real/single-step.md)과 [첫 단 접근 시험](docs/experiments/2026-12-31-b0-adaptation/approach.md)에서 양발 지지와 비발 접촉을 구분한다. |
| 4 | 하행과 기존 보행을 동시에 유지하는가? | 같은 초기 조건과 미사용 조건에서 방향별 안전 완주와 발목 응답 민감도를 대조한다. [보행 보존 시험](docs/experiments/2026-12-31-b0-adaptation/retention.md) |

카메라 장착 자세, IMU 축, 실제 발바닥 접촉과 외부 지지력은 확인된 측정값만 사용한다. 이 목록은 실기 보행 승인이나 출발 지시를 포함하지 않는다.
