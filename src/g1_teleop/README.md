<!-- Author: Codex (IIC) -->
# 내장 보행기와 계단 정책

[입력 처리](control.py)는 평지 이동과 계단 정책의 제어권을 구분한다. 평지에서는 [Unitree LocoClient](https://github.com/unitreerobotics/unitree_sdk2/blob/main/include/unitree/robot/g1/loco/g1_loco_client.hpp)가 속도 요청을 전달한다. 계단 정책은 [카메라 깊이](../g1_camera/), [관절 상태와 몸통 IMU](stair_sensors.py)를 받아 29축 목표각을 계산한다.

| 경로 | 입력과 출력 | 검증 자료 |
|---|---|---|
| 내장 보행기 | 전후·좌우·회전 속도. 직선 속도 상한 0.30 m/s | [평지 보행 관찰](../../docs/teleop-802-501-comparison.md) |
| 계단 정책 | 정지 또는 전진 명령. 기본 전진 0.50 m/s, 정책 50 Hz, 송신 200 Hz | [실기 기록](../../docs/experiments/2026-12-30-pc2/README.md) |
| 시뮬레이션 | 고정된 초기 조건에서 상·하행을 각각 평가 | [MuJoCo 계단 시험](../../simulation/teleop/README.md#b0-stairs) |

<a id="b0-control"></a>
## 계단 모드의 제어권 인계

[제어 세션](stair_session.py)은 조작자가 계단 모드를 선택하면 이전 이동 입력을 지우고 정지 상태의 관측 이력을 구성한다. 선택과 제어권 인계는 별개다. 인계 후에는 정책이 정지 중에도 관절 목표를 갱신한다. 속도 0 요청만으로 균형 유지나 제동을 보장할 수 없다.

- 연속 보행과 [한 단 상행](../../docs/real/single-step.md)은 같은 정책을 사용하며, 전진 입력을 종료하는 조건이 다르다. [한 단 판정](single_step.py)은 발의 높이 변화를 추정한다. 발의 실제 하중을 측정하지 않는다.
- [실기 인계 실패](../../docs/real/troubleshooting.md)와 낙상이 보고됐다. 독립적인 계단 보행은 검증되지 않았다. 기체를 지지하지 않은 상태에서 재시도하지 않는다.
- [정책과 입력 조건](../../docs/real/stair-policy.md) 및 [실험별 검증 기록](../../docs/records.md)에서 가중치와 시험 조건을 확인한다.

<a id="preview"></a>
## 상태 관찰과 검증 범위

[상태 조회](status.py), [오도메트리](feedback.py), [입력 미리보기](preview.py)는 서로 다른 정보를 제공한다. 입력 변환 시험과 서비스의 성공 응답만으로 실제 보행을 판정할 수 없다.

<a id="no-motion"></a>
## 이동 요청 뒤 첫걸음이 없었던 사례

12월 7일 실기 시험에서 FSM 501은 키보드 전진·후진·정지가 관찰됐고 FSM 802는 전후진이 관찰되지 않았다. [첫걸음 분석](../g1_recording/README.md)은 요청 직후의 모드 변화, 몸통 피치와 다리 각도를 대조한다. [실측 기록과 해석 범위](../../docs/teleop-802-evidence.md)
