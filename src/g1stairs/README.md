<!-- Author: Codex (IIC) -->
# 계단 형상 분석

[기체 소프트웨어](../README.md) · [카메라](../g1_camera/) · [계단 치수 검증](../../docs/stair-analysis.md) · [보행 정책](../../docs/real/stair-policy.md)

`g1 stairs`는 깊이 영상에서 계단의 형태를 측정한다. 조작자의 계단 모드 선택과 보행 제어권 인계는 [텔레옵](../g1_teleop/README.md#b0-control)이 담당한다.

| 확인할 내용 | 코드 |
|---|---|
| 깊이와 보정값을 중력 방향에 맞춘 3차원 좌표로 변환 | [projection.py](geometry/projection.py) |
| 관측한 수평면을 묶어 디딤면과 경계 추정 | [surfaces.py](geometry/surfaces.py) |
| 접근 중 영상에서 첫 모서리 후보 검출 | [entry_edge.py](geometry/entry_edge.py) |
| 관측한 영역에 여유를 둔 발바닥 전체가 들어가는지 검사 | [feasibility.py](geometry/feasibility.py) |

영상에서 발을 놓을 공간이 확인돼도 실제 착지 하중과 지속시간은 알 수 없다. [안전 완주 판정](../../docs/sim/README.md#stairs)은 별도 접촉 기록을 사용한다.
