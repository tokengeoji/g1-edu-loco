<!-- Author: Codex (IIC) -->
# G1 기체 소프트웨어

[연구 개요](../README.md) · [시뮬레이션](../simulation/README.md) · [실기 기록 분석](../evaluation/README.md) · [실험 자료실](../docs/records.md)

| 확인할 기능 | 소스 | 명령 |
|---|---|---|
| D435i 깊이·컬러와 기체 전방 영상 | [g1_camera](g1_camera/) | `g1 camera` |
| 평지 조작과 계단 정책 전환 | [g1_teleop](g1_teleop/) | `g1 teleop` |
| 배터리와 모터 온도 경보 | [g1_health_monitor](g1_health_monitor/) | `g1 health` |
| 관절·IMU·보행 요청 기록과 재생 | [g1_recording](g1_recording/) | `g1 monitor` |
| 계단 치수·모서리와 발을 놓을 수 있는 영역 | [g1stairs](g1stairs/) | `g1 stairs` |

## 계단 앞에서 멈춘 시도를 분석하려면

1. [조작 입력](g1_teleop/control.py)과 [제어권 전환](g1_teleop/stair_session.py)을 확인한다. 모드 선택과 첫 관절 명령의 시점을 구분한다.
2. [깊이 영상](g1_camera/)과 [관절·IMU 표본](g1_recording/telemetry.py)의 수신 시각을 대조한다. [정책 입력](g1_teleop/stair_sensors.py)에 필요한 값이 남았는지 확인한다.
3. [B0 추론과 제어](../evaluation/hardware/pc2_stairs.py)에서 목표 관절각을 확인하고 [실기 기록과 재생 영상](../docs/experiments/2026-12-30-pc2/replay.md)에서 실제 움직임과 비교한다.

## 개발 PC에서 검사하기

저장소 루트에서 다음 명령으로 Python 모듈의 단위 테스트를 실행한다. 실기체 연결은 필요 없다. 선택 의존성이 없는 항목은 건너뛸 수 있다.

```bash
PYTHONPATH=src python3 -B -m unittest discover -s src -t src -q
```
