<!-- Author: Codex (IIC) -->
# Unitree G1 EDU

**Hiking in the Wild** 저자들이 공개한 환경을 그대로 사용하려면 [논문 원본 실행 안내](docs/sim/paper-original.md)에서 시작한다. 저자 코드·모델과 중력·노이즈·지연 설정, 이 PC에서 확인한 범위를 함께 기록했다.

| 실행할 곳 | 사용할 프로그램과 동작 | 안내 |
| --- | --- | --- |
| 실제 G1 EDU · PC2 | `g1 teleop`이 기체 내장 보행기에 속도·모드를 요청한다. `g1 camera start`로 USB D435i를 켜고 Windows에서 영상을 본다. | [실기체 접속·조종·카메라](docs/real/README.md) |
| 개발 PC · 연구실 MuJoCo | `g1-sim`으로 G1 EDU와 계단을 띄운다. 같은 컨테이너의 다른 셸에서 `g1 teleop`과 센서를 켠다. | [시뮬레이터 실행](docs/sim/README.md#operator) · [장면·코드 수정](docs/sim/development.md) · [환경 버전](docs/sim/README.md#sim-versions) |
| 개발 PC · 연구실 계단 정책 실험 | `g1 stairs run`이 저자의 공개 가중치를 연구실 29축 모델과 스테레오 깊이 모델에 연결한다. | [계단 실험 명령](docs/sim/README.md#stairs) · [깊이 입력과 관절 제어](docs/sim/stair-data.md) |

**확인한 결과.** 12월 7일 실기체에서는 FSM 501에서 키보드 전진·후진·정지를 관찰했다. 같은 날 연구실 MuJoCo에서는 5 cm 계단 4단을 5.10초에 올랐고, 시험한 7.5~15 cm의 17개 조건은 관절 한계에서 멈췄다. 실기체에서 논문 정책을 사용한 계단 등반은 아직 시험하지 않았다. [실기체 보행 기록](docs/teleop-802-501-comparison.md) · [연구실 시뮬레이션 18개 조건과 화면](docs/experiments/2026-12-07-stair-policy/README.md)

저자 MuJoCo 환경에서 전용 체크포인트를 실행한 결과, 초기 왼쪽 무릎 목표각 변화가 연구실 기준을 넘어 첫 물리 스텝 전에 멈췄다. 논문 ZIP의 Stair ONNX를 연구실 제어기로 구동한 5 cm 계단 재현에서는 255번의 추론 끝에 상단에 도달했다. [두 실행의 조건·관절 한계·측정값](docs/sim/paper-original.md)

[Unitree 모델·공개 보행 가중치 출처](docs/locomotion-training-data.md) · [G1 EDU 29축 관절 한계](docs/sim/hardware-limits.md) · [센서 유효 범위](docs/sim/sensor-limits.md)
