<!-- Author: Codex (IIC) -->
# G1 EDU 시뮬레이터와 검증 조건

[시뮬레이션 코드](../../simulation/README.md) · [관절 한계](hardware-limits.md) · [센서 기준](sensor-limits.md) · [실기 자료](../real/README.md) · [영상과 데이터](../records.md)

<a id="stairs"></a>

## 계단 보행 평가

목표 코스는 높이 18 cm, 디딤 깊이 29 cm, 폭 1.30 m인 10단이다. 출발 평지 1 m와 도착 평지 2.5 m를 둔다. 같은 정책을 기본 속도 0.50 m/s로 상행과 하행에서 각각 평가한다.

**일반 완주율과 안전 완주율**을 따로 읽는다. 안전 완주에는 순서대로 각 단에서 같은 한 발이 체중의 35% 이상을 40 ms 이상 연속 지지하는 조건이 있다. 관절각·각속도·토크 한계, 발 이외의 지형 접촉, 낙상·이탈도 확인한다. 마지막 단 이후에는 양발 지지와 직립 전진을 유지하며 평지에서 추가로 1 m 이상 걸어야 한다.

과거 실험에는 4단과 도착 후 정지를 요구한 조건도 있다. 비교할 때는 코스와 종료 기준이 일치하는 표를 선택한다.

| 실험 | 자료 |
| --- | --- |
| 공개 모델과 후속 정책 비교 | [공개 Stair·U346·F200](../experiments/2026-12-27-stairs/stop_reference_20261229.md) · [원본 모델 재현](paper-original.md) |
| 계단 앞 전환 | [보행 중 0.5 m 전환](../experiments/2026-12-27-stairs/handoff_50cm_20261229.md) · [정지 전환과 민감도](../experiments/2026-12-27-stairs/stop_switch_v3_20261229.md) |
| 하행 지지와 실패 분석 | [과거 4단 시험](../experiments/2026-12-10-stair-descent/README.md) · [경계와 하중 판정](../../simulation/isaaclab/stair_sequential.py) |
| 실기 데이터 반영 | [정지 균형](../experiments/2026-12-31-b0-adaptation/balance.md) · [첫 단 접근](../experiments/2026-12-31-b0-adaptation/approach.md) |

<a id="sim-versions"></a>
<a id="install"></a>

## 실험별 환경

| 사용 범위 | 확인한 구성 | 근거 |
| --- | --- | --- |
| 2026년 12월 15일 4단 PPO | RTX A6000, Isaac Sim 5.1.0-rc.19, Isaac Lab 2.3.0, PyTorch 2.7.0+cu128, Unitree RL Lab 0.2.1 | [실험 결과](../experiments/2026-12-15-gpu0-17x33/README.md) · [보상과 판정](../../simulation/isaaclab/README.md) |
| 12월 29일 B0 전환 | Ubuntu 22.04.5 호스트, Ubuntu 20.04.6 환경, Python 3.8.10, MuJoCo 3.2.3, ONNX Runtime CPU 1.17.3, NumPy 1.24.4 | [전환 실험](../../simulation/teleop/README.md#stopped-stairs) |
| 12월 31일 저장 명령 재생 | 물리 계산은 Isaac Sim 5.1 PhysX와 MuJoCo 3.2.3에서 200 Hz로 수행했다. 비교 영상은 각각 Isaac Sim 6.1 RTX와 MuJoCo 3.17 EGL로 렌더링했다. | [실기와 재생 기록](../records.md) |
| 12월 31일 카메라·기록 모듈 분리 검증 | 개발 PC의 Ubuntu 22.04.5, Python 3.10.12, MuJoCo 3.2.3과 ROS 2 Humble 메시지로 오프라인 검사 | [상태 기록 조회](../../src/g1_recording/) · [깊이 재생](../../src/g1_camera/) |
| 논문 저자 MuJoCo 환경 | MuJoCo·MuJoCo Warp 3.11.0, NVIDIA Warp 1.14.0, PyTorch 2.10.0, mjlab 1.6.0, instinct-rl 1.0.2 | [저자 버전과 가중치](paper-original.md) |

**기록 호환성**을 확인하기 위해 모듈 분리 전(`d2a8c6b`)과 후의 출력을 비교했다. 기존 MuJoCo 상태 기록 38건(2,151개 표본)에서 표본 수와 첫·마지막 표본을 포함한 조회 결과가 일치했다. GPU 0 U100의 `A_up_17x33_center` 깊이 249프레임을 이전 코드로 Z16 형식에 저장한 뒤 두 버전으로 재생한 요약도 일치했다. 실기 센서 수신과 보행은 이 검사에 포함하지 않았다.

<a id="operator"></a>
<a id="어떤-모델과-가중치가-동작하나"></a>

## 평지와 계단 정책

Unitree 공개 평지 제어기와 Stair 정책은 입력과 제어 방식이 다르다. 실기 FSM 번호만으로 시뮬레이션과 동일한 정책인지 판정할 수 없다. [모델 대응표](reference.md#walk-ids) · [정지 후 전환 과정](../../simulation/teleop/README.md#stopped-stairs)

<a id="sensors"></a>
<a id="viewer-controls"></a>

## 장면과 센서

[가상 센서와 실측의 차이](reference.md#communications) · [깊이 영상 이력](stair-data.md) · [MuJoCo 장면 수정](development.md#edu29) · [지형 측정](../../simulation/mujoco/README.md)
