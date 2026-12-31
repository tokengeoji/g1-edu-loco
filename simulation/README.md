<!-- Author: Codex (IIC) -->
# G1 EDU 보행 시뮬레이션

계단 정책은 몸 상태 이력과 깊이 영상으로 29개 관절의 목표각을 계산한다. PD 제어기가 목표각을 토크로 바꾸고, 물리 엔진이 그다음 상태와 접촉을 계산한다.

[환경과 버전](../docs/sim/README.md) · [연구 기록](../docs/records.md) · [저장소 첫 화면](../README.md)

<a id="docker-sim"></a>

## 실험별 코드

| 질문 | 구현 | 확인할 기록 |
| --- | --- | --- |
| 정책은 무엇을 보고 행동하는가? | [Stair 정책](policy/README.md) · [저자 환경](policy/instinctmj-ko.md) | [모델 입력·가중치 대조](../docs/experiments/2026-12-09-hiking-reproduction/model-audit.md) |
| 학습 신호가 단별 지지를 반영하는가? | [Isaac Lab PPO와 보상](isaaclab/README.md#sequential-stair-ppo) | [순차 지지 검산](../docs/experiments/2026-12-14-sequential-stairs/vector-smoke.json) |
| 평지에서 계단으로 바꿀 때 무엇이 달라지는가? | [B0 전환 시험](teleop/README.md#stopped-stairs) | [전환 직후 목표와 자세](../docs/experiments/2026-12-31-b0-adaptation/handoff.md) |
| 다른 엔진에서도 같은 결과가 나오는가? | [고정 가중치 교차 평가](../evaluation/local_mujoco/README.md) | [평가 결과 모음](../evaluation/local_mujoco/results/) |
| 관절과 지지 상태를 어떻게 확인하는가? | [기록 재생](monitoring/README.md) · [29축 한계](mujoco/g1_hardware.py) | [실기 기록 범위와 한계](../docs/experiments/2026-12-30-pc2/README.md) |

<a id="camera-inputs"></a>

## 모델과 센서 구분

- [MuJoCo 지형·깊이 추정](mujoco/README.md)은 가상 카메라의 깊이를 점으로 변환해 계단 치수나 경사를 추정한다. 정책의 보행 평가는 이동 중 바뀌는 영상 이력을 사용한다.
- [Unitree 29축 공개 제어기](mujoco/official/)와 [Isaac Gym 12축 예제](isaacgym/README.md)는 평지 보행 비교에 쓴다. 두 모델의 행동 차원과 학습 과제가 다르다.
- 기록된 관절각으로 자세를 복원한 화면과, 목표각을 넣고 물리 엔진이 계산한 움직임을 구분한다. 실측하지 않은 외력과 기록 공백 때문에 물리 재생만으로 실제 낙상 원인을 확정할 수 없다.

로컬 확장 환경은 Ubuntu 22.04 x86-64에서 Python 3.10과 `python3.10-venv`를 사용한다. 파이썬 의존성은 [설정 스크립트](setup.sh)와 [고정 버전 목록](requirements.txt)에 있다.
