<!-- Author: Codex (IIC) -->
# Unitree G1 EDU

개발과 검증 기록은 기존 `dev`에서만 작업한다. `main`은 배포용으로 유지하며 새 브랜치를 만들지 않는다. [작업 규칙](AGENTS.md)

| 목적 | 안내 |
| --- | --- |
| 실기체 트러블슈팅 | [텔레옵·B0 인계·균형·카메라·컨테이너 증상별 진단](docs/real/troubleshooting.md) |
| 실기 영상·전환 검증 · 2026-12-30 | [영상 4편, 인계 시 발 움직임, 하행 마지막 단의 지지 재검산](docs/experiments/2026-12-30-pc2/video-review.md) · 실기 계단 재시도 보류 |
| 실기 계단 정책 · 2026-12-29 | [정지 중 PC2 센서 추론](docs/real/stair-policy.md) · [실기 보행 보류 사유와 800회 검증](docs/experiments/2026-12-27-stairs/pc2_stairs_20261229.md) |
| 계단 속도 · 2026-12-24 | [18 cm 계단 학습 명령 재현 및 속도 비교](evaluation/local_mujoco/results/2026-12-24-eng5-speed/README.md) · 무경고 완주 상행 U296 0.60 m/s 74/100, 하행 U325 0.50 m/s 82/100 |
| 계단 검증 · 2026-12-24 | [18 cm 10단 로컬 평가와 29개 관절 한계 비교](evaluation/local_mujoco/results/2026-12-24-eng5-18cm/README.md) · 1,200회 중 완주 372회, 무경고 완주 34회(2.83%) |
| 계단 학습 · 2026-12-23 | [혼합 4단과 18 cm 10단의 U200 분석 및 학습 재개](docs/experiments/2026-12-23-stair-training/README.md) · 18 cm 마지막 단 통과율 15.23% → 35.38%, 1초 정지 완주 0건 |
| 계단 검증 · 2026-12-19~21 | [16·18 cm 10단과 Depth 30·60 Hz 비교](evaluation/local_mujoco/results/2026-12-21-verification/depth.md) · [교차 검증과 모델별 집계](evaluation/local_mujoco/results/2026-12-21-verification/README.md) · 18 cm 완주 430/800, 무경고 완주 27/800 |
| G1 계단 정책 · 2026-12-19 | [11번 실기 배포 판정 · 6개 보고서와 학습 백업](evaluation/local_mujoco/results/2026-12-19-gate/README.md) · [영상·CSV 다운로드](https://github.com/tokengeoji/g1-edu-loco/releases/tag/g1-stairs-2026-12-19-gate) · 세 후보 모두 배포 기준 미달 |
| G1 계단 정책 · 2026-12-17 20:20 KST | [10번 환경 명세 · 서버 학습, 로컬 테스트, Unitree 공식 출처](docs/g1-stair-environments-2026-12-17.md) · [09번 평가 보고서](evaluation/local_mujoco/results/2026-12-17-unitree-official/README.md) |
| 실기체 조작과 카메라 | [Real · G1에 USB로 연결한 D435i를 Windows에서 보고 보행 조작하기](docs/real/README.md) |
| 이 PC에서 시뮬레이터 실행 | [MuJoCo 열기](docs/sim/README.md) · [내 장면·보행 코드 개발하기](docs/sim/development.md) · [환경 버전](docs/sim/README.md#sim-versions) |
| Unitree의 공식 구성 확인 | [G1 모델, 보행 가중치, 공개 학습 설정과 데이터 출처](docs/locomotion-training-data.md) |

<details>
<summary>실기체 항목 바로 가기</summary>

- <a id="pc2"></a>[PC2 설치와 컨테이너 생성](docs/real/README.md#pc2)
- <a id="monitoring"></a>[온도 확인과 키보드 보행 조작](docs/real/README.md#monitoring)
- <a id="camera"></a>[PC2 카메라 송신](docs/real/README.md#camera) · [Windows에서 영상 보기](docs/windows-development-pc.md#3-windows에서-실시간으로-보기)
- <a id="geometry"></a>[계단 치수 계산](docs/real/README.md#geometry)
- <a id="sdk"></a>[기능별 공식 SDK](docs/real/README.md#sdk) · <a id="resume"></a>[기존 컨테이너 재개와 기록 보관](docs/real/README.md#resume)

</details>

## 연구 환경과 실험 결과

**2026-12-15 · GPU 0** — GPU 0에서 17 cm × 33 cm 고정 4단 PPO 학습을 시작했다. 4레인 PhysX 판정 비교와 288레인 스모크 2회가 통과했다. 학습 전 PPO 50 평균 행동 완주율은 상행 38.19%, 하행 33.33%다. [검증 결과](docs/experiments/2026-12-15-gpu0-17x33/README.md) · [상태 조회](simulation/isaaclab/README.md#상태-조회)

**Hiking in the Wild** 저자들이 공개한 환경을 그대로 사용하려면 [논문 원본 실행 안내](docs/sim/paper-original.md)에서 시작한다. 저자 코드·모델과 중력·노이즈·지연 설정, 이 PC에서 확인한 범위를 함께 기록했다.

| 영역 | 실행 위치와 역할 | 문서·기록 |
| --- | --- | --- |
| 강화학습 · GPU 0 | `jsj-g1-stair-a6000-0`에서 높이 17 cm, 발판 깊이 33 cm인 4단 상행과 4단 하행을 따로 학습하도록 구성했다. | [설치 현황](simulation/isaaclab/README.md#gpu0-status) · [학습 실행](simulation/isaaclab/README.md#sequential-stair-ppo) |
| 강화학습 · GPU 1 | `jsj-g1-stair-a6000-1`에서 기존 순차 계단 PPO를 실행한다. GPU 0과 별도로 학습 로그와 체크포인트를 보관한다. | [GPU 1 실행 환경](https://github.com/tokengeoji/g1-edu-loco/blob/c01a2f7d2c16bc98b0d7ed08a479c48dccc0da44/simulation/isaaclab/README.md#sequential-stair-ppo) · [초기 20개 환경 병렬 PPO 기록](docs/experiments/2026-12-10-isaaclab-ppo/README.md) |
| 계단 정책 학습 · 2026-12-17 20:20 KST | GPU 0 U225는 17×33에서 180/288 완주. 신규 GPU 1 U25는 혼합 계단에서 167/288 완주, 안전 기준 미통과. | [GPU별 학습 조건과 검증 기록](docs/g1-stair-environments-2026-12-17.md) |
| 로컬 교차 평가 | Isaac Sim 5.1.0 및 Isaac Lab 2.3.0과 MuJoCo 3.2.3에서 고정 8개 시나리오를 비교한다. | [4자 비교와 관절 안전 지표](evaluation/local_mujoco/README.md) |
| MuJoCo 시뮬레이션 | 지정된 별도 Linux Sim PC에서만 실행한다. `g1-sim`으로 가상 기체를 조종하고, `g1 stairs run`으로 공개 정책의 깊이·관절·행동·접촉과 성공·실패를 기록한다. 대용량 원자료는 이 PC의 `/home/jsj/g1-hiking-verification/runs/`에 있다. | [운영](docs/sim/README.md#operator) · [환경 버전](docs/sim/README.md#sim-versions) · [계단 실험](docs/sim/README.md#stairs) · [Unitree 평지 접근과 Stair 전환 시험](docs/experiments/2026-12-12-stair-entry/README.md) · [센서·제어](docs/sim/stair-data.md) · [원자료 색인](docs/experiments/2026-12-09-hiking-data-collection/dataset.md) · [상승·하강 연속 코스](docs/experiments/2026-12-10-continuous-stairs/README.md) |
| 개발 PC | Linux에서 코드 편집, 원자료 분석과 브라우저 열람을 한다. Windows 수신 절차는 PC2의 USB 카메라 영상을 외부 PC에서 볼 때 사용한다. | [SIM 개발·코드 수정](docs/sim/development.md) · [Linux 개발 환경](docs/development-pc.md) · [Windows 영상 수신](docs/windows-development-pc.md) |
| 실기체 G1 EDU | 기체 PC2의 `jsj-g1-tools`에서 `g1 teleop`으로 내장 보행기를 조종하고 `g1 camera start`로 USB D435i를 켠다. 실기체에서 확인한 보행 범위는 FSM 501 평지 텔레옵이다. | [실기체 운영](docs/real/README.md) · [FSM 501 현장 기록](docs/teleop-802-501-comparison.md) |

**확인한 결과.** 12월 7일 실기체에서는 FSM 501에서 키보드 전진·후진·정지를 관찰했다. 같은 날 연구실 MuJoCo에서는 5 cm 계단 4단을 5.10초에 올랐고, 시험한 7.5~15 cm의 17개 조건은 관절 한계에서 멈췄다. 실기체에서 논문 정책을 사용한 계단 등반은 아직 시험하지 않았다. [실기체 보행 기록](docs/teleop-802-501-comparison.md) · [연구실 시뮬레이션 18개 조건과 화면](docs/experiments/2026-12-07-stair-policy/README.md)

저자 MuJoCo 환경에서 전용 체크포인트를 실행한 결과, 초기 왼쪽 무릎 목표각 변화가 연구실 기준을 넘어 첫 물리 스텝 전에 멈췄다. 논문 ZIP의 Stair ONNX를 연구실 제어기로 구동한 5 cm 계단 재현에서는 255번의 추론 끝에 상단에 도달했다. [두 실행의 조건·관절 한계·측정값](docs/sim/paper-original.md)

[Unitree 모델·공개 보행 가중치 출처](docs/locomotion-training-data.md) · [G1 EDU 29축 관절 한계](docs/sim/hardware-limits.md) · [센서 유효 범위](docs/sim/sensor-limits.md)

[GPU 0 고정 4단 PPO](simulation/isaaclab/README.md#sequential-stair-ppo) · [100회 갱신 평가와 ONNX 정책](docs/experiments/2026-12-13-stable-100/README.md)
