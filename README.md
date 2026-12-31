<!-- Author: Codex (IIC) -->
# Unitree G1 EDU 계단 보행

29축 G1 EDU가 깊이 영상과 관절 상태를 이용해 같은 정책으로 계단을 오르내리는 연구다. 목표는 **18 cm × 29 cm 계단 10단에서 상행과 하행 모두 안전 완주율 80% 이상**이다.

**2026년 12월 31일 기준** 고정 자세에서 출발한 B0는 상행 90%, 하행 77%를 기록했다. 실기에서는 정지 상태로 제어권을 넘기는 단계부터 발이 들렸다. 실기 완주율을 계산할 만큼 연속적인 발 하중 기록이 없어 목표 달성은 확인되지 않았다.

[실기 영상과 시뮬레이터 비교](docs/experiments/2026-12-30-pc2/replay.md) · [검증 기준과 결과](evaluation/README.md) · [Google Drive 자료실](docs/records.md)

## 연구 길잡이

| 주제 | 확인할 내용 |
|---|---|
| [학습과 알고리즘](docs/learning.md) | 공개 Stair 가중치에서 U346, B0, 로컬 PPO로 이어지는 과정과 F200의 역할 |
| [시뮬레이터](docs/sim/README.md) | Isaac Sim·Isaac Lab과 MuJoCo의 물리 조건, 센서 모델, 엔진 간 비교 |
| [하드웨어](docs/real/README.md) | G1 EDU 29축, D435i, IMU, 제어 주기와 [관절 한계](docs/sim/hardware-limits.md) |
| [실기 기록](docs/experiments/2026-12-30-pc2/README.md) | 제어권 전환, 정지·첫발 실패, [영상 대조](docs/experiments/2026-12-30-pc2/video-review.md)와 미기록 구간 |
| [검증 기록](evaluation/README.md) | 일반 완주와 안전 완주의 차이, 정책별 결과, 실측 자세를 이용한 시험 |
| [트러블슈팅](docs/real/troubleshooting.md) | 센서 지연, 관절 목표, 제어권 전환과 종료 원인 |
| [실험 문서](docs/experiments/README.md) | 날짜별 보고서, 집계표와 검산 코드 |
| [참고 자료](docs/experiments/2026-12-27-stairs/reference.md) | 논문·공개 구현·연구 설정의 차이와 [Unitree 자료](docs/locomotion-training-data.md) |

## [기체 소프트웨어](src/)

[카메라](src/g1_camera/) · [텔레옵](src/g1_teleop/) · [배터리·온도](src/g1_health_monitor/) · [관절·IMU 기록](src/g1_recording/) · [계단 형상 분석](src/g1stairs/)

## 같은 조건에서 비교한 결과

MuJoCo 고정 자세 시험에서 같은 정책으로 방향별 100회씩 평가했다. 각 칸은 **일반 완주 / 안전 완주** 횟수다.

| 정책 | 상행 | 하행 |
|---|---:|---:|
| B0 · U346 + F200 | 92 / 90 | 87 / 77 |
| B12750 | 100 / 99 | 54 / 37 |
| B13200 | 100 / 90 | 57 / 45 |

[전체 비교표](docs/experiments/2026-12-31-b0-adaptation/README.md) · [F200을 제거한 대조 시험](docs/experiments/2026-12-31-f200-ablation.md) · [실측 정지 자세에서의 결과](docs/experiments/2026-12-31-b0-adaptation/response.md)

[다음 검증 과제](TODO.md) · [정책과 시뮬레이션 코드](simulation/README.md) · [실기 기록 분석 코드](evaluation/hardware/)
