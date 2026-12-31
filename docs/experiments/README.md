<!-- Author: Codex (IIC) -->
# 실험 문서

[연구 개요](../../README.md) · [학습과 알고리즘](../learning.md) · [검증 방법](../../evaluation/README.md) · [Google Drive 자료실](../records.md)

과거 보고서의 장비별 주소와 계정 경로는 제거하거나 일반화했다. 셸 예시의 환경 변수는 당시 장비 이름을 대신한다. 이 문서에서 연결하는 보관본의 해시와 측정 수치는 각 실험 시점의 기록이다.

## 2026년 12월 30~31일 · 실기와 적응 학습

| 확인하려는 내용 | 기록 |
|---|---|
| 실제로 어디에서 균형을 잃었나? | [실기 영상과 관절 CSV](2026-12-30-pc2/replay.md) · [영상 관찰과 제어 시각](2026-12-30-pc2/video-review.md) · [스윙 궤적·걸림·학습 보상 재분석](2026-12-30-pc2/gait-clearance-audit.md) |
| 어떤 관절이 한계를 넘었나? | [인계 기록](2026-12-30-pc2/README.md) · [최근 7건](2026-12-30-pc2/latest_by_axis.csv) · [전체 22건](2026-12-30-pc2/all_by_axis.csv) |
| 모의시험은 실기와 얼마나 달랐나? | [자세와 하중](2026-12-30-pc2/transfer.md) · [송신 간격](2026-12-30-pc2/slew_comparison.csv) · [인계 조건](2026-12-31-b0-adaptation/handoff.md) |
| 기존 모델과 적응 후보의 차이는? | [고정 자세](2026-12-31-b0-adaptation/README.md) · [F200 제거](2026-12-31-f200-ablation.md) · [기존 보행 보존](2026-12-31-b0-adaptation/retention.md) |
| 출발과 첫 단에서 무엇이 달라졌나? | [정지 하중](2026-12-31-b0-adaptation/stance.md) · [첫 단 접근](2026-12-31-b0-adaptation/approach.md) · [시차](2026-12-31-b0-adaptation/response.md) · [발목 응답](2026-12-31-b0-adaptation/balance.md) |

## 12월 19~29일 · 10단 검증과 전환

- **학습 추이** — [GPU별 54개 검증표](2026-12-27-stairs/checkpoints.md) · [두 서버 실행과 로컬 PPO](2026-12-27-stairs/three_runs_20261229.md) · [수치 검산](2026-12-27-stairs/three_runs_tables_20261229.md)
- **정책과 실패 원인** — [관절·지지 분석](2026-12-27-stairs/README.md#실패-분석) · [관절 안전성](2026-12-27-stairs/joint_safety_20261229.md) · [보정과 제어 분리](2026-12-27-stairs/stop_reference_20261229.md)
- **제어 전환** — [보행 중 전환](2026-12-27-stairs/handoff_50cm_20261229.md) · [정지 후 전환 1차](2026-12-27-stairs/stop_switch_v1_20261229.md) · [2차](2026-12-27-stairs/stop_switch_v2_20261229.md) · [3차](2026-12-27-stairs/stop_switch_v3_20261229.md) · [센서 지연](2026-12-27-stairs/pc2_stairs_20261229.md)
- **목표 계단** — [12월 24일 18 cm](../../evaluation/local_mujoco/results/2026-12-24-eng5-18cm/README.md) · [속도 비교](../../evaluation/local_mujoco/results/2026-12-24-eng5-speed/README.md) · [U200 재개](2026-12-23-stair-training/README.md)
- **환경 비교** — [혼합 계단](2026-12-21-stair-training.md) · [10단 학습](2026-12-21-gpu1-hiking18.md) · [깊이 주기](../../evaluation/local_mujoco/results/2026-12-21-verification/README.md) · [배포 후보 검증](../../evaluation/local_mujoco/results/2026-12-19-gate/README.md)

<details>
<summary>12월 12~17일 · Isaac Lab, 훈련 이관과 정체 구간</summary>

- [학습 환경](../g1-stair-environments-2026-12-17.md) · [17일 결과](2026-12-17-stair-training/server-evaluations.csv) · [고정 4단](2026-12-15-gpu0-17x33/README.md) · [혼합 계단](2026-12-14-mixed-350/) · [순차 훈련](2026-12-14-sequential-stairs/)
- [훈련 준비](2026-12-13-isaac-readiness/README.md) · [optimizer 이관](2026-12-13-isaac-optimizer-migration/README.md) · [동결 대조군](2026-12-13-isaac-native-optimizer-frozen/README.md) · [1차](2026-12-13-isaac-round1/README.md) · [2차](2026-12-13-isaac-round2/README.md) · [3차](2026-12-13-isaac-round3/README.md)
- [안정 지지](2026-12-13-stable-step/README.md) · [U100과 ONNX](2026-12-13-stable-100/README.md) · [국면별 복구](2026-12-12-isaac-plateau-recovery/README.md)
- [계단 진입](2026-12-12-stair-entry/README.md) · [초기 위치](2026-12-12-isaac-random-entry/README.md) · [접근 속도](2026-12-12-isaac-approach-speed/README.md) · [횡방향 흔들림](2026-12-12-isaac-straight-sway/README.md) · [착지 미끄러짐](2026-12-12-isaac-landing-slip/README.md)

</details>

<details>
<summary>11월 23일~12월 11일 · 센서, 원본 정책과 초기 학습</summary>

- [공개 정책 미세조정](2026-12-11-official-stair-finetune/README.md) · [PPO94](2026-12-11-mujoco-ppo94/README.md) · [한 단 안전 기준](2026-12-11-stair-safe-step/README.md)
- [Isaac Lab PPO](2026-12-10-isaaclab-ppo/README.md) · [시범 데이터](2026-12-10-stair-demonstrations/README.md) · [훈련 준비](2026-12-10-stair-rl-prep/README.md) · [연속 보행](2026-12-10-continuous-stairs/README.md) · [하행](2026-12-10-stair-descent/README.md)
- [저자 환경 재검산](2026-12-10-native-recheck/README.md) · [원본 재현](2026-12-09-hiking-reproduction/README.md) · [수집 자료](2026-12-09-hiking-data-collection/README.md) · [원본 관절 한계](2026-12-07-paper-original/) · [초기 계단 정책](2026-12-07-stair-policy/README.md)
- [평지 시뮬레이션](2026-12-03-mujoco-teleop/) · [RL Gym](2026-12-03-g1-rlgym-smoke/) · [실기 텔레옵](2026-11-23-teleop/README.md) · [전방 컬러 영상](2026-11-23-front-rgb/README.md) · [보행 연구 노트](locomotion-notes.md)

</details>
