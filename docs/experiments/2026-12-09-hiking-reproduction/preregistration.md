<!-- Author: Codex (IIC) -->
# 계단 상승 시험 사전등록

아래 설정은 신규 행렬을 실행하기 전에 고정했다. 원본 CSV 18행의 SHA-256은 d782a43f956b1d747ca31fe09753916f5bc1ea396cc21eb0fbd6eb5ef737ca39이다. 실행기가 생성하는 전체 설계(반복·시드·실제 y 포함)의 SHA-256은 **4ed7b0b6ffc87a9dba79c757e7d8b65b95558227e1d6202a58485b7b4dd5bd03**이다. 길이는 m, 속도는 m/s이다. 환경은 기존 LAB 전방 상승 계단, 폭 1.30, 적재물 없는 29축 데이터와 D435i 기하학적 깊이, 정책은 해시 검증된 Stair ONNX다. 매 조건의 제한 시간은 12 s, 초기 1 s 지령은 0, 나머지 지령은 표에 정한다. 매 후보 물리 스텝에 기존 guard를 적용한다. [기준 CSV](../2026-12-07-stair-policy/trials.csv) · [실행기](../../../simulation/policy/reproduction_matrix.py)

| 단계 | 고정 조건과 비교 방법 | 새 실행 수 |
|---|---|---:|
| M0 | CSV의 행 순서대로 18조건 각각 3회. 동일 초기화·속도·지형을 반복하며 각 결과를 역사적 1회와 대조한다. | 54 |
| M1 | rise 0.05/0.075/0.10/0.12/0.15, 4단, going 0.35, 접근 0.85, vx 0.50. 각 높이에서 시드 1000~1009로 초기 world y만 변화. | 50 |
| M2 | 과거 기준 상단 도달 높이 0.05와 중단 높이 0.15에서 going 0.35를 고정하고 1/2/4단을 비교한다. 4단으로 고정하고 going 0.25/0.30/0.35를 비교한다. 교점 (4, 0.35)은 높이·시드당 1개 실행. 접근 0.85, vx 0.50. M1과 같은 1000~1004 시드를 짝지어 5회씩 시험한다. | 50 |
| M3 | 기존 15 cm 거리·속도 조합 14개의 M0 원자료 42개 ID를 참조한다. M3 표는 원 실행을 가리키므로 전체 분모에서 다시 세지 않는다. | 0 |
| M4 | rise 0.05/0.15, 4단, going 0.35, 접근 0.85, vx 0.50, y=0. 각 높이에서 기준, reset 때 양 무릎 +0.020 rad, 깊이 이력 선택을 1 정책 tick 더 지연, 세 조건을 비교한다. 별도로 0.05 m 기준에서 상단 도달 후 정지 지령을 주고 연속 1 s의 안정화를 검사한다. | 7 |
| M5 | holdout는 새로운 rise 0.09, 4단, going 0.35, vx 0.50, 접근 0.85/1.05. 시드 2000~2002를 접근 거리별로 짝지었다. 설정과 시드는 튜닝에 사용하지 않는다. | 6 |

**초기 상태와 외삽 범위.** PROPOSED 초기 y는 공개 InstinctLab Parkour reset의 좌우 −0.10~+0.10 m uniform 범위 안에서 Python Random(seed).uniform으로 얻은 첫 표본이다. 이 시험에서는 방향·속도·자세를 고정하고 y만 바꾼다. 같은 시드의 서로 다른 조건끼리는 짝지은 관측이다. 각 시드에서 달라지는 실제 y가 설계와 manifest에 기록되며, 다른 변수에 대한 모집단 대표성은 UNKNOWN이다. 양 무릎 +0.020 rad는 저자 학습 설정의 joint offset ±0.15 rad 안에서 고른 단일 자세 민감도 조건이다. 저자 PLAY 설정은 관절 오프셋 0이며, 이 차이는 M0에서 도입하지 않는다. [reset 분포](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/source/instinctlab/instinctlab/tasks/parkour/config/parkour_env_cfg.py#L845-L875) · [저자 PLAY](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/source/instinctlab/instinctlab/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py#L131-L134)

**물리·센서 적합성.** 모델 발 충돌 외곽은 0.18 × 0.07 m로 등록한 모든 디딤면 길이와 폭보다 작다. 도달 가능한 완전한 발 디딤 여부는 관절·접촉과 종료 시각으로 평가한다. 깊이 지연 민감도는 공개 Stair env.yaml의 delayed_frame_ranges=[0, 1]을 근거로 같은 30 Hz 촬영본에서 이력 선택만 20 ms 늦춘다. 실제 USB 지연 실측치를 나타내지 않는다. 실제 신발·계단 마찰쌍, 카메라 장착/노이즈 오차의 분포 및 개별 기체 보정값은 UNKNOWN이다. 이 범위를 요구하는 물리계수·실측 오차 기반 paired 시도는 BLOCKED로 집계하며 필수 로그 누락 때문에 발생한 INVALID와 구분한다. 고정된 가상 센서와 이력 지연의 결측·가시성은 저장된 원자료로 평가한다. [센서 구현](../../../simulation/policy/stair_depth.py) · [검증 범위](hardware-audit.md) · [배포 설정 SHA-256](hardware-model.json)

**판정.** 일반 trial은 기존의 몸통 궤적·최근 양발 접촉·상단 유지 조건, 낙상 여부와 매 물리 스텝 한계를 사용한다. M4 정지는 도달 후 0 지령에서 상단, 양발 동시 접촉, 몸통 수평 속도 ≤0.10 m/s를 연속 1.0 s 유지하는 별도 PROPOSED 판정이다. 정책 미세조정 없이 최초 결과를 보존한다. 성공/유효 실패/INVALID와 시도하지 않은 BLOCKED를 따로 집계한다. M0의 세 번과 M3 재사용 행은 독립 확률 표본에 해당하지 않는다. [판정 구현](../../../simulation/policy/rollout.py)

**SIM 컨테이너 내부.** 저장소 루트에서 설계만 확인하려면 첫 명령을 사용한다. A2 확인 후 실행 명령에서 G1_SOURCE_COMMIT에는 실제 검사한 코드의 커밋, RUN_ROOT에는 새 raw artifact 루트를 지정한다. stages를 개별 실행할 때도 M0부터 순서대로 진행한다. M3에는 같은 루트의 M0 요약이 필요하다. stage 하위 경로가 이미 존재하면 중복 기록 방지를 위해 중단한다.

```bash
python3 simulation/policy/reproduction_matrix.py --plan
python3 simulation/policy/reproduction_matrix.py --stage all --output "$RUN_ROOT" --source-commit "$G1_SOURCE_COMMIT" --workers 2
```

각 단계의 _records에 실행 명령·검증 명령·stdout/stderr·판정, 단계 끝에는 stage-results.json이 남는다. 새 실행은 subprocess의 반환 코드와 check_episode의 수치 재계산을 모두 확인해야 유효하다. 최종 보고서가 성능 결론과 재현 범위를 기록한다.
