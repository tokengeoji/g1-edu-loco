# Material Stair의 지지발 발목 보상과 구동 관성 시험

공식 가중치 계보의 Material PPO 309를 복원하고 실제 학습 주행 75개, 전이 13,810개를 두 분기에 동일하게 사용했다. 발목 각도가 가동 범위 양 끝의 5%에 들거나 속도가 상한의 80%를 넘을 때 커지는 기존 위험도를 유지했다. 처리군에서는 각 발이 윗면에서 체중의 10% 이상을 지지하는 모든 단에서 이 위험도를 반영했다. 감마 1, GAE λ 0.95, 기록된 속도 지령·시야·관절 명령·가치 추정·행동 로그확률과 엄격한 물질점 미끄럼 판정은 양쪽에서 동일했다.

실제 비용이 추가된 주행은 내리막 3/75건이었다. 물리 72틱에서 추가된 비용 −0.0143701이 행동 보상 9행, 이점 추정 602행, 가치 목표 493행에 영향을 줬다. 원래 지급된 발목 항과 GAE를 먼저 재현했다. 두 분기 모두 같은 부모의 Actor·인코더·Critic·탐색 분산과 Adam 모멘트를 사용했다. CPU 미니배치 시드 73001과 학습률 4.6875×10⁻⁷을 고정해 거절 없이 20스텝씩 업데이트했다. 첫 미니배치에서 정책 기울기 차이의 L2 노름은 0.02371로, 대조군 노름의 0.0953%였다. [학습 입력·최적화 결과·150개 평가 행](ankle-ppo-pair.json)

| 고정 모델, 동일 시드·출발 상태 | 첫 계단 접촉 / 시도 | 첫 접촉 충돌 / 시도 | 최종 발 측면 충돌 | 신체 충돌 | 지지발 미끄럼 | 안전 완주 / 시도 |
|---|---:|---:|---:|---:|---:|---:|
| 기존 지지면 보상 | 75/75 | 45/75 | 62 | 4 | 9 | 0/75 |
| 모든 지지면 발목 보상 | 75/75 | 41/75 | 66 | 3 | 6 | 0/75 |

오르기·내리기·연속의 첫 충돌은 14→11, 20→20, 11→10건이었다. 각각 25회 시행했다. 대조군에서만 첫 충돌한 조건은 7개, 처리군에서만 첫 충돌한 조건은 3개였다. 평균 리턴은 −3.5234에서 −3.4863으로 변했다. 한 시드의 75조건에서 안전 완주는 증가하지 않았다. 두 고정 모델 모두 기존 PhysX 관성·기존 리셋과 동일한 명령 시간표로 평가했다.

두 분기의 체크포인트는 각각 18,614,028바이트였다. 지정한 비공개 Drive 폴더에서 서로 다른 두 파일의 크기·SHA-256·상위 폴더·소유자 단독 권한을 재확인했다. 원격 검증 기록은 Isaac 호스트의 `/workspace/runs/stair-material310-ankle-dynamics-20261213/paired-update/experimental-drive-verified.json`이며 기록 파일의 SHA-256은 `01e3529b0ed9b06d773dd37826c2fef646b501fa81de16d67c1307830a88f1ee`다.

## 재현

Isaac 컨테이너에서 `G1_STAIR_SAFE_FINISH=1`, `G1_STAIR_COMMAND_PROTOCOL=operator-clock-v1`, `G1_STAIR_LANE_LAYOUT=legacy`, `G1_STAIR_MATERIAL_PHASE=1`, `G1_STAIR_SLIP_ESTIMATOR=material-displacement-v2`를 설정한다. 수집에 실제 사용한 PPO 배치를 `$trial/rollout-0310.npz`에 보존한다. 부모와 배치 및 원시 기록 SHA-256은 평가 JSON에 있다. 아래 명령은 새 실험 경로만 사용한다.

```bash
/isaac-sim/python.sh -m simulation.isaaclab.stair_official_reward_ab \
  --training "$material_training" --output "$trial" --parent "$parent_309" --rollout 310
/isaac-sim/python.sh -m simulation.isaaclab.stair_official_reward_ab \
  --training "$material_training" --output "$trial" --fit --all-support-ankle --device cpu
PYTHONPATH="$PWD" /isaac-sim/python.sh \
  docs/experiments/2026-12-13-isaac-optimizer-migration/grade_ankle.py "$trial" --run
```

## 학습에만 배포본 관성 적용

명목 관성 `G1_STAIR_ARMATURE=asset`와 학습 프로필 `G1_STAIR_TRAIN_ARMATURE=release-v1`을 함께 설정한다. 물질점 안전 판정, 명령 시계와 레인 배치는 위와 같다. 새 출력의 manifest에 프로필·부모 회차·SHA를 기록한다. 부모 세션, 예약된 검증 및 백업 스케줄의 위치는 분리된다.

```bash
/isaac-sim/python.sh -m simulation.isaaclab.stair_material_phase --training-armature-only \
  --source-training "$material_training" --checkpoint "$material_parent" --sha256 "$parent_sha256" \
  --model /workspace/stair-model --output "$new_trial/training"
```

생성한 단계의 `startup_command`와 같은 환경변수로 실행한다. 실제 Isaac 3레인에서 학습과 재수집, 같은 프로세스의 커리큘럼 평가, 다음 학습, 별도 프로세스의 평가를 시험했다. PhysX에서 읽은 값은 학습 중 각 레인 29/29축이 배포본과 일치했고, 고정 평가에서는 각 레인 29/29축이 원래 자산값과 일치했다. 500 Hz 명시적 PD와 목표 변화율 제한을 유지했다. 접지 리셋은 별도 비교였다. [PhysX 읽기·단계 준비 근거](training-armature-switch.json) · [관성·접지 리셋의 독립 시험](ankle-dynamics.json)

## 학습 시 관성만 변경한 PPO 310→311 시험

동일한 물질점 판정 PPO 310(8c6d39fc…)에서 기존 자산 관성의 보존된 학습과 배포본 관성을 적용한 별도 학습을 비교했다. 각각 75회, Adam 20스텝을 수행했다. 에피소드를 끝까지 수집한 결과 전이는 16,864개와 13,404개였고 학습 중 완주는 모두 2/75였다. 관성 변경 시 PhysX에서 75레인 각각 29축을 읽어 배포본 값을 확인했다. 두 학습의 초기 자세·지형·몸 상태와 명령은 75/75 일치했다. 역사적 대조와 새 실행의 첫 깊이 영상은 50/75만 일치했고 샘플 관절 명령의 최대 차이는 0.00762였다.

고정 모델 평가는 동일한 코드·명목 자산 관성·시드 31001로 진행했다. 초기 자세·몸 상태·깊이 영상·명령은 75/75 일치했다. 자산 관성으로 학습한 모델과 배포본 관성으로 학습한 모델의 첫 단 도달은 각각 75/75와 74/75, 첫 접촉 충돌은 전체 시도 기준 47/75와 41/75, 도달 기준 47/75와 41/74였다. 오르기·내리기·연속 코스의 충돌은 각 25회 중 13→11, 21→19, 13→11이었다. 전체 측면 충돌은 63→60건, 지지발 미끄럼은 8→10건, 경로 이탈은 0→1건, 몸 충돌은 4→4건이었다. 안전 완주는 둘 다 0/75였다. 한 쌍의 학습 결과이고 학습 초기 영상과 전이 수에 차이가 있어, 관성 변경만으로 이 결과가 생겼다고 판정할 수 없다. 비교는 한 업데이트에서 종료했다. [체크포인트·29축 관성·원시 기록·비공개 백업 검증](armature-native-311.json)
