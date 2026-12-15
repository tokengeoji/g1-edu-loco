<!-- Author: Codex (IIC) -->
# 무작위 속도와 첫 단 진입 판단 시험 조건

Isaac Lab RTX A6000 컨테이너에서 저자 Stair 행동 정책·깊이 인코더를 추가 학습해 온 주 실행을 사용한다. 고정 정책 시험은 PPO 225 체크포인트 하나에서 진행한다. 주 학습은 비공개 Drive에서 검증한 PPO 230 체크포인트에서 행동 정책·인코더·가치함수·탐색 분산·Adam·난수 상태를 모두 복원한다. [기존 실행과 초기 ONNX 검증](../2026-12-11-official-stair-finetune/README.md)

## 속도와 관측

- 각 주행과 각 전진 구간에 0.25–0.50 m/s 균등분포에서 속도 목표를 독립적으로 뽑는다. 한 목표를 0.8초 유지하고 다음 목표로 0.5초간 부드럽게 바꾼다. 원래 조작자의 정지·전진 시간표와 종료 시간은 비교군끼리 같다. 정지 구간에는 지령이 0이다. 학습 중에는 PPO 시드와 새 수집 회차로 다시 추출한다. 검증은 시드 31001, 속도 추출 번호 0을 고정한다. 결정 시점에 실제로 적용된 속도는 지령을 줄이거나 보류한 만큼 달라질 수 있다.
- 고정 정책의 75개 조건은 진행 방향 디딤 깊이 25·26·27.5·29·30cm, 단높이 5·6.5·10·15·20cm, 오르기·내리기·연속의 조합이다. 폭 1.30m, 한 방향 4단, 기존 정지·지지·충돌·미끄럼·경로·자세·관절 기준을 쓴다. 고정 정책은 조건당 1회씩 평가한다. 학습 시에는 같은 조건에 기존 출발 거리 무작위화도 적용한다.
- 진입 판단은 30 Hz의 전체 36×64 스테레오 깊이 영상, 카메라 장착 보정, 몸통의 중력 방향·각속도, 몸통 기준 양발의 상대 위치와 자세를 쓴다. 계단 도면이나 코스 ID, 월드 좌표, 표면 이름, 실제 접촉 예정 지점은 진입 판단에 전달하지 않는다. 시뮬레이터의 알려진 지형은 광학 오차의 사후 계산과 물리 채점에 사용한다. 몸통 기준 발 자세는 Isaac 링크 자세 사이의 상대 변환으로 얻는다. 실제 로봇에서 이 값을 얻는 관절 운동학 및 기구 오차는 이 실험의 측정 범위 밖이다.
- 50 Hz 제어기는 매번 실제 전진·횡이동·회전 지령을 원래의 29관절 Stair 행동 정책에 입력한다. 관절 목표와 2ms 물리 제어 및 안전 감시는 전진 보류 중에도 계속된다. 관절을 강제로 잠그거나 발 목표를 덮어쓰는 제어는 사용하지 않는다.
- 첫 단 지지의 독립 검증은 물리 접촉 기록에서 해당 단의 같은 발에 체중의 10% 이상이 실리고 접선 속도가 0.20 m/s 이하인 지지가 40ms 지속됐는지를 검사한다. 지령을 줄여 첫 단까지 가지 못한 경우도 전체 시행에 포함한다. 완주는 각 단의 순차 지지, 경로와 균형, 충돌·미끄럼·관절 안전, 도착 후 양발 1초 안정 정지를 모두 요구한다.

## 기록과 재현

각 주행의 요청 지령, 행동 정책에 들어간 실제 지령, 진입 단계와 보류 사유를 활동 중인 모든 정책 시점에 저장한다. 원시 아카이브에는 깊이·몸 상태, 접촉점, 발별 하중, 안전 종료 사유가 있다. 비교 프로그램은 요약 전에 체크포인트와 원시 데이터의 SHA-256, 시드에서 재생성한 요청 지령, 행동 입력의 지령 3개, 회차와 조건 수를 대조한다. [속도 생성과 입력 연결](../../../simulation/isaaclab/stair_random_command.py) · [원시 기록 채점](../../../simulation/isaaclab/stair_entry_evaluation_score.py)

**A6000 Isaac 컨테이너 안, 저장소 루트**

```bash
export G1_STAIR_SAFE_FINISH=1 G1_STAIR_COMMAND_PROTOCOL=operator-clock-v1 G1_STAIR_LANE_LAYOUT=legacy
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
training=/workspace/runs/isaac-g1-official-stair-ft-v1/training
digest=e6536b062a775929147fca5c50a9c9b6e6919dd2d9c21ee2dea32f9a6ed47b1f
out=/workspace/runs/isaac-g1-random-entry-0225-reproduction
for arm in fixed random-speed-v1 random-speed-entry-v1 random-speed-entry-v2 random-speed-entry-v3
do
  /isaac-sim/python.sh -m simulation.isaaclab.stair_entry_evaluation \
    --arm "$arm" --update 225 --seed 31001 --rollout 0 \
    --checkpoint "$training/trace-checkpoints/$digest.pt" --sha256 "$digest" --output "$out/$arm" || exit 1
done
```

재실행 시에는 새 출력 경로를 사용한다. 주 학습의 활성화 기준 체크포인트를 `training/training-command-curriculum.json`에 저장한다. 기존 고정 속도의 정기 평가와 새 무작위 속도·준비 판단 정기 평가를 각각 저장하며 새 방식은 전환 부모, 첫 PPO 업데이트, 이후 5회차 간격으로 같은 검증용 속도열을 사용한다. [훈련 코드](../../../simulation/isaaclab/stair_train.py)

기존 강건성 검증을 통과한 모델도 최종 완료 처리 전에 활성화된 진입 규칙으로 두 개의 새 속도 시드(31002·31003)를 각각 75개 조건에 적용한다. 두 패널 모두 안전 완주를 충족한 동일 체크포인트를 완료 모델로 기록한다.

결측 처리 수정 전의 두 소스와 재생 프로그램을 바이트 단위로 복원할 수 있다. 아래 명령은 새 임시 디렉터리에서 복원한 후 해시를 출력한다. 원시 영수증의 `old_source_sha256`·`replay_code_sha256`과 대조할 수 있다. [재생용 소스 패치](causal-replay-sources.patch) · [대조 결과](ordinal-dropout-causal-replay-225.json)

**A6000 Isaac 컨테이너 안, 저장소 루트**

```bash
review_dir=$(mktemp -d)
mkdir "$review_dir/native-225-source"
patch -d "$review_dir" -p0 < docs/experiments/2026-12-12-isaac-random-entry/causal-replay-sources.patch
sha256sum "$review_dir/replay_dropout.py" "$review_dir"/native-225-source/*.py
```

233회차의 추가 검증은 훈련과 다른 전진 속도열을 쓰기 위해 평가 시드 31002를 지정했다. 같은 75개 계단 치수와 고정 가중치로 실행한다. 아래 명령에서 출력은 비어 있는 새 디렉터리로 지정한다. 양발 충돌 예측 비교는 위의 225회차 명령에서 별도로 `--arm ascent-foot-sweep-eval`을 사용할 수 있다.

```bash
digest=458da1a64ebcb6500e86d83e3daf01c5a669b1d8ba482720095626b89ecfde4c
/isaac-sim/python.sh -m simulation.isaaclab.stair_entry_evaluation \
  --arm random-speed-entry-v3 --update 233 --seed 31002 --rollout 0 \
  --checkpoint "/workspace/runs/isaac-g1-official-stair-ft-v1/curriculum-handover-v3/$digest.pt" --sha256 "$digest" \
  --output /workspace/runs/isaac-g1-random-entry-0233-seed31002-reproduction/random-speed-entry-v3
```
