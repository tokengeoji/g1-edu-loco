<!-- Author: Codex (IIC) -->
# 공개 Stair 초기화에서 100회 PPO 추가학습

[PPO 50회 중간 보고](ppo-50.md) · [100회 기준선 비교·방향별 표와 학습 곡선](ppo-100.md) · [PPO 100 ONNX 패키지](stair-ppo100-onnx.zip) · [ONNX 검산 원장](onnx-parity.json)

[5·6.5 cm 상행의 첫 단 충돌, 발 궤적·깊이 입력 검산과 후속 100회 설정 제안](ascent-diagnosis/README.md)

100회에서 누적 전이는 1,136,443개, 업데이트당 평균은 11,364개였다. 안전 완주는 기준선 세 종과 PPO 50·100 모두 0/75였다. 고정 패널의 첫 단 충돌은 공개 정책 42건, PPO 50에서 31건, PPO 100에서 35건이었다. 150 ms 기준 하행 평균 통과 단수는 0.48 → 0.56 → 1.04단이었다. 같은 순서로 상행은 0.16 → 0.32 → 0.16단, 연속은 0.16 → 0.36 → 0.16단이었다. 5 cm 승급 패널에서 PPO 100은 하행 18/25건에 첫 안정 지지를 얻었고 상행·연속은 각각 0/25건이었다. 네 차례의 승급 판정에서 모두 5 cm를 유지했다.

10단 패널의 안전 완주는 PPO 50과 100 모두 0/50이었다. 하행 첫 단 충돌은 22/25에서 10/25로 줄었고 150 ms 평균 통과는 0.64단에서 2.28단으로 늘었다. 상행 첫 단 충돌은 두 정책 모두 10/25였으며 평균 안정 통과는 0.52단에서 0.16단으로 줄었다. 고정·10단 패널은 각 기하 조건을 한 번씩 측정했다.

동일한 안전 완주 수에서 150 ms 통과 단수 합이 34 대 31이었던 PPO 100을 내보냈다. 고정 75레인에서 얻은 256개 실제 입력과 29축 행동으로 결합 모델과 분할 Encoder·Actor를 확인했다. 두 방식 모두 PyTorch CPU 대비 최대 절대 오차는 1.401e-6, 평가 당시 GPU 행동 대비 1.490e-6으로 허용치 1e-5를 만족했다. 패키지 SHA-256은 `f432884b08ba4dcf1b0daa4f33279887436db61b184e33970bedd1937a0714ce`이다.

Critic 전용 20회 동안 Actor·Depth Encoder·탐색분산이 동결됐고, 100회 전체에서 체크포인트 간 파라미터 연속성을 확인했다. 100회차 가중 앵커 손실은 0.004496, 정책 손실은 −0.006689로 비율은 67.22%였다. 미니배치 손실의 절댓값을 먼저 평균한 분모로는 35.48%였다. 10 cm 감쇠는 발동하지 않았다. Docker 안에서 관련 회귀 테스트 80개를 통과했다. Sim PC MuJoCo 검증은 요청에 따라 보류했다.

RTX A6000 Isaac Lab 컨테이너에서 `fed16a6`의 안정 지지 보상으로 새 실행을 시작했다. 실행 디렉터리는 `/workspace/runs/g1-stable-step-100`이다. 공개 ONNX와 설정 파일의 SHA-256, seed 31001, 75레인, Critic 단독 20회, 앵커 계수 0.02를 실행 manifest에 고정했다. 10 cm 단계부터 계수 0.01을 적용한다. 5 cm에서 시작해 25회마다 독립 장면에서 승급을 판정한다.

고정 평가는 코스별 5개 높이 × 5개 디딤판 깊이, 합계 75조건이다. 승급 평가는 해당 높이에서 코스별 5개 깊이 × 5개 출발 오프셋, 합계 75조건이다. 10단 장거리 평가는 상행·하행 각각 25조건이다. 각 패널의 한 시행에 기존 40 ms 순차 지지와 신규 150 ms 안정 지지를 동시에 적용한다. 첫 단 충돌은 첫 디딤판 충돌 또는 하행 출발면 첫 모서리 ±2 cm 충돌이다. 원본 기록에는 두 충돌의 건수를 구분한다. 안전 완주는 기존의 엄격한 종료 판정으로 측정한다.

최고 정책은 세 패널을 모두 실행하는 50회와 100회 중 고른다. 고정 75조건에서 안전 완주가 많은 순, 150 ms 기준 통과 단수 합이 큰 순, 첫 단 충돌이 적은 순이며 동률이면 앞선 업데이트를 선택한다. 고정 평가의 실제 입력과 GPU의 29축 평균 행동을 시작 시점과 시뮬레이션 시간 1초 간격으로 보관한다. 선택한 체크포인트를 결합 ONNX 및 분할 Encoder·Actor ONNX로 내보내고 동일 입력의 PyTorch CPU·실행 당시 GPU 출력과 비교한다. 최대 절대 오차 허용치는 1e-5다.

세 기준선은 1단계에 기록한 원본 물리 틱으로 150 ms 순차 지지를 재집계했다. 각 발·지면의 수직 하중, 압력 중심, 법선 하중 가중 물질점 접선속도로 같은 안정 지지 판정기를 구동했다. 영구 보존된 기존 40 ms 단수, 충돌, 종료 원인과의 대응을 시행별로 검증했다. [기준선 225개 시행](baselines.json) · [재집계 코드](replay_baselines.py)

첫 업데이트 후 동결 상태인 공개 Actor로 고정 패널을 독립 재실행했다. 초기 깊이 이력, 종료 원인, 첫 단 충돌, 40 ms·150 ms 단수, 안전 완주가 모두 기존 공개 정책 기록과 75/75건 일치했다. 이때 기록한 258개 실제 정책 입력에서 내보내기 사전 점검의 GPU 행동 대비 최대 오차는 1.91e-6이었다. [공개 정책 대조 결과](public-control.json)

**Isaac Lab 컨테이너 내부**에서 첫 50회를 실행하고 엄격 패널과 학습 로그를 판독한다.

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1
RUN=/workspace/runs/g1-stable-step-100
EXP=docs/experiments/2026-12-13-stable-100
/isaac-sim/python.sh simulation/isaaclab/stair_train.py --stable-step --official-init \
  --headless --enable_cameras --num-envs 75 --updates 50 --critic-warmup-updates 20 \
  --official-anchor-coef 0.02 --high-rise-anchor-coef 0.01 --output "$RUN"
/isaac-sim/python.sh "$EXP/summarize.py" "$RUN" 50 "$EXP"
```

**Isaac Lab 컨테이너 내부**에서 50회 판독 후 같은 설정과 체크포인트로 재개한다.

```bash
/isaac-sim/python.sh simulation/isaaclab/stair_train.py --stable-step --official-init \
  --headless --enable_cameras --num-envs 75 --updates 100 --critic-warmup-updates 20 \
  --official-anchor-coef 0.02 --high-rise-anchor-coef 0.01 --output "$RUN" --resume
/isaac-sim/python.sh "$EXP/summarize.py" "$RUN" 100 "$EXP"
ORT_LIB=/workspace/runs/isaac-g1-official-stair-ft-v1/verification/ort-lib
PYTHONPATH=".:$ORT_LIB" /isaac-sim/python.sh "$EXP/export_best.py" "$RUN" "$RUN/best-onnx"
```
