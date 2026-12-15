<!-- Author: Codex (IIC) -->
# 공개 Stair 초기화에서 100회 PPO 추가학습

[PPO 50회 중간 실측 보고](ppo-50.md)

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
