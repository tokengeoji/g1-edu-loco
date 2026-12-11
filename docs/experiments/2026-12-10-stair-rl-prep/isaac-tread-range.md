<!-- Author: Codex (IIC) -->
# 디딤 깊이 25–30cm 계단 PPO

디딤 깊이는 진행 방향에서 인접한 단 앞모서리 사이의 수평 거리다. 75개 병렬 환경에 디딤 깊이 25·26·27.5·29·30cm, 단높이 5·6.5·10·15·20cm, 오르기·내리기·연속 오르내리기의 모든 조합을 한 번씩 배정한다. 계단 좌우 폭은 1.30m다. 각 환경이 생성한 충돌 형상의 단높이·디딤 깊이·좌우 폭을 측정해 기록한다.

기존 35cm 학습에 이어 디딤 깊이 25–30cm에서 학습한 체크포인트로 20cm 단높이를 추가한 실행을 시작한다. 정책, 가치함수, 탐색 분산, Adam 상태와 난수 상태를 이어받고, 최초 체크포인트와 누적 학습량을 실행 기록에 남긴다. 새 단계 첫 평가에서 같은 모델을 새 치수와 충돌 기준으로 다시 시험한다.

**Isaac 시뮬레이터 컨테이너 내부**에서 고정해 둔 원본 체크포인트와 새 출력 경로를 지정한다.

```bash
/isaac-sim/python.sh -u simulation/isaaclab/stair_train.py \
  --headless --enable_cameras --device cuda:0 --num-envs 75 \
  --until-complete --eval-every 5 --approach-teacher \
  --phase-checkpoint /workspace/runs/isaac-stair-tread25-30-rise20-v3/phase-parent.pt \
  --output /workspace/runs/isaac-stair-tread25-30-rise20-v3/training
```

## 성공 판정

물리 스텝마다(2ms) 발 이외 부위에 계단이나 바닥의 접촉력이 발생하거나, 발이 수직면이나 모서리와 충돌하면 해당 에피소드를 실패 처리한다. 발의 지지 접촉에는 윗면을 향하는 접촉 법선 기준을 적용한다. 몸통과 두 발의 경로 이탈, 낙상, 몸통 기울기 한계 초과, 관절 한계 초과도 실패다. 균형 판정은 몸통의 위쪽 축과 세계 수직축의 내적이 0.8 이상이어야 한다. 각 단에서 순서대로 지지를 확인한 뒤 도착 구역에 양발로 1초간 안정적으로 정지해야 성공으로 집계한다.

최종 검증에는 학습에 사용하지 않은 26.5·28.5cm 디딤 깊이와 변형된 시작 자세를 포함한다. 고정 정책 하나로 105개 조합을 각 32회, 총 3,360회 시험해 모두 통과해야 완료된다. [체크포인트 기록](isaac-reliability/latest-checkpoint.json)
