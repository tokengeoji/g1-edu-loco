# 285회차 물질점 미끄럼 판정 후속 학습

원본 공식 학습 PPO 285의 고정 정책에서 허용치를 넘긴 주행이 안전 완주로 기록됐다. 후속 실행은 같은 체크포인트에서 지지발 속도의 계산만 `material-displacement-v2`로 전환한다. 양발을 각각 2 ms마다 추적하며 10% 체중 하중, 0.06 m/s 속도 바닥값, 20 ms 연속 시간, 9 mm 연속 거리, 1초 창의 13 mm 초과 거리 기준을 사용한다. 판정 시점까지의 접촉에 대한 종료·유효한 지지·미끄럼 보상에서 같은 표면 물질점의 이동을 사용한다.

초기 정책·깊이 인코더·가치함수·탐색 분산·Adam 상태 및 CPU와 CUDA 난수 상태는 원본 체크포인트를 다시 읽어 텐서별로 일치함을 확인했다. 후속 실행은 PPO 285, Adam 5,678회, 전이 3,240,412개에서 이어진다. 학습 및 정규 검증 폭은 75이며 무작위 속도·진입 v3, 대칭 방향 보상, 시드 31001, 기존 레인 배치를 사용한다. [체크포인트 계보와 코드 해시](provenance.json)

원래 보행 기준은 `impact-free-balanced-route-slip-v3`, 후속 판정은 `impact-free-balanced-route-slip-material-v4`다. 후속 실행의 평가·마일스톤·판정 감시 기록은 독립 출력 디렉터리에 쌓인다. 초기화 검증에는 원본 0·1회차 체크포인트와 그 당시 판정 버전으로 봉인한 평가 영수증 사본을 사용한다. 285회차 가중치는 후속 규칙으로 커리큘럼 기준선과 정규 기준선을 새로 평가한다. 각 평가의 코스 명세, 각 레인의 지지 기록 및 후속 체크포인트가 같은 규칙을 명시한다.

재현에는 기본 리비전 `5da275e0c32e6fe034f1859527ee3c4e91bb6268`과 [실행한 패치](runtime.patch)를 사용한다. Isaac 컨테이너의 해당 체크아웃에서 다음 명령을 실행한다. `--output`에는 새 후속 디렉터리를 지정한다. 이미 준비된 후속 디렉터리에서는 마지막 학습 명령만 사용한다.

```bash
export G1_STAIR_SAFE_FINISH=1 G1_STAIR_COMMAND_PROTOCOL=operator-clock-v1 G1_STAIR_LANE_LAYOUT=legacy
export G1_STAIR_SLIP_ESTIMATOR=material-displacement-v2 G1_STAIR_MATERIAL_PHASE=1
source_run=/workspace/runs/isaac-g1-official-stair-ft-v1
successor=/workspace/runs/isaac-g1-official-stair-ft-v1-material-v2/training
/isaac-sim/python.sh -m simulation.isaaclab.stair_material_phase \
  --source-training "$source_run/training" \
  --checkpoint "$source_run/health-incidents/0fcc64f148bc88206a9f/investigation/continuity/ppo-285.pt" \
  --sha256 11805faf272f73d949e6c8c18b44f4b96b3e78069f21555a0a5c87b5edbc611d \
  --model /workspace/stair-model --output "$successor"
/isaac-sim/python.sh -u simulation/isaaclab/stair_train.py --headless --enable_cameras \
  --device cuda:0 --until-complete --eval-every 5 --vary-training-approach --interleave-partial-checks \
  --model /workspace/stair-model --seed 31001 --output "$successor" --num-envs 75 --resume --live-port 8766
```

준비 도구는 부모 체크포인트와 초기화 영수증의 SHA-256을 확인한다. 새 부모 저장 파일을 다시 읽어 학습할 파라미터와 Adam·탐색 상태를 검증한 뒤에만 출력 디렉터리를 게시한다. 활성 판정과 지령·방향 보상·부모 상태가 일치해야 학습을 이어간다. 원래 판정과 후속 판정의 환경에서 각각 미끄럼·감시·계보 단위 시험 17건이 통과했다.

실제 후속 실행에 사용한 코드에서 Isaac Lab 회귀 시험 165건이 모두 통과했다. 원래 판정과 후속 판정의 비교에는 각 실행이 봉인한 500 Hz 접촉 기록을 사용한다. [접촉점 재검증 도구](online.py)

## 새 판정으로 다시 주행한 285회차

새 75조건 평가에서 첫 계단에 도달한 주행은 52/75, 첫 접촉 충돌은 전체 28/75(접촉한 주행 중 28/52), 첫 단 안정 지지는 18/75였다. 네 단을 밟고 안전하게 정지한 주행은 내리기 2/25, 오르기 0/25, 연속 0/25였다. 5 cm·26 cm 오르막에서는 첫발이 부딪혀 안정 지지·4단 상승·안전 완주가 각각 0/1이었다. 75개 레인의 원시 접촉·발 자세로 활성 판정기를 다시 계산했다. 안전 완주 두 건의 마지막 양발 지지는 1.280초와 1.344초였다. [조건별 원시 재검증](online-curriculum-285.json)

이전 고정 평가와 외부 속도 지령(두 주행이 모두 살아 있는 50 Hz 구간 15,801개), 코스, 초기 관절·몸통·양발 상태가 75쌍 모두 일치했다. 이전 데이터에서 완주로 기록된 슬롯 4와 64 중 물질점 재채점을 통과한 것은 슬롯 4였다. 실제로 다시 돌린 결과 슬롯 4는 하강 미완료였고, 슬롯 64와 70에서 새 궤적이 안전 완주했다. [동일 출발 비교](paired-285.json) · [이전 궤적의 재채점](../contacts.md)

고정 시각표·고정 속도의 정규 75조건에서는 원래 285회차의 첫 접촉 충돌이 49/75, 안전 완주가 0/75였다. 새 판정으로 두 번 실제 반복했을 때 각각 첫 접촉 충돌 51/75, 안전 완주 0/75였다. 첫 단 안정 지지는 각각 11/75와 13/75였다. [기존 결과](legacy-nominal-285.json) · [첫 새 판정](online-nominal-285.json) · [독립 반복](online-nominal-repeat-285.json)

## 첫 PPO 업데이트 후 고정 정책 평가

286회차는 새 판정으로 학습 전이 15,367개와 Adam 20회를 반영했다. 학습 중 샘플링한 주행은 안전 완주 1/75, 평균 리턴 −3.534였다. 업데이트 가중치를 고정하고 이전과 같은 75개 조건·시드 31001·외부 속도 지령으로 평가한 결과는 다음과 같다. [원시 물질점 재검증 및 조건별 결과](online-curriculum-286.json)

| 지표 | 285회차 | 286회차 |
|---|---:|---:|
| 첫 계단 접촉 | 52/75 | 48/75 |
| 첫 접촉 충돌 | 28/75 (접촉 중 28/52) | 17/75 (접촉 중 17/48) |
| 첫 단 안정 지지 | 18/75 | 25/75 |
| 안전 완주 | 2/75 | 2/75 |
| 5 cm·26 cm 오르막의 첫 단 안정 지지·4단 상승·안전 완주 | 각 0/1 | 각 0/1 |
| 전체 발 측면 충돌·과도한 미끄럼·시간 초과·관절 한계 | 40·22·6·4 | 35·22·9·5 |
| 평균 평가 리턴 | −3.331 | −3.256 |

286회차의 안전 완주는 6.5 cm 내리막 두 건이었다. 디딤 깊이 25 cm와 30 cm에서 네 단을 순서대로 딛고 각각 1.248초와 1.382초 양발 정지를 유지했다. 첫 접촉 충돌은 감소했지만 이 1회 평가에서 도달 수도 감소했고, 안전 완주 수는 같았다. 오르막·연속 코스 안전 완주는 모두 0/25였다.
