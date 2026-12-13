# PPO 314에서 같은 실제 표본으로 수행한 한 번의 옵티마이저 비교

물질점 판정 PPO 311에서 출발한 실제 4회 학습은 적응형 60,628전이, 기존 Adam 64,913전이를 수집했다. 이 실험은 그 차이를 통제하기 위해 critic 예열을 마친 동일한 적응형 PPO 314에서 출발해 실제 315회차 표본만 사용한다. 원본 시드 31001, 75레인에서 고유한 16,599개 의사결정이 나왔다. 전체 samples.npz, 원시 접촉 기록과 부모·실제 자식 체크포인트는 SHA-256으로 확인했다. 원시 기록과 학습 배치에서 (episode_tick, slot) 및 29축 표본 행동도 전부 일치했다.

두 CPU 학습은 같은 정책·critic·탐색 분산과 23개 파라미터의 Adam 스텝·1차·2차 모멘트에서 시작했다. 학습 전 모든 저장된 몸 상태·깊이 영상에서 정책 평균과 가치 예측이 두 학습에서 비트 단위로 같았다. 기존 방식은 예열된 모멘트를 파라미터 이름별로 유지한 채 원래 단일 Adam의 설정과 학습률 4.6875e−7을 복원했다. 적응형 방식은 실제 3개 그룹의 학습률·그룹별 기울기 제한·분산 제한·KL 백트래킹을 사용했다. 두 방식 모두 같은 advantage·가치 목표·행 순서로 5에포크 20개 미니배치를 수락했다.

| 같은 배치에서 측정한 값 | 기존 단일 Adam | 적응형 PPO |
|---|---:|---:|
| 부모 대비 29축 가우시안 KL | 0.00463673 | 0.00972153 |
| 정책 평균 변화 RMS | 0.0008952 | 0.0011675 |
| 탐색 표준편차 변화 RMS | 0.000000182 | 0.0004110 |
| 가치 예측 변화 RMS | 0.0005603 | 0.126754 |
| 가치 목표 MSE, 시작 0.132402 | 0.132317 | 0.105647 |
| 가치 설명 분산, 시작 0.564775 | 0.564782 | 0.636495 |

실서비스 315의 CUDA 셔플은 부모 생성기 상태와 PyTorch 2.7.0의 정렬 키·동률 처리에서 CPU로 재구성했다. 미니배치 직전까지 1,200차례에 걸쳐 기록된 481,371개 관절 표본을 역검증한 최대 절대오차는 4.77e−7이었고, 다섯 번째 셔플 뒤의 카운터는 자식 파일과 일치했다. 최초 거절은 양쪽 모두 미니배치 2개 뒤였다. 당시 KL은 CPU와 CUDA 간 3.73e−9 차이였다. 두 번째 후보는 각각 0.0138525와 0.0136057로 모두 거절됐으며 최종 수락 KL은 CPU 0.00972153, CUDA 0.00971338이었다. 최종 정책 평균의 CPU·CUDA 차이는 최대 0.0002818, RMS 0.00003164였다. 두 행동 변화 벡터의 코사인 유사도는 0.999633이다. 같은 CPU 실험을 다시 실행해 두 분기 모두 체크포인트 바이트와 수치를 재현했다. 이 결과가 측정하는 것은 예열된 같은 부모가 같은 관측과 보상에 얼마나 다르게 업데이트되는지다. 실제 첫 단 충돌률과 안전 완주율은 별도 고정 모델 주행에서 측정한다. [데이터·행 순서·두 체크포인트 검증 수치](result.json) · [실서비스와 같은 PyTorch 셔플 소스](https://github.com/pytorch/pytorch/blob/134179474539648ba7dee1317959529fbd0e7f89/aten/src/ATen/native/cuda/Randperm.cu)

동일한 코드 리비전이 있는 Isaac 컨테이너에서 아래처럼 재현한다. 사용한 native PPO 리비전은 de4d014e502048f32251be392e0a823913a1fde6이다. $trial은 이 세 스크립트가 있는 디렉터리이고, $output은 새 빈 출력 디렉터리다.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export G1_STAIR_MATERIAL_PHASE=1 G1_STAIR_SAFE_FINISH=1 G1_STAIR_SLIP_ESTIMATOR=material-displacement-v2
export G1_STAIR_COMMAND_PROTOCOL=operator-clock-v1 G1_STAIR_LANE_LAYOUT=legacy
export PYTHONPATH=/workspace/g1-adaptive-ppo-v2
mkdir -p "$output"
/isaac-sim/python.sh "$trial/matched_fit.py" "$output"
/isaac-sim/python.sh "$trial/check_collection_rng.py" "$output"
```
