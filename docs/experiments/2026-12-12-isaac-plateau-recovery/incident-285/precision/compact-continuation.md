# 286회차 공식 가중치의 좌표 배치 변경과 1회 PPO 비교

실행 중인 공식 material 학습기는 시작할 때 레이아웃을 읽고 75개 PhysX 레인과 카메라 장면을 생성한다. 286회차 체크포인트를 별도 디렉터리에 바이트 단위로 복사해, 두 기존 학습기가 계속 진행하는 상태에서 좌표 배치를 비교했다. 별도 경로는 `/workspace/runs/isaac-g1-official-stair-ft-v1-material-compact-286`이다. 이 디렉터리는 재개 준비 상태로 두었다.

새 좌표의 출발점은 material 286회차, SHA-256 `d955d232b5ef3ea21b59ad4a7bb93997b12d06c86c368d5bdcb3977430012bd2`다. 원래 286회차의 공식 정책·인코더(16개 텐서), 가치함수(6개 텐서), 탐색 분산, Adam 상태 23개와 CPU/CUDA 난수 상태를 RTX A6000에 복원해서 모두 일치함을 확인했다. 누적 Adam 미니배치 업데이트 5,698회, 전이 3,255,779개를 계승했다. 훈련과 관련된 파일 249개의 해시와 원본 초기화 근거를 보존했다. [체크포인트·코드·원시 기록의 경로와 해시](compact-continuation-286.json)

운영 중인 material 소스에 각 레인의 Y/Z 평행 이동, 해당 레인의 좌표에서 읽은 발·몸통·접촉점의 높이 변환, 렌더링 위치와 재개 시 평가 단계 식별만 적용했다. 기존 부모 가중치 SHA 및 공식 이력의 0·1회차 봉인, 원래 75개 코스의 치수·보상·제한·접촉 기준, `random-speed-entry-v3`, 좌우 기울기·경로 보상, 학습 시작 거리와 시드를 대조했다. 초기화 증빙은 별도 보관 폴더에 두었다. 주행 기록, 최선 성적, 완주 승인, 후보 대기열은 새 레이아웃에서 다시 생성한다. [소스 변경 파일별 해시](compact-source-delta.json) · [기존 material 소스 기준 패치](compact-continuation.patch) · [준비·복원 코드](compact_continuation.py)

실제로 실행한 최소 소스에서 GPU G1 세 대를 (Y,Z) = (0,0), (+56,+16), (−56,−16) m에 놓아 130틱 물리를 확인했다. 첫 지지는 각 72·72·71틱, 원시 접촉점과 발판 높이 차이는 최대 0.00039 mm였다. 렌더러에서 계단으로 판별한 2,929픽셀 전부가 USD 형상과 1 cm 이내였다. 정식 75조건 285회차 고정 평가는 두 레이아웃에서 안전 완주 2/75였고 첫 접촉 충돌은 28/75에서 22/75, 시간 초과는 6/75에서 11/75였다. 285회차의 검증된 USD 레이아웃을 286회차의 초기 지형 기록에 사용했다. [GPU 복원 검사](verify_compact_cuda.py) · [별도의 285회차 고정 가중치 비교](layout-paired.json)

## 한 번의 PPO 업데이트를 허용한 별도 실행

286회차 준비본은 그대로 두고 `/workspace/runs/isaac-g1-official-stair-ft-v1-material-compact-286-one-update/training`에서 286→287 비교를 실행했다. 시드는 31001이다. 286에서 고정 정책으로 `random-speed-entry-v3` 75조건 및 고정 지령 75조건을 새 레이아웃에서 완료한 뒤, 같은 체크포인트로 원래 PPO 수집기를 실행한다. 첫 승인 후에는 `compact-accepted-287.pt`와 SHA-256을 포함한 `compact-accepted-287.json`을 저장한다. 같은 287 모델로 새로 두 고정 평가를 수행한 뒤 `compact-experiment-complete.json`을 기록하고 스스로 종료한다. 세 번 연속 PPO 거절 시 실패로 종료한다. 한 번도 승인되지 않은 상태에서 완료 영수증을 발급하지 않는다. 이 실험의 종료는 모델이 계단 목표를 달성했다는 판정과 구별된다. [격리 실행 준비](compact_one_update.py) · [종료·검증 조건](compact-one-update.patch)

각 시행의 원시는 해당 실행 `partial-traces/all-rollouts/<receipt SHA-256>/episodes.npz`, v3 점수는 `curriculum-evaluations/random-speed-entry-v3/<회차>-<체크포인트 SHA-256>.json`에 남는다. 명목 75조건 결과는 `latest-evaluation.json`에 저장하며 새 평가가 끝나면 이 파일이 갱신된다. 두 시점의 원본 영수증은 각 회차의 원시 디렉터리에 남는다.

검증만 다시 할 수 있다. 새 학습을 시작할 때는 `verify.py launch`가 별도 소스와 manifest 해시를 다시 검사하고 동일 경로에서 Native `stair_train.py --resume`을 실행한다. 레이아웃 변경 시 같은 가중치에서도 주행 결과가 달라지므로 검증된 부모 경로와 정확한 SHA-256으로 새로운 독립 디렉터리를 준비한다. [단위 시험](test_compact_continuation.py)

```bash
compact=/workspace/runs/isaac-g1-official-stair-ft-v1-material-compact-286
/isaac-sim/python.sh "$compact/verify.py" verify "$compact"
```
