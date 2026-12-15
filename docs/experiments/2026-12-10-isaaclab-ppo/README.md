<!-- Author: Codex (IIC) -->
# A6000 · Isaac Lab 계단 PPO 파일럿

2026년 12월 10일 A6000 GPU 1번의 컨테이너 `jsj-g1-stair-a6000-1`에서 실행했다. Isaac Lab 2.3.0이 20개 G1 환경을 구성하고, Isaac Sim이 물리와 RTX 렌더링을, 프로젝트의 PyTorch 코드가 PPO 갱신을 수행했다. 단독 상승 8개·단독 하강 8개·연속 코스 4개를 배정했다. 병렬 구간에서 PPO 14회, Adam 41스텝, 14,921개 전이를 기록했다. 에피소드 280개가 모두 `hardware_limit_exceeded`로 종료됐다. [실행 종료 JSON](session.json) · [슬롯별 결과와 PPO 지표](progress.jsonl)

| 컨테이너 내부 경로 | 내용 |
| --- | --- |
| `/workspace/g1-stair-isaac` | 실행에 사용한 코드 작업본. 계단 환경은 `simulation/isaaclab/stair_vector_env.py`, 학습 진입점은 `simulation/isaaclab/stair_train.py`다. |
| `/workspace/runs/isaac-stair-ppo-parallel.vtvuuAhq/training/` | 실행 인자와 소스별 SHA-256이 든 `manifest.json`, 진행·종료 로그, 롤아웃 및 `checkpoint-0014.pt`. 이 디렉터리의 병렬 갱신 번호는 1부터 시작한다. |
| `/workspace/stair-check.Qx68ZP3z/` | `runtime.json`은 GPU 기준 입력 재생을, `asset.json`은 PhysX 29축 자산 점검을 기록했다. |
| `/workspace/runs/isaac-view-checkpoint14.wIqFKWfg/view/` | 마지막 체크포인트를 고정하고 별도로 실행한 실시간 시연. `session.json`의 PPO 및 optimizer 갱신은 각각 0회다. |

병렬 실행은 같은 서버의 순차 학습 체크포인트 6에서 정책·가치함수·Adam 상태를 이어받았다. 순차 체크포인트 7도 별도로 보존했다. 위 병렬 세션의 횟수에는 순차 학습과 시연을 더하지 않았다. [체크포인트 전환 검증](checkpoint-transition-audit.json)
