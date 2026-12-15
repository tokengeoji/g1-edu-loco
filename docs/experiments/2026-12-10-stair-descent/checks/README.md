<!-- Author: Codex (IIC) -->
# 하강 시험의 지형·판정·기록 회귀검사

공식 시뮬레이터의 `g1 stairs run`은 연구실 `simulation/policy/rollout.py`에 옵션을 전달한다. 고정된 MuJoCo 3.2.3 이미지의 별도 네트워크 차단 컨테이너에 이번 소스와 같은 공개 모델을 넣고 이 일반 진입점으로 5 cm·시드 1000을 실행했다. 7.20초에 정지했고, 본 실험의 같은 초기화와 NPZ 배열·궤적 CSV·안전 한계 기록이 일치했다. 원자료는 개발 PC의 `runs/descent-cli-check-1210/`에 있다. [CLI와 파일별 대조](regression.json) · [SIM 셸 진입점](../../../../simulation/mujoco/official/g1)

- 새 단위시험은 MuJoCo의 수직 광선으로 상부 출발면, 4개 디딤면, 하부 도착면과 주변 바닥의 높이·형상 이름을 대조했다. 왼발·오른발 각각에서 40 ms 교대 하중을 재생했고, 마지막 단에만 높은 하중을 주면 순서 점수가 0인지 검사했다. 실제 두 구의 접촉으로 하부 도착면과 주변 바닥도 구별했다. 기존 관절 한계 폐기와 스테레오 카메라·기록기 시험까지 같은 이미지에서 총 15개 시험을 통과했다.
- 90회 중 주변 바닥 이탈 6회는 수락된 마지막 물리 구간에서만 발이 `iic_floor` 윗면에 양의 하중을 가했다. `down-h075-s1007`은 하단 도착·1초 정지를 만족하고도 4단 중 2단만 순서대로 교대 지지했다. 결과는 `incomplete_descent`였다. [해당 실행별 검사값](regression.json)
- 5 cm 정지 성공과 15 cm 관절 한계 정지(각 시드 1000)를 `--full-trace`만 끄고 다시 실행했다. 같은 실행의 모든 공통 결과값, 궤적 CSV, 10 Hz 관절 상태 JSONL, 저장된 깊이 PNG 바이트와 NPZ 수치가 일치했다. 추가 2회는 90회의 본 실험 분모와 별도로 보존했다. 전체 기록이 꺼진 실행의 원자료는 개발 PC의 `runs/stair-descent-logging-1210/`에 있다. [인자·결과 SHA-256](logging.json) · [비교 코드](logging.py)

**이번 소스와 가중치를 배치한 SIM 컨테이너 내부**, 저장소 루트에서 실행한다. 새 출력 경로를 쓴다.

```bash
python -m unittest -v simulation.policy.test_descent simulation.policy.test_rollout simulation.policy.test_episode_trace
g1 stairs run --terrain stairs_down --step-height .05 --step-depth .35 --steps 4 \
  --approach-m .85 --speed .5 --seconds 12 --landing-hold-s 1 --seed 1000 \
  --initial-y-m .0554713285401128 --full-trace --output /workspace/runs/new-descent-cli
python docs/experiments/2026-12-10-stair-descent/checks/logging.py \
  /tmp/hiking/runs/stair-descent-1210/descent /tmp/hiking/runs/new-descent-logging
```

기록 on/off 재실행기는 입력 원자료의 manifest에 있는 실행기·모델·XML의 절대 경로를 사용한다. 원 실험의 소스 트리는 컨테이너 내부 `/tmp/hiking/descent-source-1210`이다. 위 단위시험 중 배포 모델이 필요한 세 가지 기록 시험은 모델 파일과 공식 XML을 설치한 환경에서 실행해야 한다.
