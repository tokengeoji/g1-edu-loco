<!-- Author: Codex (IIC) -->
# 평지 G1 키보드 보행

Docker 컨테이너가 실행 중이면 Ubuntu 터미널에서 `docker exec -it jsj-g1-mujoco g1 teleop`을 입력한다. 실기체 텔레옵의 `Controller`가 키 반복·속도 변경·정지를 처리하고 MuJoCo 평지 정책이 목표 속도를 받는다. `f`는 현재 정책을 표시한다. 숫자 키로 실기체의 자세나 보행 FSM을 바꾸는 기능은 시뮬레이터에서 지원하지 않는다. [설치와 상태 모니터 함께 열기](../README.md#docker-sim)

[시뮬레이터 PC 설정](../README.md)을 마치고 Ubuntu 22.04 시뮬레이터 PC의 저장소 루트에서 실행한다. 아래 명령으로 MuJoCo 창과 새 보행 기록을 열고 직접 조종한다.

**Ubuntu 시뮬레이터 PC 터미널**

```bash
simulation/.venv/bin/python simulation/teleop/walk.py
```

MuJoCo 창에서 마우스로 시점을 바꿀 수 있다. 보행 키를 보낼 때는 **실행한 터미널을 클릭**한다. 이동 키를 누르고 있으면 키보드 자동 반복으로 명령이 갱신된다. 마지막 입력 후 1초가 지나면 목표 속도가 0이 된다. 키 반복 만료를 기다리지 않고 정지하려면 `k` 또는 Space를 누른다. 제어기에 속도 0을 보내도 관성과 보행 주기로 인해 발과 몸이 잠시 움직일 수 있다.

| 키 | 시뮬레이션 동작 |
|---|---|
| `i` / `,` 또는 ↑ / ↓ | 전진 / 후진. 기본 및 상한 직진 목표 속력 0.30 m/s |
| `j` / `l` 또는 ← / → | 좌회전 / 우회전 |
| `u` / `o`, `m` / `.` | 각각 전진·후진 중 회전 |
| Shift+J / Shift+L | 왼쪽 / 오른쪽 옆걸음 |
| `q` / `z`, `w` / `x`, `e` / `c` | 전체 / 선속도 / 회전 배율을 각각 올림·내림 |
| `k` 또는 Space, Ctrl+C | 목표 속도 0 / 목표 속도 0으로 마지막 정책 주기를 실행하고 창과 기록을 닫음 |
| `?` | 키 목록 표시 |

터미널에 출력한 경로에 관절 상태를 기록한다. 특정 경로로 저장하려면 위 명령에 `--run-dir simulation/runs/flat-001`을 추가한다. 기존 기록 디렉터리의 `state/`를 다시 선택하면 덮어쓰기를 방지하기 위해 실행을 중단한다.

## 제어기와 검증 범위

Unitree RL Gym이 배포한 G1 MuJoCo 예제의 12개 다리 액추에이터 모델, 학습 가중치, 관절 목표각, PD 게인과 47차원 관측을 사용한다. 예제의 고정 목표속도 입력 3개(전후, 좌우, 회전)를 저장소 텔레옵의 키 매핑으로 바꿨다. 공개 예제와 동일하게 물리는 500 Hz, 정책은 50 Hz로 실행한다. 이 정책에는 깊이 입력이나 실기체의 `LocoClient.Move`, FSM 501/802, 허리 모드 서비스가 없다. 키 명령에 대해 모의 몸체와 관절이 어떻게 움직이는지 확인할 수 있다. [공식 G1 설정](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/deploy_mujoco/configs/g1.yaml) · [공식 배포 루프](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/deploy_mujoco/deploy_mujoco.py) · [공개 가중치](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/pre_train/g1/motion.pt)

GUI 조작과 별도로 자동 점검이 필요하면 같은 명령에 `--smoke`를 붙인다. 이때 초기 안정화 2초, 전진 4초, 정지 2초, 후진 4초, 키 반복 중단 2초를 차례로 실행한다. `base_dx_m`은 각 구간에서 모의 골반이 월드 X축으로 움직인 거리다. `passed`는 전·후진 변위의 부호와 크기, 최소 골반 높이, 유한한 최종 상태와 입력 만료 후 영속도를 검사한다. 출력 수치는 이 평면과 이 정책에 대한 회귀 검사다.

Python 3.10, MuJoCo 3.3.7, CPU PyTorch 2.5.1 조합에서 이 검사를 실행했다. 4초간 전진 변위는 +1.089 m, 4초간 후진 변위는 −0.980 m, 최소 골반 높이는 0.767 m였다. 최종 목표 속도 세 축은 모두 0이었고, 12개 관절 표본 140개가 저장됐다.
