<!-- Author: Codex (IIC) -->
# 모의 보행 중 관절 상태 확인

Docker 사용자는 [시뮬레이터 시작 가이드](../README.md#docker-sim)의 `g1 health`와 `g1 monitor` 예제를 따른다. 평지 텔레옵은 하체 12관절을, `g1 policy --output`은 전신 29관절을 같은 형식으로 기록한다. `g1 health --check-temperature 72 81`은 직접 입력한 두 온도 채널을 실기체 C++ 경보 코드에 전달한다. 실측값은 `g1 health --replay`로 PC2 기록에서 읽는다.

호스트의 Python 가상환경에서 온도 경보를 사용할 때는 C++17 컴파일러로 아래 명령을 한 번 실행한다. Docker 이미지에는 빌드한 라이브러리가 들어 있다.

```bash
# 시뮬레이션 PC · 호스트 설치를 마친 저장소 루트
c++ -std=c++17 -O2 -fPIC -shared src/g1_health_monitor/temperature_replay.cpp -o simulation/vendor/libg1_temperature.so
PYTHONPATH=src python -m simulation.monitoring.health --check-temperature 72 81
```

별도 Ubuntu 22.04 시뮬레이션 PC에서 [설치 안내](../README.md)를 완료한다. 아래의 터미널은 모두 같은 저장소 루트에서 연다. 모델이 계산하는 각도, 각속도, 구동 토크를 실기체와 같은 웹 대시보드에서 볼 수 있다. 로봇 연결, DDS, ROS 2는 이 실험에 필요하지 않다.

**시뮬레이션 PC · 터미널 1 · 평지 키보드 보행 및 기록**

```bash
source simulation/.venv/bin/activate
python -m simulation.teleop.walk --run-dir simulation/runs/flat-01
```

터미널 1에서 키를 누른다. `flat-01`은 이번 기록의 이름이다. 반복 실험은 새 이름을 쓴다. GUI 없이 같은 기록기를 시험하려면 위 명령에 `--smoke`를 붙인다.

**시뮬레이션 PC · 터미널 2 · 실시간 웹 모니터**

```bash
source simulation/.venv/bin/activate
PYTHONPATH=src python -m simulation.monitoring --run-dir simulation/runs/flat-01
```

시뮬레이션 PC의 브라우저에서 <http://127.0.0.1:8765/>를 연다. 관절별 이름, 각도(rad), 각속도(rad/s), 모의 구동 토크(N·m)와 물리 시계를 확인할 수 있다. 대시보드는 최신 샘플을 표시하며 웹 서버는 `Ctrl+C`로 종료한다. 터미널에서 보려면 같은 명령에 `--tty`를 붙인다. 터미널은 관절 개수와 최대 절대 각속도를 출력하며 보행 기록이 닫히면 종료한다.

**시뮬레이션 PC · 기록 재생**

```bash
source simulation/.venv/bin/activate
PYTHONPATH=src python -m simulation.monitoring --run-dir simulation/runs/flat-01 --replay
```

시간 슬라이더로 종료한 실험의 샘플을 비교한다. 웹 서버를 동시에 두 개 열 때는 하나에 `--port 8766`을 추가하고 브라우저에서도 같은 포트를 사용한다.

| 상태 | 값의 근거 |
| --- | --- |
| 평지 보행 관절 | Unitree 공개 보행 모델의 하체 구동 관절 12개. 관절 순서·이름·주소는 실행 중인 MuJoCo 모델에서 읽는다. 실기체 29개 슬롯과 개수가 다르다. |
| 시간 및 운동 | `MjData.time` 기준 약 10 Hz. `qpos`, `qvel`, `qfrc_actuator`에서 각도, 각속도, 관절에 작용하는 모델의 구동 토크를 기록한다. |
| 모터 외함·권선 온도, IMU 온도, BMS, 모터 전압 | 이 보행 모델은 해당 값을 계산하지 않는다. 기록에는 JSON `null`을 남기고 대시보드에 미제공으로 표시한다. Unitree의 별도 C++ MuJoCo G1 DDS 브리지에서도 배터리 SOC를 상수 100으로 설정하므로 시뮬레이션에서 읽은 해당 수치로 잔량이나 과열을 검증할 수 없다. [공식 G1 보행 모델](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/g1_description/g1_12dof.xml) · [공식 G1 브리지](https://github.com/unitreerobotics/unitree_mujoco/blob/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/simulate/src/unitree_sdk2_bridge.h#L258-L275) |

`simulation/runs/flat-01/state/samples.jsonl`에 시뮬레이터 출처와 모든 샘플이 기록된다. 정상 종료 시 `state/manifest.json`의 `complete`가 `true`가 되고 최종 샘플 수가 기록된다. 단일 관절의 각속도는 다리 움직임을 확인하는 지표다. 전진·후진 성공 판정에는 평지 보행 `--smoke`가 별도로 출력하는 몸체 변위를 확인한다.

실제 모터 온도가 포함된 이전 PC2 기록을 시뮬레이션 PC에 이미 보관하고 있다면 아래 명령으로 실측 온도 표시를 다시 확인할 수 있다. `$HOME/g1-recordings` 아래에 `walk-01/state/manifest.json`과 `walk-01/state/samples.jsonl`이 있는 예다. 실기체에서 새로 기록하는 절차는 [기존 온도·배터리 모니터](../../src/g1stairs/monitoring/README.md)에 있다.

**시뮬레이션 PC · 저장된 실측 온도 기록 재생**

```bash
source simulation/.venv/bin/activate
PYTHONPATH=src python -m g1stairs.monitoring serve --runs-dir "$HOME/g1-recordings" --run walk-01
```
