<!-- Author: Codex (IIC) -->
# G1 키보드 보행

<a id="b0-stairs"></a>

## B0 계단 모드

**Linux 시뮬레이터 PC 전용이다.** 한 번에 상행 또는 하행 한 번을 키보드로 진행한다. 그래픽 창을 열거나 실기체에 명령을 보내지 않는다. PC2의 내장 보행기에서 계단을 시도하지 않는다.

기존 로컬 `jsj-g1-mujoco-official` 컨테이너와 `~/g1-local-eval/milestones/pilots/gpu1_physxfit_200`의 평가 자료가 필요하다. 자료의 루트는 `G1_EVAL_HOME`으로 지정할 수 있다. 스크립트는 컨테이너 임시 폴더에 코드를 복사하고 `g1 teleop --stairs`를 호출한다. 시작 전에 정책, 보정, 설정, 장면 코드와 로봇 XML의 SHA-256을 확인한다. 자료가 없거나 일치하지 않으면 종료한다. 기존 설치는 유지하고 종료 시 임시 복사본과 시험 파일을 정리한다.

**Linux 시뮬레이터 PC 터미널 · 저장소 루트에서 한 줄씩 실행**

```bash
./simulation/teleop/stairs.sh up 2
./simulation/teleop/stairs.sh down 1
```

두 번째 인자는 고정 출발 조건 번호 1~100이며 기본값은 1이다. 모의 정지 자세 1초 후 터미널에 ‘준비’가 뜨면 `i` 또는 ↑를 계속 누른다. 마지막 입력 후 1초가 지나거나 `k`, Space, Ctrl+C를 입력하면 해당 시행을 끝낸다. 정지 후 다시 시작하려면 새 시행을 연다. 계단 위 정지와 재출발은 검증하지 않았다.

- B0는 GPU 1 U346의 Actor와 깊이 인코더에 F200 보정을 결합한다. 양방향에 같은 정책을 쓴다. 계단은 18 cm × 29 cm × 10단, 전진 명령은 0.50 m/s다. 물리·PD는 200 Hz, 정책·깊이는 50 Hz, 깊이 지연은 20 ms다.
- 부적합한 관절 목표, 실제 모의 관절의 각도·속도·토크 한계 위반 또는 발 이외의 하중 접촉을 감지하면 시행을 중단한다. 진행 표시 10/10 이후에도 매 단 같은 발의 체중 35% 이상 연속 40 ms 지지, 접촉면, 도착 평지 양발 지지와 추가 1 m 전진 등을 검산한다. 최종 출력에서 일반 완주와 안전 검산 통과를 따로 확인한다.
- [고정 평가](../../docs/experiments/2026-12-27-stairs/physxfit_200.md)에서 MuJoCo와 PhysX가 같은 출발 조건에서 모두 통과한 비율은 상행 73%, 하행 75%다. [별도 명령 지연 시험](../../docs/experiments/2026-12-27-stairs/stopped_20261229.md)에서는 하행 지지면을 확인하지 못한 사례가 있었다. 실기 계단에서의 안정성은 입증되지 않았다.

2026년 12월 29일 터미널 기능 시험에서 양방향 각 1건이 안전 검산을 통과했다. 오른쪽 발목 각도 한계로 2건, 왼쪽 무릎 접촉으로 1건이 중단됐다. 특히 무릎 접촉은 10단 지지 표시 후에 발생했다. `k`, Space, Ctrl+C, 입력 만료도 각각 완주 판정 없이 종료됐다. 의도적으로 고른 조건이므로 성공률 추정에는 쓰지 않는다.

**Linux 시뮬레이터 PC 터미널 · 컨테이너 의존성 재확인**

```bash
docker --host unix:///var/run/docker.sock exec jsj-g1-mujoco-official python3 -c 'import platform,mujoco,onnxruntime,numpy;print(platform.python_version(),mujoco.__version__,onnxruntime.__version__,numpy.__version__)'
```

<a id="stopped-stairs"></a>

## 평지에서 정지한 뒤 계단 모드 선택

**개발 PC의 MuJoCo 전용**이다. 상행·하행은 계단 장면만 바꾸고 같은 정책과 제어기를 사용한다. 아래 두 명령은 각각 별도 시행이다.

```bash
./simulation/teleop/stairs.sh up 1 --stopped
./simulation/teleop/stairs.sh down 2 --stopped
```

1. 평지 전진 안내가 뜨면 `i` 또는 ↑를 누른다. 공개 29축 평지 정책에 0.10 m/s를 명령한다.
2. 표시 거리가 약 62 cm일 때 전진 키를 놓고 `s`를 한 번 누른다. 제동 후 **골반에서 첫 단까지** 45~55 cm가 남아야 한다.
3. 양발에 각각 체중의 35% 이상이 실리고 몸체 속도 0.03 m/s 이하, 각속도 0.08 rad/s 이하, 각 관절 속도 0.30 rad/s 이하가 0.90초 이상 이어져야 정지 확인이 뜬다. 확인 후 `Enter`로 계단 모드를 선택한다.
4. 다시 `i` 또는 ↑를 눌러 0.50 m/s로 출발한다. 움직이는 동안 마지막 전진 입력에서 1초가 지나거나 제동 후 9초 안에 출발하지 못하면 시행을 끝낸다. `k`, Space, Ctrl+C는 시행을 중단한다. 조기 입력, 제동 중 입력, 지지를 잃은 상태의 입력으로 계단에 자동 진입하지 않는다.

평지 정책은 내장 보행기의 대역이다. 제동과 자세 유지에는 시뮬레이터의 발 하중, 질량중심과 거리 정보를 쓴다. 실기체 전환과 기체 센서 오차는 검증하지 않았다.

**개발 PC의 저장소 루트에서 무인 시험과 환경 확인**

```bash
uname -m && cat /etc/os-release
docker --host unix:///var/run/docker.sock version --format '{{.Server.Version}}'
docker --host unix:///var/run/docker.sock exec jsj-g1-mujoco-official cat /etc/os-release
docker --host unix:///var/run/docker.sock exec jsj-g1-mujoco-official python3 -c 'import platform,mujoco,onnxruntime,numpy;print(platform.python_version(),mujoco.__version__,onnxruntime.__version__,numpy.__version__)'
out=$(mktemp -d)
./simulation/teleop/entry_test.sh 100 balanced settled > "$out/paired.jsonl" &&
python3 simulation/teleop/entry_report.py --stopped "$out/paired.jsonl" > "$out/summary.json"
```

`balanced`와 `settled`는 같은 평지·정지 제어기와 GPU 1 U346 + F200을 쓴다. F200에는 깊이·관절 기반 보정과 관절 목표 범위 제한이 이미 포함돼 있다. `settled`에서는 계단 보행 중 고관절 목표를 조절하고 한계에 접근하는 발목에 감쇠 토크를 추가한다. 0.50 m/s와 다른 속도에서는 첫 깊이와 속도에 따라 양쪽 고관절·무릎 목표도 조절한다. 키보드의 `--stopped`는 0.50 m/s의 `settled`를 쓴다.

무인 시험은 정지가 확인된 첫 시점에 전환을 요청한다. `--panel N`으로 출발점 묶음을 바꾼다. 고정 조건 외의 시험에는 `--speed .45`, `--speed .55`, `--jitter`(제동 거리와 대기 시간), `--delay`(계단 명령 추가 지연 0~20 ms), `--probe mount`(카메라 피치 ±0.5도), `--probe traction`(지형 마찰계수 0.9 또는 1.1)을 각각 쓴다. `--stamped-delay`는 같은 지연에서 수신 시점에 명령의 경과 시간을 정확히 아는 경우만 진단한다. 실제 키보드 모드에는 적용하지 않는다.

[1차 시험](../../docs/experiments/2026-12-27-stairs/stop_switch_v1_20261229.md) · [3차 시험과 실기 전이 한계](../../docs/experiments/2026-12-27-stairs/stop_switch_v3_20261229.md)

[정지 전환 2차 검증](../../docs/experiments/2026-12-27-stairs/stop_switch_v2_20261229.md)에서는 양다리가 벌어질 때 고관절 보정을 줄였다. 도착 평지에서는 온라인 판정상 1.10 m까지 걸은 뒤 실제 발 지지 기준으로 1 m 이상 전진했는지 별도 확인했다.

<a id="stair-timing"></a>

## 고관절과 발목을 분리하고 영상 주기를 바꾸는 무인 진단

위와 같은 Linux 개발 PC에서 저장소 루트를 기준으로 실행한다. 네 방식 모두 U346과 F200을 그대로 사용한다. `hip_only`는 추가 고관절 목표 조절만, `ankle_only`는 추가 발목 감쇠만 켠다. 두 진단은 0.50 m/s에서만 허용하며 키보드로 선택할 수 없다.

```bash
out=$(mktemp -d)
./simulation/teleop/entry_test.sh 100 balanced hip_only ankle_only settled --probe depth60 > "$out/timing.jsonl" &&
python3 simulation/teleop/entry_report.py --stopped "$out/timing.jsonl" > "$out/summary.json"
```

정책 50 Hz와 최소 영상 지연 20 ms를 유지하면서 모의 촬영 주기를 60 Hz로 바꾼다. 표준 50 Hz 촬영은 `--probe depth60`을 생략한다. 계단 명령에 0~20 ms 지연도 추가하려면 시험 명령의 출력 리디렉션 앞에 `--delay`를 붙인다. 각 조건을 독립적으로 집계한다. [측정값과 전이 한계](../../docs/experiments/2026-12-27-stairs/stop_timing_20261229.md)

<a id="pc2-inputs"></a>
## 정지 시점의 이전 행동 입력 비교

**Linux Sim PC · 저장소 루트**에서 실행한다. 앞 절의 B0 평가 자료와 로컬 MuJoCo 컨테이너를 사용한다. `pose`는 측정각, `load`는 하중을 반영한 정지 목표각, `load10`은 추정 토크에 가정한 ±10% 오차를 적용한다. `--prior`를 생략하면 기존의 실제 모의 목표각을 쓴다. [평가 결과와 실기 한계](../../docs/experiments/2026-12-27-stairs/pc2_stairs_20261229.md)

```bash
docker --host unix:///var/run/docker.sock exec jsj-g1-mujoco-official python3 -B -c 'import sys,numpy,onnxruntime,mujoco; print(sys.version,numpy.__version__,onnxruntime.__version__,mujoco.__version__)'
out=$(mktemp -d)
for prior in pose load load10; do
    ./simulation/teleop/entry_test.sh 100 settled --probe depth60 --prior "$prior" > "$out/$prior.jsonl" &&
    python3 simulation/teleop/entry_report.py --stopped "$out/$prior.jsonl" > "$out/$prior.json"
done
./simulation/teleop/entry_test.sh 100 settled --probe depth60 --prior load --delay > "$out/delay.jsonl" &&
python3 simulation/teleop/entry_report.py --stopped "$out/delay.jsonl" > "$out/delay.json"
```

<a id="stair-references"></a>

## 같은 정지 자세에서 정책과 목표각 제한을 분리하는 시험

추가 대조군은 기존 로컬 평가 폴더 `milestones/pilots`의 `gpu1_public`, `gpu1_u346` 묶음을 사용한다. 두 묶음의 모델·설정 SHA-256을 검사한 후 시작한다. 일반 키보드 모드나 B0 단독 시험에는 두 자료가 필요 없다.

**Linux 시뮬레이터 PC의 저장소 루트에서 실행**

```bash
out=$(mktemp -d)
./simulation/teleop/entry_test.sh 100 public u346 public_limit u346_limit > "$out/reference.jsonl" &&
python3 simulation/teleop/entry_report.py --stopped "$out/reference.jsonl" > "$out/totals.json"
./simulation/teleop/entry_test.sh --attribution 12 > "$out/angles.json"
```

`public`과 `u346`은 목표각을 넘는 명령이 나오면 적용 전에 차단한다. `_limit`은 같은 범위 제한을 반영한 뒤 실제 모의 관절각·속도·토크와 접촉을 계속 검사한다. `--attribution`은 실제로 시뮬레이션을 진행하는 `settled` 한 종류의 관측 이력에 비교용 모델을 추가 추론한다. 비교 출력은 적용하지 않는다. [시험 결과와 해석 범위](../../docs/experiments/2026-12-27-stairs/stop_reference_20261229.md)

## 평지에서 B0로 전환하는 시험

[0.5 m 전환 시험 결과와 한계](../../docs/experiments/2026-12-27-stairs/handoff_50cm_20261229.md)에서 고정 출발과 보행 중 전환 결과를 비교한다. 실제 조작자의 전환 시점을 재현하기 위해 첫 단까지의 골반 기준 수평 거리가 0.5 m 이하가 되는 첫 정책 주기에 입력 이벤트를 넣는다. 실기체 명령, 조작자 반응 지연과 USB 장착 오차는 시험에 포함하지 않는다.

**Linux 시뮬레이터 PC 터미널 · 저장소 루트, 기존 B0 자료 필요**

```bash
out=$(mktemp -d)
./simulation/teleop/entry_test.sh 100 moving stop pause standing slew > "$out/cases.jsonl" &&
python3 simulation/teleop/entry_report.py "$out/cases.jsonl" > "$out/summary.json"
```

저장소에는 전체 집계만 남긴다. 검산기는 방향별 각 100건이 모두 다르고, 보행 중 네 조건의 전환 요청 시점과 속도가 일치하며, 전환 직전·직후에 관절 위치와 속도, 물리 시간이 보존됐는지 확인한다. 원시 틱 기록은 개별 시험 검산 후 임시 폴더에서 지운다.

## 평지 키보드 보행

연구실 확장 컨테이너에서 `g1 teleop`을 실행하면 열려 있는 물리 세션을 조작한다. `8 → Enter`로 501을 선택한 뒤 이동한다. `v`의 500 요청과 `2`의 802 요청 결과는 [확장 세션의 모드 표](../README.md#docker-sim)에 있다.

아래의 독립 실행 프로그램 `walk.py`는 공개 12관절 평지 정책을 직접 시험한다. 이 프로그램에서 `f`는 현재 정책을 표시한다. 실기체의 모드 전환을 재현하려면 [29축 MuJoCo 실행 절차](../../docs/sim/README.md)를 따른다.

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
