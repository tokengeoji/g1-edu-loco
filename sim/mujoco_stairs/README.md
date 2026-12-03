# MuJoCo G1 stair observation

실물 로봇과 DDS 없이 Unitree 공식 G1 보행 정책을 MuJoCo 평지/계단 장면에 실행한다. 정책·모델은 별도 공식 저장소 의존성으로 두며, 이 저장소에는 실행기와 설정만 포함한다.

## 준비

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install mujoco==3.3.6 torch==2.7.1 numpy==2.2.6 pyyaml imageio imageio-ffmpeg matplotlib
git clone --depth 1 https://github.com/unitreerobotics/unitree_rl_gym.git vendor/unitree_rl_gym
git clone --depth 1 https://github.com/unitreerobotics/unitree_mujoco.git vendor/unitree_mujoco
```

`run_experiment.py`는 기본적으로 저장소 루트의 `vendor/`를 찾는다. 다른 위치를 사용하면 `UNITREE_RL_GYM_ROOT`, `UNITREE_MUJOCO_ROOT` 환경변수로 지정한다. 헤드리스 Linux에서는 `MUJOCO_GL=egl`을 사용한다.

## 실행

```bash
cd sim/mujoco_stairs
MUJOCO_GL=egl ../../.venv/bin/python run_experiment.py --mode flat
MUJOCO_GL=egl ../../.venv/bin/python run_experiment.py --mode stairs
```

설정은 `config.yaml`에서 변경한다. `measured`는 현장 측정값, `experiment`는 시뮬레이션 적용값이다. 측정표의 계단 폭 0.30 m는 진행 방향 디딤면 깊이로 임시 해석했으며, 좌우 전체 폭은 `stair_width_m`으로 별도 지정한다. `stair_rise_m`, `stair_depth_m`, `first_riser_x_m`, 명령 속도와 마찰을 수정할 수 있다.

실행별 `runs/<UTC>_<mode>/`에는 설정 사본, 생성 XML, `signals.csv`, `side_view.mp4`, `summary.json`이 생성된다. 이 결과 폴더는 Git에서 제외한다.

CSV 시간은 MuJoCo 시뮬레이션 시간(s)이다. 좌표는 월드 x=전방, y=좌측, z=상방이며 길이 m, 각도 rad, 각속도 rad/s다. 각 정책 관절에 목표각·실제각·속도를 기록하고, 몸통 자세·각속도·위치 및 발 접촉 발/면/유형/접촉점을 기록한다. `summary.json`의 `first_stair_contact.time_s`로 영상과 로그를 맞춘다.

실행기는 공식 `unitree_rl_gym`의 `deploy/deploy_mujoco/deploy_mujoco.py`, `motion.pt`, `g1_12dof.xml` 조합을 기반으로 한다. 정책은 12개 다리 관절을 제어하며, 실험실 29관절 G1-EDU 전체 모델과는 다르다. 사용 커밋은 실행 요약에 기록된다.

## VS Code F5 수동 조종

저장소 루트를 VS Code로 연 뒤 `F5`를 누르고 `G1 MuJoCo manual teleop (F5)`를 선택한다. 통합 터미널에서 `1=평지`, `2=계단`을 선택하면 MuJoCo viewer가 열린다. 이 모드는 `unitree_sdk2py`, `LocoClient`, DDS, NIC를 생성하지 않는다. 기존 `src/g1_teleop`의 키 매핑만 재사용하고 정책 명령 벡터를 직접 갱신한다.

조작키는 viewer가 키 입력을 받는 창에 포커스된 상태에서 사용한다.

| 키 | 동작 |
| --- | --- |
| `w/s` 또는 `↑/↓` | 전진/후진 명령 ±0.15 m/s |
| `a/d` | 좌/우 이동 명령 ±0.10 m/s |
| `q/e` 또는 `←/→` | 좌/우 회전 명령 ±0.30 rad/s |
| `+/-` | 이후 명령 배율 0.25 증가/감소, 0.5–2.0 범위 |
| `z` | 보행 명령을 정확히 0으로 설정 |
| `u` | 일시정지/재개 |
| `t` | 시작 자세·시뮬레이션 시간으로 리셋; 진행 중 기록은 먼저 보존 |
| `i` / `o` | 새 기록 시작 / 현재 기록 종료 및 `summary.png` 생성 |
| `x` | 종료; 진행 중 기록을 보존하고 종료 |

MuJoCo 기본 `Space` 일시정지와 충돌하지 않도록 명령 0은 기존 실물 텔레옵의 Space 대신 `z`로 분리했다. 프로그램 시작 시 명령은 `manual_initial_command: [0,0,0]`이며, 정책은 공식 명령 입력의 yaw 축을 지원하므로 q/e를 연결했다.

각 `i`마다 `runs/manual_<번호>_<UTC>/`가 새로 만들어지고 `config.yaml`, `scene.xml`, 모델 include, `signals.csv`, `side_view.mp4`, `summary.json`, `summary.png`를 저장한다. 리셋·`o`·정상 종료 모두 해당 시도 데이터를 닫아 보존한다. CSV의 `sim_time_s`는 절대 MuJoCo 시간, `video_time_s`는 해당 영상 시작 후 재생 시간이다. `key_event_time_s`와 `teleop_key`는 정책에 반영된 키와 시뮬레이션 시각이다.

`actual_forward_speed_mps`는 몸통 월드 선속도를 몸통 좌표계 x축(전방)으로 회전한 값이며, 명령 `cmd_vx_mps`와 비교한다. `actual_world_vx_mps/y_mps`도 함께 기록한다. 접촉은 발·접촉점(m)·`stair_front_face`, `stair_top`, `stair_edge_or_unclear`로 기록하며, 계단에 닿지 않으면 빈 접촉 열(미접촉)이다. 윗면 단일 접촉은 등반 성공으로 판정하지 않는다.

실물에서도 수집 후보인 값은 IMU 자세/각속도, 엔코더 실제각/속도, 명령, 측면 영상과 발 힘/접촉이다. MuJoCo에서만 정확히 판독되는 값은 qpos/qvel, 정책 목표각, 충돌 접촉점·면 분류다. 실물 제어 모드에서 목표 관절각을 읽을 수 있는지는 별도 확인이 필요하다.

기존 기록에서 그래프만 다시 만들려면:

```bash
.venv/bin/python sim/mujoco_stairs/plot_summary.py sim/mujoco_stairs/runs/manual_0001_*/
```

GUI를 직접 확인할 수 없는 환경에서는 `viewer`·키 포커스·F5 선택을 검증할 수 없다. 대신 `run_experiment.py` 자동 모드와 수동 실행기의 문법·정책 로딩·공식 모델 경로를 검증하고, 실제 키 입력과 기록 시작/종료는 F5로 확인한다.
