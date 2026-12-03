# MuJoCo G1 stair observation

실물 로봇과 DDS 없이 Unitree 공식 G1 보행 정책을 MuJoCo 평지/계단 장면에 실행한다. 정책·모델은 별도 공식 저장소 의존성으로 두며, 이 저장소에는 실행기와 설정만 포함한다.

## 준비

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install mujoco==3.3.6 torch==2.7.1 numpy==2.2.6 pyyaml imageio imageio-ffmpeg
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
