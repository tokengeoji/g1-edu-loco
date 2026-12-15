<!-- Author: Codex (IIC) -->
# MuJoCo에서 G1 장면과 내 제어 코드 개발하기

**Ubuntu 터미널**에서 `docker exec -it jsj-g1-mujoco-official bash`로 작업 셸에 들어간다. 아래 셸 명령은 모두 컨테이너 안에서 실행한다. 호스트 편집기에서 연 `~/g1-edu-loco-sim`은 컨테이너의 `/workspace`에 연결돼 있다.

<a id="edu29"></a>

## G1 EDU 29축 장면에 장애물을 추가해 센서로 확인하기

기본 계단의 치수를 정하거나 전방 영상에서 단높이를 계산하려면 [계단 실험](README.md#stairs)을 따른다. 아래 예제는 직접 상자를 추가하는 경우다.

1. 이 상자 예제는 평지에서 시작한다. `g1-sim --terrain flat`을 한 번 실행하면 `runs/g1-unitree-29/scene.xml`이 생긴다. 호스트에서 이 파일을 열어 바닥(`name="floor"`) 바로 아래, 같은 `<worldbody>` 안에 다음 상자를 추가한다. 정면 1 m 지점에 폭 0.8 m, 높이 1.6 m인 파란 장애물이 생긴다. 환경 물체는 기본 geom 그룹 0을 쓰면 LiDAR에 잡힌다.

   ```xml
   <geom name="blue_box" type="box" pos="1 0 0.8" size="0.1 0.4 0.8" rgba="0.1 0.3 1 1"/>
   ```

2. 파일을 저장하고 실행 중인 보행 창을 닫은 뒤 같은 셸에서 `g1-sim viewer --terrain flat`으로 다시 시작한다. 이 명령과 `g1-sim`은 같은 제어기로 모델을 검사한다. 화면에는 검사를 통과한 물리 상태가 복사된다. 센서·상태 기록은 제어기가 소유한 모델에서 읽는다.
3. 다른 컨테이너 셸 두 개에서 각각 `g1 camera start`, `g1 lidar start`를 실행하고 열어 둔다. 시뮬레이션 시각 기준 목표 상한은 카메라 30 Hz, LiDAR 10 Hz다.
4. 새 셸에서 아래를 실행한다. `g1-sim capture`는 두 모듈이 모두 켜져 있을 때 현재 물리 자세에서 RGB·깊이·점군을 다시 계산해 저장하는 동기 진단 명령이다. 개별 센서의 발행·수신 시차를 보려면 각 센서의 기록 시각을 비교한다. 중앙 픽셀의 깊이와 유효한 LiDAR 점 수가 출력되고 같은 폴더의 `rgb.png`에서 상자를 볼 수 있다. 한 센서만 사용하는 실험에서는 `g1 camera capture` 또는 `g1 lidar capture`로 해당 센서의 최근 프레임을 저장한다.

```bash
sample=$(g1-sim capture) && python - "$sample" <<'PY'
from pathlib import Path
import sys
import numpy as np

frame = Path(sys.argv[1])
depth = np.load(frame / "depth_m.npy")
points = np.load(frame / "lidar_xyz_m.npy")
print("중앙 깊이(m)", depth[depth.shape[0] // 2, depth.shape[1] // 2])
print("유효 LiDAR 점", np.isfinite(points).all(axis=-1).sum())
print("RGB 영상", frame / "rgb.png")
PY
```

캡처 폴더는 호스트의 `~/g1-edu-loco-sim/runs/g1-unitree-29/captures/` 아래에 생긴다.

| 파일 | 분석할 값 |
| --- | --- |
| `rgb.png`, `depth_m.npy` | 같은 전방 시점의 640×480 RGB와 픽셀별 광축 깊이(m). 유효 범위는 0.30~3.00 m이며 범위 밖은 `NaN`이다. |
| `lidar_xyz_m.npy` | 센서 좌표계의 XYZ(m). 수직 16 × 수평 360방향으로 쏜 레이에서 0.20~40 m 사이에 맞은 지점이며, 유효 반사가 없으면 `NaN`이다. |
| `frame.json` | 시뮬레이션 시각, 해당 센서의 위치·방향과 카메라 투영 또는 LiDAR 스캔 설정. |

장착 위치는 Unitree URDF의 `d435_joint`와 `mid360_joint`를 따른다. 카메라는 가상 렌즈 하나로 RGB·깊이를 얻고 LiDAR는 한 시점의 격자 패턴을 측정한다. 실물 D435i의 재질별 결측과 MID-360의 시간별 스캔 패턴은 이 모델의 범위 밖이다. 평지 보행 정책은 몸체·관절 상태와 속도 명령으로 동작하므로 센서를 끄고도 걸을 수 있다. [Unitree 장착 좌표](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/g1_description/g1_29dof.urdf#L621-L635)

## 변경한 코드 적용하기

| 바꿀 대상 | 작업 파일 | 적용 방법 |
| --- | --- | --- |
| PC2와 심에서 사용하는 키·모드 요청 | [텔레옵 제어](../../src/g1_teleop/control.py) | 시뮬레이터의 텔레옵 셸에서 `Ctrl+C` 후 `g1 teleop`을 다시 실행한다. PC2 배포는 별도다. |
| PC2와 공개 제어기 사이의 입력 변환·MuJoCo 관절 명령 적용 | [공개 제어기 연결 코드](../../simulation/mujoco/official/public_world.py) | 보행 창을 닫고 `g1-sim`으로 다시 연다. |
| 카메라·LiDAR 측정과 ROS 메시지 | [센서 모델](../../simulation/mujoco/official/g1_sensors.py) · [Foxy 발행기](../../simulation/mujoco/official/ros_sensors.py) | 해당 센서 셸에서 `Ctrl+C` 후 `g1 camera start` 또는 `g1 lidar start`로 다시 켠다. |
| SDK2 서비스의 요청·응답과 DDS 상태 발행 | [MuJoCo SDK2 서비스](../../simulation/mujoco/official/sdk/loco_service.cpp) | 호스트 체크아웃에서 `./simulation/mujoco/official/setup-container.sh`로 C++ 변경을 빌드한다. 새 컨테이너 셸에서 `g1-sim`을 실행한다. |

별도로 작성한 ROS 2 분석 노드는 같은 컨테이너의 다른 셸에서 `python /workspace/내_파일.py`로 실행한다. 영상·점군 구독에는 `rclpy.qos.qos_profile_sensor_data`를 사용한다. `g1 teleop --feedback`으로는 보행 중 오도메트리를 독립적으로 읽을 수 있다.

## Unitree RL Gym 12축 원본 예제를 수정할 때

아래 실습은 `g1-play`의 12축 배포 예제를 별도 작업 폴더 `runs/g1-dev`에서 편집한다.

<a id="prepare"></a>

## 1. 작업 폴더 준비

현재 연구실 PC에는 복사본과 회전 예제 `turn.yaml`이 이미 있다. **새 PC에서 처음 한 번** 다음을 실행한다. `cp -n`은 기존 작업 파일을 보존한다. 장면이 참조하는 로봇 XML과 메시 파일도 함께 복사한다.

```bash
mkdir -p /workspace/runs/g1-dev
cd /opt/unitree_rl_gym
cp -rn --parents legged_gym/__init__.py deploy/deploy_mujoco deploy/pre_train/g1 resources/robots/g1_description /workspace/runs/g1-dev/
```

이제 `runs/g1-dev` 아래 파일만 편집한다. 이 작업 디렉터리는 호스트에 저장되고 프로젝트 Git에서는 기본적으로 제외된다.

## 2. 장면을 열고, 저장한 XML을 같은 창에 적용하기

```bash
cd /workspace/runs/g1-dev
python -m mujoco.viewer --mjcf=resources/robots/g1_description/scene.xml
```

1. 열린 창에서 `Space`로 일시정지한다. 마우스 왼쪽 드래그로 시점을 돌리고 휠로 확대한다. 이 뷰어는 모델과 물리만 실행한다.
2. 호스트 편집기에서 작업 폴더의 **`resources/robots/g1_description/scene.xml`**을 연다. `<worldbody>` 안의 바닥 `<geom name="floor" .../>` 바로 아래에 다음 한 줄을 추가하고 저장한다.

   ```xml
   <geom name="dev_marker" type="box" pos="0.6 0 0.1" size="0.1 0.1 0.1" rgba="0.1 0.3 1 1" contype="0" conaffinity="0"/>
   ```

3. 뷰어에서 **Simulation → Reload** 또는 `Ctrl+L`을 누른다. 바닥의 x=0.6 m 지점에 파란 정육면체가 나타난다. `rgba`를 바꿔 저장하고 Reload를 누르면 색이 바뀐다. Reload는 장면과 물리 상태를 처음부터 다시 읽는다. [MuJoCo 공식 뷰어](https://mujoco.readthedocs.io/en/3.2.3/python.html#standalone-app) · [3.2.3 뷰어 조작](https://github.com/google-deepmind/mujoco/blob/3.2.3/simulate/simulate.h#L289-L296)

<a id="apply-changes"></a>

## 3. 보행 목표 바꾸기 · 전진에서 왼쪽 회전으로

장면 뷰어를 닫는다. 다음 명령으로 작업 복사본에 실험 설정을 준비한다.

```bash
cd /workspace/runs/g1-dev
cp -n deploy/deploy_mujoco/configs/g1.yaml deploy/deploy_mujoco/configs/turn.yaml
```

호스트 편집기에서 **`deploy/deploy_mujoco/configs/turn.yaml`**을 열고 `cmd_init`을 아래 값으로 저장한다. 세 값은 차례대로 전진(m/s), 옆걸음(m/s), 회전(rad/s) 목표다.

```yaml
cmd_init: [0.0, 0.0, 0.5]
```

**컨테이너 셸**에서 작업 복사본의 제어 프로그램을 실행한다.

```bash
cd /workspace/runs/g1-dev
PYTHONPATH="$PWD" python /usr/local/bin/run_viewer.py deploy/deploy_mujoco/deploy_mujoco.py turn.yaml
```

새 창에서는 공개 보행 정책이 G1을 왼쪽으로 돌린다. `PYTHONPATH="$PWD"`를 지정하면 제어 코드가 현재 작업 폴더에서 `turn.yaml`, 장면과 가중치를 찾는다. 설정을 또 바꿨다면 창을 닫고 같은 명령을 다시 실행한다. 공식 원본과 비교할 때는 셸에서 `g1-play`를 실행한다. [공식 G1 설정](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/deploy_mujoco/configs/g1.yaml)

## 4. 내 Python 제어 로직 적용하기

예를 들어 **처음 3초는 전진하고 그다음에는 왼쪽으로 돌게** 만들 수 있다. 호스트 편집기에서 작업 복사본의 **`deploy/deploy_mujoco/deploy_mujoco.py`**를 연다. `obs[6:9] = cmd * cmd_scale`을 찾아 다음처럼 바로 위에 한 줄을 추가한다. 두 줄의 들여쓰기를 맞춘다.

```python
cmd[:] = [0.3, 0.0, 0.0] if d.time < 3.0 else [0.0, 0.0, 0.5]
obs[6:9] = cmd * cmd_scale
```

파일을 저장한다. 보행 창이 열려 있으면 닫고 **3단계의 Python 실행 명령**을 다시 입력한다. 시뮬레이션이 처음부터 시작해 물리 시간 `d.time`이 3초가 되는 순간 목표가 바뀐다. 수정할 때마다 같은 컨테이너에서 이 과정을 반복한다.

## 5. 새 Python 파일로 G1 관절값 읽기

호스트 편집기에서 작업 폴더 바로 아래에 **`read_knee.py`**를 만든다. 이 파일은 G1 장면을 새로 불러와 보행 정책 없이 물리 시간을 1초 진행한 뒤 왼쪽 무릎 각도를 출력한다. [MuJoCo의 관절 이름으로 상태 읽기](https://mujoco.readthedocs.io/en/3.2.3/python.html#named-access)

```python
import mujoco

model = mujoco.MjModel.from_xml_path("resources/robots/g1_description/scene.xml")
data = mujoco.MjData(model)
while data.time < 1.0:
    mujoco.mj_step(model, data)

joint_name = "left_knee_joint"
knee_angle = data.joint(joint_name).qpos[0]
print(f"{data.time:.2f} s  {joint_name} = {knee_angle:.3f} rad")
```

**컨테이너 셸**에서 아래 명령을 실행한다. `joint_name`을 `"right_knee_joint"`로 바꿔 저장하고 같은 명령을 다시 실행하면 오른쪽 무릎값을 확인할 수 있다.

```bash
cd /workspace/runs/g1-dev
python read_knee.py
```

**정책으로 걷는 도중의 각도**를 확인하려면 작업용 `deploy_mujoco.py`의 `obs[6:9] = cmd * cmd_scale` 바로 아래에 `print(d.time, d.joint("left_knee_joint").qpos[0])`를 같은 들여쓰기로 추가하고 3단계 명령으로 실행한다. 이때 `d`는 화면에서 걷고 있는 G1의 상태다.

[시뮬레이터 실행과 버전](README.md) · [Unitree 공식 보행 정책 구성](../locomotion-training-data.md)
