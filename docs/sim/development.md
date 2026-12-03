<!-- Author: Codex (IIC) -->
# MuJoCo에서 G1 장면과 내 제어 코드 개발하기

**호스트 편집기**에서 `~/g1-edu-loco-sim/runs/g1-dev`를 열고, **컨테이너 셸**에서 같은 폴더 `/workspace/runs/g1-dev`의 프로그램을 실행한다. 호스트에서 셸에 들어가는 명령은 `docker exec -it jsj-g1-mujoco-official bash`다. 아래 셸 명령은 모두 이 컨테이너 안에서 입력한다.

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
