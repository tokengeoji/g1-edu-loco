<!-- Author: Codex (IIC) -->
# G1 EDU 29축에서 적용하는 하드웨어 한계

계단 정책과 PC2 텔레옵의 29축 MuJoCo 실행기는 **목표 명령과 물리 계산 결과를 모두 검사한다.** 명령이 각도·속도·토크 한계를 넘으면 모터에 적용할 값을 제한한다. 물리 엔진이 충돌·관성 때문에 한계를 초과하는 다음 상태를 계산하면 **그 스텝 전체를 폐기하고 직전 상태에서 정지한다.** 연구실 기본 장면의 검사 간격은 2 ms다. [계단 정책](../../simulation/policy/rollout.py) · [텔레옵 구동기](../../simulation/mujoco/official/public_world.py) · [검사 구현](../../simulation/mujoco/g1_hardware.py)

실행 전에는 장면 속 로봇의 질량·관성, 관절 축과 감쇠, 발의 충돌 형상·접촉 설정을 고정된 버전의 Unitree 원본과 대조한다. 바닥에 계단이나 경사로를 추가할 수 있다. 로봇의 질량이나 발 모양을 바꾸거나 관절 한계를 원본보다 넓힌 장면은 실행 단계에서 거부한다. 이 검사는 연구실 29축 실행 경로에 적용된다. Unitree 12축 원본 예제는 별도 실행 경로다. [모델 대조 코드](../../simulation/mujoco/g1_model_check.py)

## 좌우 관절별 적용값

G1 EDU 29축, 고정 모형 손, 추가 적재물 없는 기본 모델 기준이다. 방향과 영점은 각 Unitree 관절의 로컬 축을 따른다. 각도는 읽기 쉽도록 도(°)로 반올림해 표시했다. 실행기는 원래 radian 정밀도로 비교한다. 속도와 토크는 양방향 절댓값의 상한이다. 토크는 모터가 관절에 가하는 토크이며 표의 최댓값은 연속 사용 정격을 의미하지 않는다.

| SDK 인덱스 | 관절 | 최소 ~ 최대 각도 (°) | 최대 속도 (rad/s) | 최대 모터 토크 (N·m) |
| ---: | --- | ---: | ---: | ---: |
| 0 | `left_hip_pitch_joint` | -145.00 ~ 154.00 | 32 | 88 |
| 1 | `left_hip_roll_joint` | -30.00 ~ 170.00 | 20 | 88 |
| 2 | `left_hip_yaw_joint` | -158.00 ~ 158.00 | 32 | 88 |
| 3 | `left_knee_joint` | 0.00 ~ 165.00 | 20 | 120 |
| 4 | `left_ankle_pitch_joint` | -50.00 ~ 30.00 | 37 | 50 |
| 5 | `left_ankle_roll_joint` | -15.00 ~ 15.00 | 37 | 50 |
| 6 | `right_hip_pitch_joint` | -145.00 ~ 154.00 | 32 | 88 |
| 7 | `right_hip_roll_joint` | -170.00 ~ 30.00 | 20 | 88 |
| 8 | `right_hip_yaw_joint` | -158.00 ~ 158.00 | 32 | 88 |
| 9 | `right_knee_joint` | 0.00 ~ 165.00 | 20 | 120 |
| 10 | `right_ankle_pitch_joint` | -50.00 ~ 30.00 | 37 | 50 |
| 11 | `right_ankle_roll_joint` | -15.00 ~ 15.00 | 37 | 50 |
| 12 | `waist_yaw_joint` | -150.00 ~ 150.00 | 32 | 88 |
| 13 | `waist_roll_joint` | -29.79 ~ 29.79 | 37 | 50 |
| 14 | `waist_pitch_joint` | -29.79 ~ 29.79 | 37 | 50 |
| 15 | `left_shoulder_pitch_joint` | -177.00 ~ 153.00 | 37 | 25 |
| 16 | `left_shoulder_roll_joint` | -91.00 ~ 129.00 | 37 | 25 |
| 17 | `left_shoulder_yaw_joint` | -150.00 ~ 150.00 | 37 | 25 |
| 18 | `left_elbow_joint` | -60.00 ~ 120.00 | 37 | 25 |
| 19 | `left_wrist_roll_joint` | -113.00 ~ 113.00 | 37 | 25 |
| 20 | `left_wrist_pitch_joint` | -92.50 ~ 92.50 | 22 | 5 |
| 21 | `left_wrist_yaw_joint` | -92.50 ~ 92.50 | 22 | 5 |
| 22 | `right_shoulder_pitch_joint` | -177.00 ~ 153.00 | 37 | 25 |
| 23 | `right_shoulder_roll_joint` | -129.00 ~ 91.00 | 37 | 25 |
| 24 | `right_shoulder_yaw_joint` | -150.00 ~ 150.00 | 37 | 25 |
| 25 | `right_elbow_joint` | -60.00 ~ 120.00 | 37 | 25 |
| 26 | `right_wrist_roll_joint` | -113.00 ~ 113.00 | 37 | 25 |
| 27 | `right_wrist_pitch_joint` | -92.50 ~ 92.50 | 22 | 5 |
| 28 | `right_wrist_yaw_joint` | -92.50 ~ 92.50 | 22 | 5 |

**시뮬레이션 컨테이너 내부**에서 현재 장면 파일로부터 반올림 전 29축 범위를 JSON으로 확인한다. 이 명령은 로봇을 움직이지 않는다.

```bash
g1-sim limits --terrain stairs
```

## 공개 자료의 값이 다를 때

- **각도와 모터 한계.** Unitree 29축 URDF의 각도·최대 속도·최대 토크와 MuJoCo XML의 관절 정지점·모터 출력 범위를 관절 이름으로 연결한다. G1 EDU 제품 사양에도 값이 있으면 두 범위가 겹치는 쪽만 적용한다. 예를 들어 무릎은 URDF에 −0.087267 rad와 139 N·m가 있지만 제품 사양은 0~165°와 120 N·m다. 실험에서 허용하는 무릎 범위는 **0~165°, 20 rad/s, 120 N·m**다. 좌우 고관절 롤의 가동 방향은 서로 반대다. [Unitree 29축 URDF](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/g1_description/g1_29dof.urdf) · [Unitree MuJoCo 모터·관절](https://github.com/unitreerobotics/unitree_mujoco/blob/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/g1/g1_29dof.xml) · [Unitree G1 EDU 제품 사양](https://www.unitree.com/g1/)
- **고관절 롤.** URDF는 32 rad/s·88 N·m, Unitree RL MJLab의 7520-22 모델은 20 rad/s·139 N·m를 제시한다. 이 불일치에는 보수적으로 **20 rad/s·88 N·m**를 적용한다. 계단 정책 배포 설정이나 편집한 장면의 한계가 더 좁으면 그 값을 따른다. [Unitree 모터와 관절의 대응](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/2d393b4a0b12fa03df4abe09fe63fa45c31675b3/src/assets/robots/unitree_g1/g1_constants.py)
- **실제 기체와의 대응 범위.** 발목과 허리 pitch/roll에는 병렬 링크가 있다. 공개 모델의 관절별 범위만으로는 두 축의 자세 조합에 따른 개별 모터 토크·속도, 충돌 충격의 구조 강도, 연속 구동 발열·전류 제한·배터리 전압에 따른 출력 저하를 보증할 수 없다. 제품의 팔 하중도 자세에 따라 달라진다. 실험은 손에 짐을 들지 않은 조건이며, 해당 기체의 캘리브레이션·허리 잠금·펌웨어 제한과 맞는지, 전류·열·전압까지 적합한지는 **실기체 미검증**으로 남긴다. [Unitree 병렬 링크 모델 설명](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/2d393b4a0b12fa03df4abe09fe63fa45c31675b3/src/assets/robots/unitree_g1/g1_constants.py#L159-L175) · [실기체에서 수집하는 상태](../real/stair-data.md)

## 초과 시 무엇이 기록되는가

1. 명령 단계에서는 위치 목표의 범위와 주기당 변화량을 제한한다. 실제 관절 속도가 한계에 닿으면 그 방향으로 더 가속하는 모터 토크를 차단하고 감속 방향 토크를 허용한다. 계단 정책의 원본 가중치는 그대로 사용한다.
2. 물리 계산 후 29축의 각도·속도·구동 토크를 검사한다. 한 축이라도 초과하거나 유한하지 않은 값이 나오면 후보 상태를 폐기한다. 계단 정책은 `hardware_limit_exceeded`로 종료한다. 텔레옵에서는 `g1-sim status`의 `hardware_limits`에서 거부 시각과 관절을 확인하고 `g1-sim reset`으로 새로 시작한다.
3. 결과표에서 상단 도달과 한계 준수를 함께 만족한 실행만 성공이다. 예를 들어 7.5 cm 계단에서 2.734초 후보의 왼쪽 발목 피치가 허용 범위를 0.000111 rad 벗어나, 마지막 채택 시각은 2.732초였다. `hardware_limits`의 초과량은 **폐기한 후보 상태의 진단값**이다. `hardware_qualified_landing`은 공개 관절 한계를 적용한 시뮬레이션 판정이다. [조건별 결과와 재현 방법](../experiments/2026-12-07-stair-policy/README.md) · [정책 데이터 흐름](stair-data.md)
