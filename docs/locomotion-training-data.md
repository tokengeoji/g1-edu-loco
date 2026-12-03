<!-- Author: Codex (IIC) -->
# G1 보행 정책은 어디서 어떤 데이터로 학습했나

이 PC에서 기본으로 띄우는 **MuJoCo는 Unitree가 배포한 정책을 재생**한다. 아래 학습 기록은 별도 Isaac Gym 환경에서 로봇을 움직이며 새 데이터를 수집한 결과다. 저장소에서 받을 수 있는 Unitree의 `motion.pt`는 학습이 끝난 정책이다. 제조사는 이 파일을 만든 실행의 원시 궤적을 해당 버전에 함께 배포하지 않았다. 실제로 열어 볼 수 있는 자료는 아래와 같다. [Sim · 공식 MuJoCo 시작 가이드](sim/README.md)

| 대상 | 수집 환경과 데이터 | 확인하거나 내려받을 자료 |
| --- | --- | --- |
| **공식 G1 평지 보행 학습 · 다리 12축** | Isaac Gym Preview 4의 PhysX 평면에서 현재 정책이 행동하고, 물리 상태·속도 추종 보상·종료 여부를 수집한다. 학습 시 카메라나 사람의 보행 시범을 입력하지 않는다. | [공식 환경·학습 코드](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym) · [Unitree 배포용 TorchScript](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/pre_train/g1/motion.pt) |
| **이 PC에서 실행한 1회 학습** | RTX 3080, 위 공식 환경 64개에서 24스텝씩 수집했다. 1,536개 전이로 PPO 업데이트를 한 번 했다. 남은 데이터는 체크포인트와 집계 로그다. | [TensorBoard 지표 27개 CSV](experiments/2026-12-03-g1-rlgym-smoke/scalars.csv) · [TensorBoard 원본 이벤트](experiments/2026-12-03-g1-rlgym-smoke/events.out.tfevents.smoke) |
| **이전에 사용한 Unitree RL Lab 전신 속도 정책 · 29축** | Unitree가 공개한 별도 Isaac Lab 과제는 평지 속도 명령과 29축 관절 상태를 사용해 PPO로 학습한다. 예전 사용자 정의 Isaac Gym에서는 공개 ONNX를 불러와 보행을 평가했다. | [Unitree 29축 학습 환경](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py) · [공개 ONNX와 배포 설정](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0) |
| **별도 계단 연구 · Hiking in the Wild** | 논문은 MPC로 합성한 걸음과 사람이 계단·단차를 오르는 모션캡처를 로봇 관절에 대응시킨 동작을 보행 참조로 사용했다. 정책은 지형에서 직접 행동하며 깊이와 몸 상태도 관측했다. | [논문 §III-E](https://arxiv.org/html/2601.07718v1#S3.SS5) · [저자 배포처의 참조 모션 NPZ·설정·체크포인트](https://drive.google.com/drive/folders/1B2AP5MEC5hDF7w5ws9oIiRKStL_gRxhE) |
| **실제 G1 EDU의 출고 보행기와 연구실 기록** | 501·802 출고 보행기의 원래 학습 데이터·보상·수집 횟수는 확인되지 않았다. 연구실은 이미 탑재된 보행기에 속도를 요청하고 관절 피드백·목표각과 변위를 기록했다. | [실기체 501·802 관찰](teleop-802-501-comparison.md) · [802 시험 표본 수와 CSV 재계산 방법](experiments/2026-11-23-teleop/README.md). 해당 자료의 용도는 학습된 보행기의 **평가**다. |

## 공식 12축 과제의 수집 환경

| 수집 조건 | 공개 코드의 기본 설정 |
| --- | --- |
| 모델·지면 | `g1_12dof.urdf`의 좌우 다리 각 6축. 평면 위에서 학습한다. G1 설정 클래스 이름에 `Rough`가 들어가지만 이 원본 과제는 지면 평면을 생성한다. |
| 물리·제어 주기 | 물리는 5 ms, 정책은 물리 4스텝마다 1회(20 ms, 50 Hz). 에피소드 길이는 기본 20초이며 자세가 크게 기울거나 골반 충돌 조건을 만족하면 일찍 초기화한다. |
| 목표 명령 | 초기화할 때와 이후 10초마다 전후·좌우 속도(각 −1~+1 m/s)와 목표 방위(−3.14~+3.14 rad)를 뽑는다. 현재 방위와의 오차로 목표 회전속도를 계산하고 ±1 rad/s로 제한한다. 작은 평면 속도 명령은 0으로 처리한다. |
| 환경 변화 | 훈련 환경별 마찰계수 0.1~1.25, 몸체 추가 질량 −1~+3 kg을 사용한다. 5초 간격으로 골반의 수평 속도 두 성분을 각각 −1.5~+1.5 m/s에서 뽑은 값으로 설정해 외란을 준다. 정책이 읽는 각속도·중력 방향·관절 위치·속도에는 잡음을 더한다. |
| 수집 규모 | 기본 4,096개 환경 × 환경당 24번의 정책 결정 = **PPO 반복당 98,304개 전이**. 설정된 10,000회를 모두 수행하면 계산상 983,040,000개다. 이 수치로 제조사 배포 파일의 실제 학습량이나 시드를 확정할 수는 없다. |

공식 `play.py`는 평가를 위해 관측 잡음, 마찰 무작위화, 주기적 밀기 교란을 끈다. 재생 영상으로 학습 중 발생한 모든 조건을 볼 수는 없다. [환경 공통 설정](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/base/legged_robot_config.py) · [지면·명령 생성·초기화](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/base/legged_robot.py) · [G1별 설정](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_config.py) · [재생 설정](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/scripts/play.py)

### 한 스텝에 수집하는 값

| 학습에 쓰는 값 | 구성과 용도 |
| --- | --- |
| 정책 입력 47개 | 몸체 각속도 3 + 몸체 좌표계의 중력 방향 3 + 목표 속도 3 + 기준 자세 대비 다리 관절각 12 + 관절 각속도 12 + 직전 동작 12 + 보행 위상의 사인·코사인 2. 보행 위상 주기는 0.8초다. |
| 가치함수 입력 50개 | 위 구성에 시뮬레이터가 아는 몸체 선속도 3개를 더해 기대 보상을 추정한다. 정책을 재생할 때의 입력은 47개다. |
| 행동 12개 | 정책에서 다리별 행동을 샘플링한다. 각 관절의 `기준각 + 0.25 × 행동`을 목표각으로 삼고 PD 제어 결과를 토크 한계 안에서 적용한다. |
| 보상·종료 | 목표 선속도·회전속도 추종, 몸체 높이·기울기, 위상에 따른 발 접촉과 발 들기, 지지발 미끄러짐, 급격한 동작 변화 등을 평가한다. 스텝별 보상과 에피소드 종료 여부를 함께 기록한다. |

수집할 때는 **현재 정책 → 행동 → PhysX 계산 → 다음 관측·보상**을 반복한다. RSL-RL은 관측·행동·보상·종료·가치 예측·행동 로그확률·순환 신경망 상태를 메모리에 모은다. 24스텝 뒤 예상 누적 보상과 행동의 상대적 이점(advantage)을 계산해 PPO로 정책을 갱신하고, 다음 반복에서 버퍼를 재사용한다. 이 구조로 저장한 `model_*.pt`에는 모델·옵티마이저 상태와 반복 번호가 들어간다. 파일로 내보내지 않은 스텝별 궤적은 체크포인트에서 복구할 수 없다. [관측·보상 생성](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_env.py) · [수집·학습 루프](https://github.com/leggedrobotics/rsl_rl/blob/2ad79cf0caa85b91721abfe358105f869a784121/rsl_rl/runners/on_policy_runner.py#L83-L142) · [버퍼 항목](https://github.com/leggedrobotics/rsl_rl/blob/2ad79cf0caa85b91721abfe358105f869a784121/rsl_rl/storage/rollout_storage.py#L53-L138)

## 이 PC에서 남긴 실제 학습 기록

2026-12-03에 RTX 3080과 Isaac Gym Preview 4로 `Dec03_05-26-16_smoke`를 실행했다. 학습 명령은 `python legged_gym/scripts/train.py --task=g1 --headless --num_envs=64 --max_iterations=1 --run_name=smoke`였다. 64개 환경 각각에서 0.48초 분량을 수집했다. **1,536은 스텝 표본 수**다. 1회 학습의 목적은 생성한 체크포인트를 원본 재생기가 읽는지 확인하는 것이었다. [당시 Isaac Gym 학습·재생 절차](../simulation/isaacgym/README.md)

| 자료 | 위치와 해석 |
| --- | --- |
| 원본 이벤트와 CSV | [TensorBoard 이벤트 원본](experiments/2026-12-03-g1-rlgym-smoke/events.out.tfevents.smoke)과 [읽기용 CSV](experiments/2026-12-03-g1-rlgym-smoke/scalars.csv)를 함께 제공한다. CSV는 원본의 스칼라 27개를 `step,tag,value`로 옮겼다. 단일 반복을 기록해 각 태그에 표본이 1개씩 있다. |
| 수집과 결과 | `Perf/collection time` 0.671초, `Perf/learning_time` 0.280초, `Train/mean_reward` 0.00966148. 이 값만으로 보행 거리·안정성·실기체 성능을 평가할 수 없다. |
| 로컬 체크포인트 | 시뮬레이션 컨테이너의 `logs/g1/Dec03_05-26-16_smoke/model_1.pt`. SHA-256 `82e42153f7e4c3e8fa13d07ae13c187a61db0b504c7f697a789476c1fc92350e`. 이 실행에는 1,536개 개별 전이를 저장한 파일이 없다. |
| 제조사 파일 | [Unitree 원본 motion.pt](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/pre_train/g1/motion.pt)의 SHA-256은 `cf668f75b90d1abf73d2b87612a6e76bccc61ff7e083b63582d3f6aaa3c1759d`다. 이 파일은 MuJoCo·실기체 저수준 배포 예제가 읽는 TorchScript다. 고정한 버전에서 제조사 학습의 실행별 로그·원시 전이·G1 학습용 체크포인트는 확인되지 않았다. |

## 별도 29축 정책과 내려받을 수 있는 참조 동작

**Unitree RL Lab 29축 속도 정책.** 공개 학습 설정은 Isaac Lab에서 속도 명령을 추종하며, 한 시점의 몸체 각속도·중력·명령과 29축의 관절각·각속도·직전 행동을 묶은 96개 값을 5시점 쌓는다(총 480개). 정책은 29개 관절 목표를 만든다. `velocity/v0`에 공개된 것은 `exported/policy.onnx`와 `params/deploy.yaml`이다. 해당 배포 폴더로는 이 ONNX를 학습시킨 정확한 궤적이나 반복 횟수를 확인할 수 없다. 예전 29축 심의 허리·골반 측정값은 배포된 정책으로 걸어 본 결과다. [학습 과제](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py) · [배포 파일](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0) · [당시 실험 기록](https://github.com/tokengeoji/g1-edu-loco/blob/fe625356a15df37c78bdb6b31c52821f2f4f71c3/simulation/isaacgym/README.md)

**Hiking in the Wild의 계단·보행 참조 동작.** 저자들은 모델 예측 제어(MPC)로 만든 걸음과 NOKOV로 측정한 사람의 계단·단차 움직임을 로봇에 맞춰 변환해 보행 참조 자료를 구성했다. 논문에 보고된 보행 자료는 50 Hz, 총 379.62초다. 별도로 학습한 달리기에는 LAFAN에서 선택한 1.54초를 썼다. 학습에서는 시뮬레이터에서 정책이 생성한 몸 움직임을 참조 동작과 비교하는 판별기(AMP)를 사용한다. 로봇 시점의 깊이는 가상 지형과 로봇 형상에서 생성한다. [논문 수집 방법 §III-E](https://arxiv.org/html/2601.07718v1#S3.SS5) · [깊이 생성 §III-B](https://arxiv.org/html/2601.07718v1#S3.SS2)

실제 참조 자료는 저자의 **InstinctMJ 배포 폴더**에서 `parkour_motion_reference/parkour_motion_without_run_retargetted.npz`와 짝을 이루는 `parkour_motion_without_run.yaml`을 받으면 된다. 이 NPZ는 로봇에 맞게 변환한 모션을 담는다. 전체 PPO 학습 이력과 사람의 원본 카메라 영상은 이 파일의 제공 범위 밖이다. 한국어 설치 문서에는 파일 해시와 확인 명령이 있다. 연구실의 별도 MuJoCo 계단 예제는 저자의 Stair 미리보기용 깊이 인코더와 행동 정책 ONNX를 불러와 평가한다. 이 실험의 참조 자료를 Unitree 공식 평지 정책 학습에 사용했다는 근거는 없다. [저자 다운로드 안내](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/README.md) · [데이터 폴더](https://drive.google.com/drive/folders/1B2AP5MEC5hDF7w5ws9oIiRKStL_gRxhE) · [NPZ 해시 확인](../simulation/policy/instinctmj-ko.md) · [별도 계단 정책 재생](../simulation/policy/README.md)

**저자 원본 파일을 열어 확인한 값**은 다음과 같다. NPZ는 2,737,714바이트이고 SHA-256은 `7cfb7c1dcaa6f2a55a13c4849be9e17b4c960ce4015c500ac0ddfb9d77f4ba5b`이다. [참조 동작 NPZ 받기](https://drive.google.com/file/d/1WKmb-gZz5syDaWXz2btrlo5l5a9Neak1/view) · [짝이 되는 YAML 받기](https://drive.google.com/file/d/1vpPJh92TxMR6XQcplJz_ltkJfnKfAWaf/view)

| NPZ 필드 | 원본에 담긴 값 |
| --- | --- |
| `framerate`, `joint_names` | 50 Hz, 관절 이름 29개. 이름 배열로 관절 열 순서를 확인할 수 있다. |
| `joint_pos` | 18,982프레임 × 29관절. 첫 표본에서 마지막 표본까지의 시간은 (18,982 − 1) / 50 = 379.62초다. |
| `base_pos_w`, `base_quat_w` | 각 프레임의 몸체 위치 3개와 자세 쿼터니언 4개. 파일에는 깊이 영상·정책 행동 로그확률·PPO 보상 배열이 없다. |
