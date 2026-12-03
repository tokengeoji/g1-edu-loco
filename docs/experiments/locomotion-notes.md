<!-- Author: Codex (IIC) -->
# 보행 실험 기록과 별도 연구 자료

이 페이지에는 연구실의 설치 확인용 학습 기록, 실기체 보행 평가, 다른 프로젝트가 공개한 전신 보행·계단 자료를 보관한다. Unitree RL Gym의 G1 평지 보행 모델과 공식 학습 설정은 [공식 보행 정책과 학습 데이터](../locomotion-training-data.md)에서 확인한다.

## 이 PC에서 남긴 실제 학습 기록

2026-12-03에 RTX 3080과 Isaac Gym Preview 4로 `Dec03_05-26-16_smoke`를 실행했다. 학습 명령은 `python legged_gym/scripts/train.py --task=g1 --headless --num_envs=64 --max_iterations=1 --run_name=smoke`였다. 64개 환경 각각에서 0.48초 분량을 수집했다. **1,536은 스텝 표본 수**다. 1회 학습의 목적은 생성한 체크포인트를 원본 재생기가 읽는지 확인하는 것이었다. [당시 Isaac Gym 학습·재생 절차](../../simulation/isaacgym/README.md)

| 자료 | 위치와 해석 |
| --- | --- |
| 원본 이벤트와 CSV | [TensorBoard 이벤트 원본](2026-12-03-g1-rlgym-smoke/events.out.tfevents.smoke)과 [읽기용 CSV](2026-12-03-g1-rlgym-smoke/scalars.csv)를 함께 제공한다. CSV는 원본의 스칼라 27개를 `step,tag,value`로 옮겼다. 단일 반복을 기록해 각 태그에 표본이 1개씩 있다. |
| 수집과 결과 | `Perf/collection time` 0.671초, `Perf/learning_time` 0.280초, `Train/mean_reward` 0.00966148. 이 값만으로 보행 거리·안정성·실기체 성능을 평가할 수 없다. |
| 로컬 체크포인트 | 시뮬레이션 컨테이너의 `logs/g1/Dec03_05-26-16_smoke/model_1.pt`. SHA-256 `82e42153f7e4c3e8fa13d07ae13c187a61db0b504c7f697a789476c1fc92350e`. 이 실행에는 1,536개 개별 전이를 저장한 파일이 없다. |

## 별도 29축 정책과 내려받을 수 있는 참조 동작

**Unitree RL Lab 29축 속도 정책** 공개 학습 설정은 Isaac Lab에서 속도 명령을 추종하며, 한 시점의 몸체 각속도·중력·명령과 29축의 관절각·각속도·직전 행동을 묶은 96개 값을 5시점 쌓는다(총 480개). 정책은 29개 관절 목표를 만든다. `velocity/v0`에 공개된 것은 `exported/policy.onnx`와 `params/deploy.yaml`이다. 해당 배포 폴더로는 이 ONNX를 학습시킨 정확한 궤적이나 반복 횟수를 확인할 수 없다. 예전 29축 심의 허리·골반 측정값은 배포된 정책으로 걸어 본 결과다. [학습 과제](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py) · [배포 파일](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0) · [당시 실험 기록](https://github.com/tokengeoji/g1-edu-loco/blob/fe625356a15df37c78bdb6b31c52821f2f4f71c3/simulation/isaacgym/README.md)

**Hiking in the Wild의 계단·보행 참조 동작** 저자들은 모델 예측 제어(MPC)로 만든 걸음과 NOKOV로 측정한 사람의 계단·단차 움직임을 로봇에 맞춰 변환해 보행 참조 자료를 구성했다. 논문에 보고된 보행 자료는 50 Hz, 총 379.62초다. 별도로 학습한 달리기에는 LAFAN에서 선택한 1.54초를 썼다. 학습에서는 시뮬레이터에서 정책이 생성한 몸 움직임을 참조 동작과 비교하는 판별기(AMP)를 사용한다. 로봇 시점의 깊이는 가상 지형과 로봇 형상에서 생성한다. [논문 수집 방법 §III-E](https://arxiv.org/html/2601.07718v1#S3.SS5) · [깊이 생성 §III-B](https://arxiv.org/html/2601.07718v1#S3.SS2)

실제 참조 자료는 저자의 **InstinctMJ 배포 폴더**에서 `parkour_motion_reference/parkour_motion_without_run_retargetted.npz`와 짝을 이루는 `parkour_motion_without_run.yaml`을 받으면 된다. 이 NPZ는 로봇에 맞게 변환한 모션을 담는다. 전체 PPO 학습 이력과 사람의 원본 카메라 영상은 이 파일의 제공 범위 밖이다. 한국어 설치 문서에는 파일 해시와 확인 명령이 있다. 연구실의 별도 MuJoCo 계단 예제는 저자의 Stair 미리보기용 깊이 인코더와 행동 정책 ONNX를 불러와 평가한다. 이 실험의 참조 자료를 Unitree 공식 평지 정책 학습에 사용했다는 근거는 없다. [저자 다운로드 안내](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/README.md) · [데이터 폴더](https://drive.google.com/drive/folders/1B2AP5MEC5hDF7w5ws9oIiRKStL_gRxhE) · [NPZ 해시 확인](../../simulation/policy/instinctmj-ko.md) · [별도 계단 정책 재생](../../simulation/policy/README.md)

**저자 원본 파일을 열어 확인한 값**은 다음과 같다. NPZ는 2,737,714바이트이고 SHA-256은 `7cfb7c1dcaa6f2a55a13c4849be9e17b4c960ce4015c500ac0ddfb9d77f4ba5b`이다. [참조 동작 NPZ 받기](https://drive.google.com/file/d/1WKmb-gZz5syDaWXz2btrlo5l5a9Neak1/view) · [짝이 되는 YAML 받기](https://drive.google.com/file/d/1vpPJh92TxMR6XQcplJz_ltkJfnKfAWaf/view)

| NPZ 필드 | 원본에 담긴 값 |
| --- | --- |
| `framerate`, `joint_names` | 50 Hz, 관절 이름 29개. 이름 배열로 관절 열 순서를 확인할 수 있다. |
| `joint_pos` | 18,982프레임 × 29관절. 첫 표본에서 마지막 표본까지의 시간은 (18,982 − 1) / 50 = 379.62초다. |
| `base_pos_w`, `base_quat_w` | 각 프레임의 몸체 위치 3개와 자세 쿼터니언 4개. 파일에는 깊이 영상·정책 행동 로그확률·PPO 보상 배열이 없다. |


## 실기체 501·802 모드 평가

연구실은 실제 G1 EDU의 내장 보행기에 속도 명령을 보내고 관절 피드백·목표각과 로봇 변위를 기록했다. 출고 보행기를 학습한 원래 데이터·보상·수집 횟수는 공개 자료에서 확인되지 않았다. [501·802 모드 현장 관찰](../teleop-802-501-comparison.md) · [802 시험의 표본 수와 기록 분석](2026-11-23-teleop/README.md)
