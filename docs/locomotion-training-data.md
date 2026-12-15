<!-- Author: Codex (IIC) -->
# Unitree 공식 G1 모델과 보행 정책

## G1 EDU 29축 · Unitree RL Lab

이 PC의 29축 개발 장면에서는 Unitree가 공개한 C++ 제어기 `g1_ctrl`이 `velocity/v0` 보행 정책을 실행한다. 공개 배포물에는 제어기 소스, FSM 전환과 자세를 정의한 `config.yaml`, 학습된 `exported/policy.onnx`, 관절 순서·기본 자세·게인이 담긴 `params/deploy.yaml`이 들어 있다. 이 배포 폴더에는 가중치를 만든 실행의 원시 궤적과 로그가 없다. 실기체 출고 보행기와의 가중치 일치 여부도 확인되지 않았다. [공개 ONNX](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0/exported/policy.onnx) · [공식 배포 설정](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0/params/deploy.yaml)

공개된 Isaac Lab 학습 과제에서는 로봇이 평지에서 속도 명령을 추종한다. 정책 입력은 몸체 각속도·중력 방향·속도 명령 각 3개와 관절각·관절속도·직전 행동 각 29개로 한 시점에 96개다. 5시점의 값 480개로 다리 12축, 허리 3축, 팔·손목 14축의 목표각을 20 ms마다 계산한다. 카메라 영상과 LiDAR 점군은 이 정책의 입력에 포함되지 않는다. [학습 지형](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py#L21-L49) · [정책 관측과 행동](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py#L165-L205)

## G1 다리 12축 · Unitree RL Gym

Unitree RL Gym의 G1 학습 과제는 평지에서 전진·측방·회전 속도 명령을 추종한다. MuJoCo 배포 예제는 허리와 팔이 고정된 모델에서 좌우 다리 각 6개, 총 12개 관절을 제어한다. [공식 G1 모델 XML](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/g1_description/g1_12dof.xml) · [G1 학습 과제](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_config.py)

**공식 배포 예제(Sim2Sim)**는 `g1.yaml`로 장면을 열고 Unitree의 TorchScript 가중치 `motion.pt`를 읽는다. 초기 전진 목표는 0.5 m/s, 물리 간격은 2 ms, 정책 주기는 20 ms다. 배포 파일의 SHA-256은 `cf668f75b90d1abf73d2b87612a6e76bccc61ff7e083b63582d3f6aaa3c1759d`다. [공식 설정](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/deploy_mujoco/configs/g1.yaml) · [공개 가중치](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/pre_train/g1/motion.pt)

### 12축 학습 데이터 수집

공개된 학습 코드는 Isaac Gym의 PhysX 평면에서 G1을 움직인다. 현재 정책이 다리 관절의 목표각을 정하면 시뮬레이터가 다음 자세와 속도, 보상, 종료 여부를 계산한다. 학습기는 이렇게 직접 생성한 경험을 모아 PPO로 정책을 갱신한다. 속도 명령은 10초마다 다시 뽑고, 마찰·몸체 질량·외란과 관측 잡음을 변화시킨다. [환경·명령 생성 코드](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/base/legged_robot.py) · [기본 학습 설정](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/base/legged_robot_config.py) · [G1 전용 설정](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_config.py)

- **정책 입력 47개**는 몸체 각속도 3, 중력 방향 3, 목표 속도 3, 관절각 12, 관절 각속도 12, 직전 행동 12, 보행 위상의 사인·코사인 2개다. 학습 시 가치함수는 몸체 선속도 3개까지 포함한 50개 값을 받는다. [관측 생성 코드](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_env.py)
- **행동 12개**로 양쪽 다리의 목표각 `기준각 + 0.25 × 행동`을 정한다. 학습 환경의 물리 스텝은 5 ms이고 정책은 20 ms마다 동작한다. 보상에는 목표 속도 추종, 몸체 자세와 높이, 보행 위상에 맞는 발 접촉과 들림, 지지발 미끄러짐이 반영된다. [제어·보상 설정](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_config.py) · [발 접촉·높이 계산](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_env.py)
- **한 번의 PPO 반복**에서 기본 설정은 환경 4,096개 × 환경당 24스텝으로 98,304개 전이를 수집한다. 버퍼에는 관측·행동·보상·종료 여부와 정책 확률·가치 추정에 쓰이는 값이 저장된다. [학습 루프](https://github.com/leggedrobotics/rsl_rl/blob/2ad79cf0caa85b91721abfe358105f869a784121/rsl_rl/runners/on_policy_runner.py#L83-L142) · [수집 버퍼](https://github.com/leggedrobotics/rsl_rl/blob/2ad79cf0caa85b91721abfe358105f869a784121/rsl_rl/storage/rollout_storage.py#L53-L138)

### 12축 정책의 공개 범위

Unitree 커밋 `276801e46c5d433564f24658bac64f254b7d2d4b`에서 확인되는 자료는 학습 코드·기본 설정과 배포 가중치다. 해당 가중치를 만든 실행의 원시 궤적, 학습 로그, 시드, 실제 반복 횟수는 이 버전에 포함돼 있지 않다. [Unitree 원본 저장소](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b) · [G1 배포 파일](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/pre_train/g1)

[이 PC에서 29축 개발 장면과 12축 공식 예제 실행](sim/README.md) · [연구실 실험과 별도 연구 자료 보관함](experiments/locomotion-notes.md)
