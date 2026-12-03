<!-- Author: Codex (IIC) -->
# G1 EDU 실기체와 공식 Isaac Gym 비교

연구실의 **실제 G1 EDU는 허리 3축을 포함한 29축 기체**다. 아래에서 비교하는 학습 과제는 **Unitree RL Gym의 원본 `--task=g1`**이다. 현재 PC의 기본 재생 환경인 MuJoCo는 배포된 `motion.pt`와 `g1.yaml`을 사용한다. Isaac Gym 학습 과제는 허리가 고정된 모델에서 다리 12축으로 목표 속도를 추종한다. 현재 구성으로는 다리 보행 정책을 학습·재생할 수 있다. 출고 보행기의 모드 전환, 움직이는 허리에 따른 카메라 시선, 실물 계단 측정 정확도는 각각 별도의 검증이 필요하다. [Sim · 공식 MuJoCo 실행 방법](sim/README.md) · [공식 G1 과제 설정](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_config.py) · [실기체 모델과 현장 기록](teleop-802-501-comparison.md)

## 보행·모드·API

정책이 학습한 환경·데이터와 실제로 받을 수 있는 파일은 [Unitree 공식 G1 학습 구성과 공개 가중치](locomotion-training-data.md)에 정리했다.

| 항목 | 실제 G1 EDU | 공식 Isaac Gym 학습 과제 | 앞으로 비교할 방법 |
| --- | --- | --- | --- |
| 보행 제어와 가중치 | PC2의 텔레옵이 목표 속도를 보내면 기체 내장 보행기가 관절 동작을 만든다. 출고 보행기의 가중치와 공개 연구용 가중치가 같은지는 확인되지 않았다. | 47개 관측으로 다리 12축의 목표각을 계산한다. `play.py`는 학습 체크포인트 `model_*.pt`를 읽는다. 이 PC의 1회 학습 파일은 설치 검증용이다. | 충분히 학습된 정책을 선택하고, 동일한 초기 발 배치·목표 속도·명령 지속시간에서 전진 변위, 회전각, 정지 후 이동 거리를 비교한다. |
| 보행 모드(FSM) | `GetFsmId()`로 현재 모드를 읽는다. 연구실 실기체는 501에서 정면 출발을 관찰했다. 802에서는 발 배치에 따라 첫발이 달라졌다. | 원본 과제는 속도 목표를 자체 생성한다. 출고 FSM이나 501·502 전환은 제공하지 않는다. 과거 사용자 정의 심에서 **502를 기립 대기로 지정**한 기록은 실기체의 기본 모드를 뜻하지 않는다. | 실기체는 기체 소프트웨어 버전과 요청·응답 FSM을 기록한다. 심은 목표 속도와 보행 결과를 기록한다. 심의 속도 추종 실험으로 출고 모드 전환을 판정할 수 없다. |
| 조작 명령과 API | SDK2 `LocoClient`의 `GetFsmId`, `SetFsmId`, `Move`, `StopMove`는 Unitree 공식 함수다. PC2 컨테이너의 `g1 teleop`, `8 → Enter`, `i`, `k`와 기본 연결 `eth0`·DDS 도메인 0은 연구실 도구의 설정이다. | 공식 진입점은 `train.py`와 `play.py`다. PhysX 환경에서 정책을 실행하며 로봇의 DDS `sport` 서비스는 실행하지 않는다. | 향후 별도 실험에서 키보드를 연결한다면 전진·측방·회전 목표와 시각을 공통 형식으로 기록한다. 실기체의 RPC 수락 여부와 심에서 실제 적용한 속도를 각각 남긴다. |

Unitree가 공개한 `deploy/pre_train/g1/motion.pt`는 MuJoCo·실기체 **저수준 배포 예제**용 TorchScript다. 이 경로에서는 정책이 다리 12축을 제어하고, 허리·팔 17축에는 별도의 PD 자세 목표가 주어진다. PC2에서 내장 보행기에 접속하는 `g1 teleop`에는 이 파일을 로드하는 단계가 없다. [공개 가중치](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/pre_train/g1/motion.pt) · [공식 저수준 배포 설정](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/deploy_real/configs/g1.yaml)

모드 번호는 기체와 보행기 버전에 맞춰 해석한다. 공식 SDK의 `Start()`는 500을 요청하고 `StandUp()`은 4를 요청한다. 연구실 기체의 501·802 관찰 결과와 예전 심의 502 정의는 각각의 기록에서 확인할 수 있다. [Unitree 고수준 보행 문서](https://support.unitree.com/home/en/G1_developer/sport_services_interface) · [공식 C++ SDK](https://github.com/unitreerobotics/unitree_sdk2/blob/aaf69cb56c9d5ed63d8b284008ec3a8ab999bec1/include/unitree/robot/g1/loco/g1_loco_client.hpp) · [연구실 키 매핑](../src/g1_teleop/control.py) · [현장 모드 비교](teleop-802-501-comparison.md) · [과거 심의 502 정의](https://github.com/tokengeoji/g1-edu-loco/blob/fe625356a15df37c78bdb6b31c52821f2f4f71c3/simulation/session/fsm.py#L9-L22)

## 관절과 센서

| 항목 | 실제 G1 EDU | 공식 Isaac Gym 학습 과제 | 제안하는 센서 실험 |
| --- | --- | --- | --- |
| 관절·허리 | 29축의 각도와 각속도를 읽을 수 있다. 허리 요·롤·피치가 움직이면 몸통에 장착된 센서의 자세도 달라진다. | 다리 12축의 기준 자세 대비 각도와 각속도를 쓴다. 허리 요는 고정 조인트이고 롤·피치에는 독립 자유도가 없다. | 먼저 실제 모터 0–11과 심의 다리 관절을 이름·부호·라디안 단위로 맞춘다. 허리에 따른 시선 변화는 별도 29축 모델에서 실측 허리각과 골반 자세를 재생해 비교한다. |
| IMU·발 접촉 | 골반 IMU의 각속도와 자세 쿼터니언을 읽는다. 실제 발이 처음 뜨거나 닿는 시각은 영상 등 동기화한 관측으로 확인한다. | PhysX의 몸체 각속도와 몸체 좌표계의 중력 방향을 정책에 넣는다. 발 접촉력은 보상에, 골반 접촉은 에피소드 종료 판정에 쓴다. | 양쪽 좌표계·시간축을 먼저 맞춘 뒤 몸체 기울기, 각속도와 접지 시각을 비교한다. |
| 머리 D435i 깊이 | 연구실 PC2에서 640×480 `16UC1` 깊이 프레임을 받았다. 유효 픽셀의 값에 해당 스트림의 깊이 단위를 곱하면 광축 방향 거리(m)를 얻는다. | URDF에 `d435_link`가 있지만 깊이 영상은 생성하지 않는다. | 실측 장착 자세와 내부 보정값으로 픽셀 광선을 생성한다. 계단·바닥·로봇 몸체와의 최근접 교차점을 구해 깊이 영상을 만든다. |
| Unitree 전방 RGB | 전방 RGB와 머리 D435i 깊이는 별도 스트림이다. 각각 광학 좌표계와 촬영 시각을 확인해야 한다. | 뷰어는 외부 시점이다. 로봇 시점의 RGB 프레임은 기본 출력에 없다. | RGB 카메라를 해당 장착 위치에 따로 두고 색 영상을 렌더링한다. 깊이와 겹쳐 볼 때는 두 카메라 사이의 실측 위치·회전과 촬영 시각 차이를 적용한다. |
| 라이다 | 장착 상태와 수신된 점군의 프레임·주기를 현장에서 확인해야 한다. 카메라 수신 기록만으로는 점군 수신을 확인할 수 없다. | `mid360_link`는 장착 위치를 표현한다. 기본 과제는 점군을 출력하지 않는다. | 점군을 쓰는 실험에서 실기체 샘플을 확보한 뒤 빔 방향·스캔 시각·거리 범위를 맞춘다. |
| 모터 온도·배터리 | PC2의 `g1 health eth0`가 모터 온도와 배터리 상태를 읽는다. | 물리 엔진은 관절 운동과 토크를 계산한다. 모터 열 모델과 배터리 텔레메트리는 제공하지 않는다. | 화면·경보는 출처를 표시한 실측 기록 재생으로 시험한다. 온도 예측이 필요해지면 전류·하중·온도 기록으로 열 모델을 따로 보정한다. |

관절·IMU의 실기체 필드는 `rt/lowstate`를 읽는 공식 저수준 배포 예제에서 대조할 수 있다. 카메라 표의 실측 근거는 연구실의 전방 RGB와 D435i 수신 기록이다. [공식 관측·보상 코드](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_env.py) · [공식 저수준 배포 코드](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/deploy_real/deploy_real.py) · [URDF 센서 부착부](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/g1_description/g1_12dof.urdf#L520-L564) · [현장 카메라 기록](camera-check.md#field) · [온도·배터리 모니터](../src/g1_health_monitor/README.md)

## 제안하는 첫 실험 · 정지한 G1에서 계단 깊이 비교

이 절은 **향후 실험 설계**다. 공식 `--task=g1`은 기준으로 보존하고, 카메라·지형을 추가한 실험은 별도 과제로 둔다.

1. **실물 기준을 기록한다.** 줄자로 단높이와 디딤면 깊이를 잰다. 로봇을 정지시킨 뒤 원시 깊이, 무효값, 깊이 단위, 카메라 내부 보정값, 장착 위치·각도, 촬영 시각을 함께 저장한다. RGB도 사용하면 두 스트림의 보정과 시각을 각각 남긴다. [현장 계단 기록 절차](stair-analysis.md#data)
2. **같은 시점에서 가상 깊이를 만든다.** D435i의 픽셀별 시선으로 광선을 쏘고 가장 먼저 만난 표면을 찾는다. 광학 좌표계에서 단위 광선이 `d`, 교차점까지의 거리가 `t`이면 저장할 깊이는 `Z = t × d_z`다. 카메라 정면과 평행한 벽을 찍었을 때 중앙과 가장자리의 Z가 같아야 한다. RGB는 별도의 렌더링 카메라로 만든다. [RealSense 좌표·투영 정의](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0) · [Hiking in the Wild의 깊이 생성 방법](https://arxiv.org/html/2601.07718v1#S3.SS2)
3. **같은 분석 코드로 오차를 잰다.** 실물 깊이와 가상 깊이를 동일한 계단 분석기에 넣어 줄자 대비 단높이·디딤면 깊이의 오차(cm), 거리별 무효 픽셀률을 비교한다. 카메라가 움직일 때는 프레임과 관절·IMU 사이의 시각 차이도 잰다. 실측한 오차와 지연을 기준으로 누락·잡음을 추가한다. [연구실 계단 분석](stair-analysis.md) · [지형·로봇 자체 가림과 센서 지연을 다룬 RPL 연구](https://rpl-humanoid.github.io/)
4. **보행 중 측정으로 확장한다.** 정지 상태의 오차를 확인한 뒤 실측한 골반·허리 궤적을 29축 모델에 재생한다. 같은 계단에서 머리 흔들림이 깊이와 치수 추정에 주는 영향을 정지 시험과 비교한다. 계단을 **측정**하는 단계까지는 기존 보행 정책에 영상을 넣을 필요가 없다. 깊이를 보고 **발 디딜 곳을 바꾸는 보행**은 깊이를 입력으로 학습한 정책을 따로 평가한다. [깊이 기반 보행 정책 연구](https://rpl-humanoid.github.io/static/rpl.pdf)

실행 절차는 환경별 가이드를 따른다. [Real · 실기체 PC2](real/README.md) · [Sim · 공식 MuJoCo](sim/README.md) · [별도 Isaac Gym 학습·재생](../simulation/isaacgym/README.md)
