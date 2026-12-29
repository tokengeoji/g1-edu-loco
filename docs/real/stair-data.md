<!-- Author: Codex (IIC) -->
# 실기체에서 계단을 볼 때 기록하는 데이터

[PC2에서 동결한 계단 정책 점검하기](stair-policy.md)에서 기존 기록을 재생하거나 정지 중인 기체의 USB·DDS 입력으로 추론한다. 보행 제어권은 유지한다.

<a id="teleop-inputs"></a>

## 기존 teleop에서 선택하는 2초 센서 점검

[실기체 텔레옵의 수동 잠금](../../src/g1_teleop/README.md)에서 `s`로 속도 0을 요청한다. 작업자가 정지를 확인하고 Enter를 누르면 별도 읽기 전용 프로세스가 아래 신호를 수집한다. USB 카메라 서버와 GUI는 필요 없다.

- D435i에서 기존 SDK의 640×480 Z16, 60 Hz 프로필을 요청한다. 장치가 알려 준 내부 보정과 깊이 단위로 B0가 사용하는 영상 영역의 18×32개 지점을 추출한다. 전체 영상은 보관하지 않는다. 카메라 장착 각도와 위치는 이 과정에서 측정되지 않는다.
- `rt/lowstate`에서 직렬 모드의 29축 각도·각속도·추정 토크를 읽는다. [Unitree G1 공식 예제](https://github.com/unitreerobotics/unitree_sdk2/blob/aaf69cb56c9d5ed63d8b284008ec3a8ab999bec1/example/g1/low_level/g1_ankle_swing_example.cpp)의 `rt/secondary_imu`에서 몸통 쿼터니언·각속도를 받는다. `rt/odommodestate`에서 수평 속력과 회전 속도를 확인한다.
- PC2의 단조 시계로 본 네 신호의 수신 시각 차이가 최대 40 ms인 자료만 남긴다. 이는 진단용 필터다. 영상 노출 시각과 기체 시계의 동기, 발 접지, 안전 정지, 첫 단까지의 골반 기준 거리는 확인할 수 없다. 빈 표본, 중복·역순 시각, 기체 신호 누락이 있으면 기록 또는 검산이 실패할 수 있다.
- 기록은 컨테이너의 `/workspace/runs/stair-input-<시각>/state/`에 `manifest.json`과 압축한 `inputs.npz`로 남는다. 별도 센서 점검에서만 새 경로를 만든다.

[개발 PC용 B0 검산 코드](../../evaluation/hardware/b0_replay.py)는 위 두 파일이 있는 디렉터리와 기존 `gpu1_physxfit_200` 평가 묶음을 입력받는다. NumPy 1.20 이상과 ONNX Runtime이 필요하다. B0의 U346 Actor, 깊이 인코더, F200 보정과 관절 설정의 SHA-256을 확인한다. 시간순 입력을 50 Hz로 재표본화하고 영상에는 추가 20 ms를 적용한다. 첫 1초 정지 후 0.50 m/s 가상 명령을 넣어 목표 관절각과 기록된 각도의 최대 차이, 목표 범위를 벗어난 틱 수를 보고한다. 로봇은 이 목표에 반응하지 않았으므로 추종 성능이나 완주율로 해석할 수 없다.

**개발 PC 터미널 · 저장소 루트, 기록을 확보한 경우**

```bash
python3 evaluation/hardware/b0_replay.py "${G1_STAIR_STATE:?센서 기록의 state 경로}"
```

네 신호의 수신 시각 중 가장 늦은 시각에 해당 행을 사용할 수 있다고 본다. 첫 행이 완성되면 20 ms 간격으로 그때까지 완성된 최신 행을 선택한다. 영상도 그 행보다 뒤에 수신한 자료를 쓰지 않는다. 첫 프레임으로 초기 이력을 채운다. 카메라 수신 시각을 기준으로 부여하는 20 ms는 가정이며, 실제 노출·전송 지연의 측정값이 아니다.

2026년 12월 29일 개발 PC에서 합성 입력 120쌍과 실제 B0 모델로 100회 추론을 확인했다. 첫 행 이후 관절·몸통 IMU가 카메라보다 각각 5 ms·4 ms 늦게 도착하는 [합성 시험](../../evaluation/hardware/test_b0_replay.py)에서 아직 수신되지 않은 값을 참조하는 경우가 수정 전 39회에서 0회로 줄었다. 네 가지 시간 정렬 검사를 호스트와 MuJoCo 컨테이너에서 통과했다.

실기체에 명령을 발행하는 코드는 검산기에 없다. 정지 중 측정한 신호와 가상의 이전 명령으로 B0의 출력을 계산한다. 평지 보행기의 직전 목표각, 실제 발 하중과 제동 자세, 수동 전환의 추가 피드백과 물리 응답은 재현하지 않는다. 실제 USB·DDS 연결, ARM64 이미지 빌드와 실제 기체 제어권 전환은 검증하지 않았다.

[고정된 SDK의 제어권 전환 API](https://github.com/unitreerobotics/unitree_sdk2/blob/aaf69cb56c9d5ed63d8b284008ec3a8ab999bec1/include/unitree/robot/g1/loco/g1_loco_client.hpp#L186-L211)는 이 기능에서 호출하지 않는다. 실기 501에서의 전환 지원 여부, 제어 명령 지연 및 중단 시 동작, 센서 장착 보정, 양발 하중과 첫 목표각의 연속성은 확인되지 않았다. 저수준 제어 작업에는 [실기체 운용 규칙](../../AGENTS.md)이 적용된다.

## 기존 카메라와 모니터의 상세 기록

**G1 PC2에 USB로 연결한 D435i**에서 깊이를 얻고 PC2에서 기록한다. Windows 개발 PC는 SSH를 통해 영상을 확인하는 곳이다. 깊이 픽셀은 카메라 광축 방향의 거리이므로, 단높이를 알려면 촬영 당시 카메라 자세로 3차원 점을 바닥 기준 좌표로 옮겨야 한다. [연결·영상 확인](README.md#camera) · [보정 및 측정 절차](../stair-analysis.md#data)

| 단계 | 현재 실기체 코드가 받는 값 | 변환·사용처 |
| --- | --- | --- |
| USB → PC2 | RealSense SDK의 깊이 `Z16`(uint16), 장치의 깊이 단위(m/단위), 활성 프로필의 해상도·초점거리·주점·왜곡 계수. 원시값 0은 결측 | `g1 camera start`는 기본 640×480·30 Hz의 컬러·깊이를 요청한다. 깊이를 장치 단위에서 mm로 환산해 `/g1/head/depth/image_rect_raw`에 `16UC1`로 발행한다. D435i 컬러는 `/g1/head/color/image_raw`의 BGR8이다. 센서마다 원래 광학 프레임과 그 시각의 `camera_info`를 발행한다. |
| ROS → 깊이 기록 | `g1 camera record-ros`가 정류된 깊이와 `CameraInfo`를 같은 `(frame_id, header.stamp)`로 짝지음 | 보정값과 영상 크기를 검사한 뒤 2차원 uint16 배열을 저장한다. 이 발행기에서는 750이 0.750 m이고 0은 결측이다. 다른 발행기의 단위는 해당 발행기에서 확인한다. |
| 깊이 → 계단 치수 | `depth/frames/*.npy`의 픽셀, `depth/manifest.json`의 내부 보정·단위, 해당 정지 자세에서 별도로 실측한 광학→중력 좌표 변환 | SDK 역투영으로 3차원 점을 복원하고 바닥 기준으로 변환한다. 수평면, 이웃 면 사이의 경계, 단높이와 확인 가능한 디딤면 폭·깊이를 계산한다. 0인 픽셀은 빈 관측으로 유지한다. |
| 기체 → 별도 상태 기록 | Unitree SDK2의 DDS `rt/lowstate`에 있는 29축 관절각·속도·추정 토크, 기체 IMU의 쿼터니언·각속도·가속도, 기체 tick | `g1 monitor record`가 같은 실험 이름 아래 `state/samples.jsonl`에 PC2의 단조 수신 시각과 함께 기록한다. 관절과 IMU의 출처는 G1 기체다. |

[실물 카메라의 발행·깊이 변환](../../src/g1stairs/camera/publish.py) · [깊이와 CameraInfo 짝짓기](../../src/g1stairs/camera/ros_depth.py) · [광학→중력 좌표 변환](../../src/g1stairs/geometry/projection.py) · [관절·기체 IMU 구독](../../src/g1stairs/monitoring/telemetry.py)

**촬영 시각과 수신 시각.** ROS 기록기의 `depth/frames.jsonl`에는 영상의 `ros_header_stamp_ns`와 PC2에서 받은 `host_rx_monotonic_ns`가 함께 남는다. 프로젝트 발행기는 카메라가 시스템 시각을 주면 그 값을 사용하고, 하드웨어 시각이면 스트림별 첫 수신 때 구한 오프셋으로 ROS 시각에 맞춘다. USB 직접 기록을 선택한 경우에는 장치 프레임 번호·시각(ms)·시계 종류·PC2 수신 시각을 남기고 SDK에서 읽은 m/단위를 적용한다. 두 기록 경로 모두 깊이 전용이며 RGB, D435i 자체 IMU, 발 접촉을 함께 저장하지 않는다. [USB 원시 프레임 읽기](../../src/g1stairs/camera/realsense.py) · [기록 파일 형식](../../src/g1stairs/camera/__main__.py)

**보행 중에 추가로 필요한 연결.** 같은 실험 이름은 두 기록의 폴더를 공유하게 한다. 카메라 노출 시각과 기체 샘플의 시계 오차·수신 지연은 따로 확인해야 한다. 전방 카메라는 몸통을 따라 움직이므로, 각 프레임 시각에 대응하는 자세와 허리·다리 관절을 장착 변환과 결합해야 발을 기준으로 첫 단까지의 거리를 구할 수 있다. 현재 실기체 측정기는 보정 때와 같은 정지 자세에서 치수를 구한다. 실기체 텔레옵은 기체의 내장 보행기에 속도를 보내며, 연구용 깊이 정책으로 기체를 구동하는 경로는 시뮬레이터에서 검증한 단계다. [실기체 계단 측정과 판정 범위](../stair-analysis.md) · [시뮬레이터의 계단 정책 입력](../sim/stair-data.md)
