<!-- Author: Codex (IIC) -->
# 실기체에서 계단을 볼 때 기록하는 데이터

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
