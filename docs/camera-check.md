<!-- Author: Codex (IIC) -->
# G1 PC2 카메라 발행과 Windows 수신 확인

연구실 G1의 **PC2**에서 Unitree 전방 RGB와 D435i 깊이 영상을 발행·중계하고, **Windows PC**에서 두 영상을 확인한다. [Windows Docker 준비](windows-development-pc.md#1-windows-개발-컨테이너-준비)

<a id="field"></a>

## 실기체에서 확인한 카메라 상태

운영자는 Docker 컨테이너에 D435i의 USB 장치를 전달한 뒤 카메라 인식과 영상 표시를 확인했다. 장치 전달에는 PC2에서 찾은 장치 경로를 `--device`로 지정한다. [USB 장치 전달 절차](https://github.com/tokengeoji/g1-edu-loco/blob/b07ca7f897962c7e5cd8fc4e87e6b5ae50a43b05/docs/container-creation-ko.md#L24-L30)

| 관측일 | 현장 기록 |
| --- | --- |
| 2026-12-01 | G1 컨테이너에서 **Unitree 전방 RGB**와 **머리 D435i 깊이** 프레임을 모두 수신했다. 각각 `/g1/unitree_front/color/image_raw`와 `/g1/head/depth/image_rect_raw`로 수신하는 서로 다른 영상 소스다. [현장 확인 범위](https://github.com/tokengeoji/g1-edu-loco/blob/b07ca7f897962c7e5cd8fc4e87e6b5ae50a43b05/docs/camera-ros2-ko.md#L85) · [토픽 대응표](https://github.com/tokengeoji/g1-edu-loco/blob/b07ca7f897962c7e5cd8fc4e87e6b5ae50a43b05/docs/operator-features-ko.md#L67-L86) |
| 2026-11-30 | PC2에서 `/g1_head_camera`가 발행한 **640×480 `16UC1` 깊이 프레임 82장**을 ROS 도메인 0에서 **4초 동안** 수신했다. 네이티브 DDS에서도 같은 영상의 픽셀값을 확인했다. 별도 Windows ROS 2 관측에서는 같은 해상도의 깊이 영상이 **약 30 Hz**로 수신됐다. [PC2 프레임·픽셀 관측](https://github.com/tokengeoji/g1-edu-loco/blob/c9d334ae2978c7e774950221036045e1ebd71023/docs/windows-depth-monitor.md#L52) · [Windows 수신과 CameraInfo 기록](https://github.com/tokengeoji/g1-edu-loco/pull/4) |
| 2026-11-23 | 전방 DDS 컬러는 디코딩했고 당시 컨테이너에서 머리 깊이의 ROS 발행자·수신 프레임은 각각 0이었다. [당일 관측과 실험 수신기](teleop-802-evidence.md#같은-날의-카메라계단-상태) |

깊이 수신까지 확인됐으므로 계단 실험에서는 촬영한 계단의 실행 ID로 원본 깊이·내부 파라미터·자세 보정과 줄자 실측치를 연결한다. 위 수신 기록에는 실계단 치수와 줄자 대비 오차가 제시돼 있지 않다. [계단 기록·검증 절차](stair-analysis.md#data)

## PC2에서 영상 발행 확인

PC2에 SSH로 접속하고 실행 중인 운영 컨테이너를 연다. 새 PC2 셸이 필요할 때도 같은 명령으로 들어간다.

```bash
docker exec -it jsj-g1-tools bash
```

**PC2 컨테이너 내부 · 이미 발행 중인 영상 찾기**

```bash
G1_CAMERA_IFACE=eth0 G1_CAMERA_DOMAIN=0 g1 camera discover --seconds 5
```

`ros_images`에서 아래 두 토픽 각각의 `samples_received`가 1 이상이면 Windows 중계 단계로 간다.

| 원본 영상 | 현장 ROS 2 토픽 | 수신 형식 |
| --- | --- | --- |
| Unitree 전방 RGB | `/g1/unitree_front/color/image_raw` | 640×360, `bgr8` |
| 머리 D435i 깊이 | `/g1/head/depth/image_rect_raw` | 640×480, `16UC1`, 밀리미터 |

깊이 발행자가 없고 PC2 컨테이너에 전달된 D435i를 사용할 수 있으면 **별도 PC2 컨테이너 셸**에서 다음을 실행한다. 첫 깊이 프레임 발행 메시지가 나오면 셸을 열어 둔다. 다른 프로그램이 해당 장치를 사용 중이면 그 프로그램이 발행하는 깊이·보정 토픽을 확인한다. 전방 RGB는 별도 소스다. RGB 토픽이 없을 때는 현장의 전방 RGB 발행기 상태를 확인한다. [컨테이너에 USB 전달](real/README.md#create) · [현장 전방 RGB 발행기 기록](experiments/2026-11-23-front-rgb/README.md)

```bash
G1_CAMERA_IFACE=eth0 G1_CAMERA_DOMAIN=0 g1 camera start --stream depth
```

이 발행기는 기본 640×480, 30 fps로 깊이 영상을 요청한다. RealSense SDK의 깊이 단위를 읽어 밀리미터로 환산하며 0은 유효 거리가 없는 픽셀이다. `/g1/head/depth/camera_info`에는 깊이 영상과 같은 시각·광학 프레임의 보정 정보를 발행한다. 센서 QoS는 Best Effort, Volatile이다. D435i 자체의 컬러도 함께 발행하는 `g1 camera start`는 `/g1/head/color/image_raw`와 해당 `camera_info`를 추가한다.

## PC2에서 중계하고 Windows에서 보기

**PC2 컨테이너 내부 · 새 셸에서 영상 중계 유지**

```bash
G1_CAMERA_IFACE=eth0 G1_CAMERA_DOMAIN=0 g1 camera remote serve \
  --color-topic /g1/unitree_front/color/image_raw --color-info-topic /g1/unitree_front/color/camera_info
```

중계기는 전방 RGB와 해당 보정 정보(발행되는 경우), D435i 깊이·보정 정보와 `/lowstate`를 구독한다. 이 셸을 열어 두고 **Windows PowerShell**에서 개발 컨테이너를 연결한다. Windows 브라우저에서 컬러와 깊이가 모두 갱신되는지 확인한다. [Windows에서 SSH 수신과 브라우저 열기](windows-development-pc.md#3-windows에서-실시간으로-보기)

## PC2에서 원본 깊이 기록

**컨테이너 내부 · G1 PC2에서 발행 중인 깊이를 5초간 기록**

```bash
G1_CAMERA_IFACE=eth0 G1_CAMERA_DOMAIN=0 g1 camera record-ros \
  --run "head-$(date +%Y%m%d-%H%M%S)" --seconds 5 \
  --depth-topic /g1/head/depth/image_rect_raw --info-topic /g1/head/depth/camera_info \
  --depth-scale-m 0.001
```

여기서 `0.001`은 이 발행기의 출력 1밀리미터를 미터로 바꾸는 값이다. 다른 발행기의 깊이 단위는 해당 드라이버에서 확인한다. [RealSense SDK 파이썬 예제](https://github.com/realsenseai/librealsense/tree/v2.54.1/wrappers/python/examples) · [RealSense ROS 보정 정보](https://github.com/realsenseai/realsense-ros/blob/960306819f45006ca3f903aa046bed32c509679a/realsense2_camera/src/base_realsense_node.cpp#L795) · [계단 실험 데이터 기록](operator-features-ko.md#record-depth)

## 프레임이 들어오지 않을 때

PC2 컨테이너에서 아래 명령으로 ROS 2 영상, 전방 DDS 영상 바이트와 USB 깊이 경로를 각각 진단한다. 5초는 경로별 관측 시간이다. 이미 D435i를 발행하고 있다면 USB 경로가 점유 중이어도 ROS에서 표본을 받을 수 있다.

```bash
G1_CAMERA_IFACE=eth0 G1_CAMERA_DOMAIN=0 g1 camera check --seconds 5
```

| 출력 | 판독 |
| --- | --- |
| `ros.ros_images`에서 `samples_received > 0` | 해당 토픽에서 영상 메시지를 수신했다. 메시지 헤더의 프레임, 인코딩과 발행자가 예상한 소스인지 확인한다. |
| `front_video_dds.reader_matches > 0`이면서 `samples_read = 0` | DDS 구독자가 발행자와 연결됐지만 관측 시간에 유효한 메시지가 오지 않았다. |
| `front_video_dds.status = DDS_NO_SAMPLES`, `reader_matches = 0` | 발행자는 탐색됐고 구독자 매칭은 관측되지 않았다. `incompatible_qos_events > 0`이면 Cyclone DDS가 QoS 불일치를 보고했다. |
| `front_video_dds.samples_with_video_bytes > 0` | 하나 이상의 메시지에 영상 바이트가 있다. 이 검사는 코덱·영상 내용을 디코딩하지 않는다. 설치 SDK의 형식은 해상도별 바이트 배열을, 현장 발행자의 형식은 해상도 값과 영상 바이트 배열을 담는다. |
| `usb_depth.frames_with_valid_depth > 0`, `depth_scale_m > 0` | D435i에서 Z16 깊이 프레임을 받았고 0이 아닌 픽셀과 SDK가 읽은 미터 환산값을 확인했다. |
| `usb_depth.frames > 0`, `frames_with_valid_depth = 0` | 받은 프레임에서 유효 거리 픽셀이 하나도 없었다. 계단 치수를 추정할 관측이 부족하다. |
| `usb_depth.status = DEVICE_NOT_VISIBLE` | 현재 컨테이너의 SDK에서 장치를 찾지 못했다. [USB 장치 확인 방법](real/README.md#create)으로 PC2의 장치 목록과 컨테이너에 전달한 장치 경로를 비교한다. |
| `DEVICE_BUSY` 또는 `DEPTH_PROFILE_UNSUPPORTED` | 점유한 프로그램이 제공하는 깊이 토픽을 확인한다. 프로필 오류라면 `g1 camera probe-usb`에서 장치가 지원하는 조합을 보고 `--width`, `--height`, `--fps`로 선택한다. |

종료 코드 0은 세 입력 경로 중 하나 이상에서 표본을 받았다는 뜻이다. 계단 계산에 사용할 깊이는 같은 시각·광학 프레임의 `16UC1` 영상과 `CameraInfo`, 검증한 깊이 스케일을 함께 확인한다.

[Unitree G1 Depth Camera Routine](https://support.unitree.com/home/en/G1_developer/depth_camera_instruction) · [Unitree Python SDK 전방 영상 메시지 정의](https://github.com/unitreerobotics/unitree_sdk2_python/blob/814556d15970dd2ecf1c9984e845ca02ab07e206/unitree_sdk2py/idl/unitree_go/msg/dds_/_Go2FrontVideoData_.py)
