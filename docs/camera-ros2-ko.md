<!-- Author: Codex (IIC) -->
# 공식 ROS 2와 RViz2에서 D435i 컬러·깊이 보기

PC2가 발행 중인 `sensor_msgs/msg/Image`를 공식 `ros2 topic` 명령으로 확인하고, Windows의 기본 RViz2에서 컬러와 깊이를 각각 `Image` 디스플레이로 연다.

## 영상 토픽

| 영상 | ROS 2에서 선택할 이름 | Cyclone DDS의 전송 이름 | PC2 프로젝트 발행 형식 |
| --- | --- | --- | --- |
| D435i 컬러(RGB) | `/g1/head/color/image_raw` | `rt/g1/head/color/image_raw` | `bgr8` |
| D435i 깊이 | `/g1/head/depth/image_rect_raw` | `rt/g1/head/depth/image_rect_raw` | `16UC1`, 밀리미터 |

두 이미지의 ROS 2 메시지 타입은 `sensor_msgs/msg/Image`다. 표의 ROS 2 이름과 `rt/` 이름은 각 영상의 같은 발행을 가리킨다. RViz2에는 ROS 2 이름을 입력한다. Unitree의 `rt/frontvideostream`에는 별도 DDS 타입의 압축 전방 컬러 영상이 들어온다. 이 스트림을 RViz2로 보려면 `sensor_msgs/msg/Image`를 내보내는 ROS 2 영상 발행 경로가 필요하다. [ROS 2의 DDS 이름 매핑](https://design.ros2.org/articles/topic_and_service_names.html#ros-specific-namespace-prefix) · [PC2 이미지 발행 코드](../src/g1stairs/camera/publish.py)

발행 노드에 따라 이름과 인코딩은 달라진다. 예를 들어 RealSense 공식 ROS 래퍼의 기본 네임스페이스에서는 `/camera/camera/color/image_raw`와 `/camera/camera/depth/image_rect_raw`가 나온다. 현장에서는 `ros2 topic list -t`의 실제 이름을 사용한다. [RealSense ROS 래퍼](https://github.com/realsenseai/realsense-ros#camera-name-and-camera-namespace)

## 1. PC2에서 발행과 프레임 수신 확인

**G1 호스트 · PC2의 기존 운영 컨테이너 접속**

```bash
docker exec -it jsj-g1-tools bash
```

**컨테이너 내부 · 공식 ROS 2 Foxy CLI로 발행자와 수신율 확인**

```bash
source /opt/g1/ros_env.sh
export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="eth0"/></Interfaces></General></Domain></CycloneDDS>'
ros2 topic list -t --no-daemon --spin-time 3
ros2 topic info /g1/head/color/image_raw --verbose
ros2 topic info /g1/head/depth/image_rect_raw --verbose
```

**컨테이너 내부 · 영상별로 한 명령씩 실행하고 `Ctrl+C`로 종료**

```bash
ros2 topic hz /g1/head/color/image_raw
ros2 topic hz /g1/head/depth/image_rect_raw
```

`Publisher count`는 발행자 수를 보여 준다. `average rate`가 연속 출력되면 해당 셸에서 프레임을 실제로 받고 있다. 인코딩과 해상도도 필요하면 해당 토픽에 `ros2 topic echo <토픽> sensor_msgs/msg/Image --qos-profile sensor_data --no-arr`를 실행해 `encoding`, `width`, `height`를 읽고 멈춘다. [Foxy echo 옵션](https://github.com/ros2/ros2cli/blob/foxy/ros2topic/ros2topic/verb/echo.py)

컬러 발행자가 없으면 PC2 운영자가 현재 카메라 발행기에서 컬러가 켜졌는지 확인한다. 이 저장소의 운영 발행기가 필요한 경우 같은 카메라를 쓰는 세션과 조율한 뒤 [프로젝트 RGB·깊이 발행 절차](camera-check.md#usb에서-실시간-컬러깊이-영상-켜기)를 따른다. `DEVICE_BUSY`가 나오면 USB를 점유 중인 발행기가 제공하는 토픽부터 확인한다.

## 2. Windows에서 공식 ROS 2로 직접 구독

Windows 11 x64에서 공식 **ROS 2 Lyrical Windows 바이너리**를 설치한다. 설치 안내의 Pixi 의존성 설치와 동봉된 사전 설정을 완료한다. 연구실 스위치에 Windows PC를 유선으로 연결한 뒤 `192.168.123.0/24`의 배정된 주소를 사용한다. 아래는 현장에서 사용한 Windows 주소 `192.168.123.99`와 ROS 도메인 `0`을 기준으로 한다. 유선 주소가 다르면 `NetworkInterface`의 `address` 값을 해당 PC 주소로 바꾼다. [공식 Windows 설치 안내](https://github.com/ros2/ros2_documentation/blob/lyrical/source/Get-Started/Installation/Windows-Install-Binary.rst) · [Cyclone DDS 네트워크 설정](https://cyclonedds.io/docs/cyclonedds/latest/config/network_interfaces.html)

**Windows 명령 프롬프트(cmd) · 공식 ROS 2 바이너리를 압축 해제한 디렉터리**

```bat
pixi shell
```

**Windows 명령 프롬프트(cmd) · 위 Pixi 셸 안에서 ROS 2와 유선 DDS 설정**

```bat
call local_setup.bat
set "ROS_DOMAIN_ID=0"
set "RMW_IMPLEMENTATION=rmw_cyclonedds_cpp"
set "ROS_AUTOMATIC_DISCOVERY_RANGE=SYSTEM_DEFAULT"
set "ROS_LOCALHOST_ONLY="
set "ROS_STATIC_PEERS="
set "CYCLONEDDS_URI=<CycloneDDS><Domain><General><Interfaces><NetworkInterface address='192.168.123.99'/></Interfaces><AllowMulticast>spdp</AllowMulticast></General></Domain></CycloneDDS>"
ros2 topic list -t --no-daemon --spin-time 5
```

**Windows 명령 프롬프트(cmd) · Lyrical에서 실제 프레임의 인코딩 각각 확인**

```bat
ros2 topic echo /g1/head/color/image_raw sensor_msgs/msg/Image --field encoding --once --timeout 8 --no-daemon --qos-profile sensor_data
ros2 topic echo /g1/head/depth/image_rect_raw sensor_msgs/msg/Image --field encoding --once --timeout 8 --no-daemon --qos-profile sensor_data
```

프로젝트 발행기에서 컬러 프레임을 받으면 `bgr8`, 깊이 프레임을 받으면 `16UC1`이 출력된다. 연속 수신율은 같은 셸에서 `ros2 topic hz <토픽>`으로 확인한다. 새 터미널에서도 같은 Pixi 및 ROS 2 환경과 DDS 설정을 적용한다. [Lyrical echo 옵션](https://github.com/ros2/ros2cli/blob/lyrical/ros2topic/ros2topic/verb/echo.py)

## 3. 기본 RViz2에서 컬러·깊이 화면 두 개 열기

**Windows 명령 프롬프트(cmd) · 같은 ROS 2 환경에서 공식 RViz2 실행**

```bat
rviz2
```

1. 왼쪽 **Displays → Add → Image**에서 컬러 디스플레이를 추가한다. **Topic** 행의 값을 `/g1/head/color/image_raw`로 정한다.
2. **Add → Image**를 다시 선택하고 두 번째 디스플레이의 **Topic**을 `/g1/head/depth/image_rect_raw`로 정한다.
3. 두 디스플레이에서 **Topic**을 펼친다. PC2 프로젝트 발행기 기준으로 **Reliability Policy**는 `Best Effort`, **Durability Policy**는 `Volatile`, **Transport Hint**는 `raw`로 맞춘다. 다른 발행기를 쓰는 경우 `ros2 topic info <토픽> --verbose`의 QoS를 확인한다.
4. 각 디스플레이의 **Status: Ok**와 두 Image 패널의 영상 갱신을 확인한다. 깊이의 **Normalize Range**는 표시 범위를 자동으로 정해 명암을 조정한다. 3D 영역의 `No tf data`는 고정 좌표계 상태이며, 2D 영상 수신 여부는 Image 패널에서 확인한다. [RViz2 공식 Image 디스플레이](https://github.com/ros2/rviz/blob/lyrical/rviz_default_plugins/src/rviz_default_plugins/displays/image/image_display.cpp)

Windows 화면 배율을 사용하는 환경에서 RViz2 창이 깜박이거나 3D 영역이 비면 RViz2를 닫고 아래처럼 실행한다. 변수는 이 명령 프롬프트에서 여는 RViz2에 적용된다. [Qt 배율 설정](https://doc.qt.io/qt-6/highdpi.html#environment-variable-reference) · [RViz2 깜박임 보고](https://github.com/ros2/rviz/issues/1052)

**Windows 명령 프롬프트(cmd) · RViz2 화면 배율 문제 해결**

```bat
set "QT_ENABLE_HIGHDPI_SCALING=0"
set "QT_SCREEN_SCALE_FACTORS=1"
set "QT_PLUGIN_PATH=%CONDA_PREFIX%\Library\lib\qt6\plugins"
rviz2
```

## 현장 확인 기록

2026-11-30에 PC2에서 깊이 프레임 85장을 3초간 받았다. 같은 날 Windows 공식 ROS 2 Lyrical에서 유선 DDS로 `640×480` `16UC1` 깊이 영상과 약 30 Hz 수신을 확인했다. 두 스트림을 동시에 확인할 때는 컬러·깊이 각각에서 발행자와 실제 프레임을 확인한다. 이 기록에서는 D435i 컬러의 실기체 동시 수신이 확인되지 않았다.
