<!-- Author: Codex (IIC) -->
# Windows에서 G1 RGB와 깊이 영상 보기

연구실 G1은 **Unitree 전방 RGB**와 **RealSense D435i 깊이**를 ROS 2로 상시 발행한다. Windows에서 영상을 보려면 PC를 연구실 유선 스위치에 연결하고 아래 명령을 **Windows 명령 프롬프트(cmd.exe)** 한 창에서 실행한다. G1에서 발행을 켜거나 확인할 때는 [G1 컨테이너 카메라 명령](operator-features-ko.md#depth)을 사용한다.

## 1. Windows 유선 ROS 2 환경 열기

Windows 11 x64에 ROS 2 Lyrical과 Pixi 의존성을 설치한 상태를 기준으로 한다. `local_setup.bat`와 Pixi 설정 파일이 있는 ROS 2 설치 폴더에서 명령 프롬프트를 연다. [공식 Windows 설치 안내](https://github.com/ros2/ros2_documentation/blob/lyrical/source/Get-Started/Installation/Windows-Install-Binary.rst)

**Windows 명령 프롬프트 · ROS 2 설치 폴더**

```bat
pixi shell
```

**Windows 명령 프롬프트 · 열린 Pixi 셸에서 실행**

```bat
call local_setup.bat
set "ROS_DOMAIN_ID=0"
set "RMW_IMPLEMENTATION=rmw_cyclonedds_cpp"
set "ROS_AUTOMATIC_DISCOVERY_RANGE=SYSTEM_DEFAULT"
set "ROS_LOCALHOST_ONLY="
set "ROS_STATIC_PEERS="
set "CYCLONEDDS_URI=<CycloneDDS><Domain><General><Interfaces><NetworkInterface address='192.168.123.99'/></Interfaces><AllowMulticast>spdp</AllowMulticast></General></Domain></CycloneDDS>"
```

`192.168.123.99`는 연구실 Windows PC의 유선 IPv4 주소다. 자기 PC의 유선 주소가 다르면 마지막 줄에 그 주소를 넣는다. 새 창을 열 때마다 이 단계를 다시 실행한다. [Cyclone DDS 네트워크 설정](https://cyclonedds.io/docs/cyclonedds/latest/config/network_interfaces.html)

## 2. RGB와 깊이 각각 한 장 받기

**Windows 명령 프롬프트 · 같은 Pixi 셸**

```bat
ros2 topic echo /g1/unitree_front/color/image_raw sensor_msgs/msg/Image --field encoding --once --timeout 8 --no-daemon --qos-profile sensor_data
ros2 topic echo /g1/head/depth/image_rect_raw sensor_msgs/msg/Image --field encoding --once --timeout 8 --no-daemon --qos-profile sensor_data
```

| 수신한 영상 | 정상 출력 | 현재 G1 발행 해상도 |
| --- | --- | --- |
| Unitree 전방 RGB | 첫 번째 명령에서 `bgr8` | 640×360 |
| D435i 깊이 | 두 번째 명령에서 `16UC1` (밀리미터) | 640×480 |

두 줄 모두 인코딩을 출력하면 Windows까지 실제 프레임이 도착한 것이다. [ROS 2 Lyrical echo 옵션](https://github.com/ros2/ros2cli/blob/lyrical/ros2topic/ros2topic/verb/echo.py)

## 3. RViz2에서 영상 두 개 보기

**Windows 명령 프롬프트 · 같은 Pixi 셸**

```bat
rviz2
```

1. **Displays → Add → Image**를 선택하고 **Topic**을 `/g1/unitree_front/color/image_raw`로 정한다.
2. **Add → Image**를 한 번 더 선택하고 **Topic**을 `/g1/head/depth/image_rect_raw`로 정한다.
3. 두 디스플레이 모두 **Topic → Reliability Policy**를 **Best Effort**, **Durability Policy**를 **Volatile**로 맞추고 **Transport Hint**를 **raw**로 둔다. 각 Image 패널에서 영상이 갱신되는지 확인한다.

<details>
<summary>프레임이 오지 않거나 RViz2 화면이 비는 경우</summary>

**Windows 명령 프롬프트 · 같은 Pixi 셸에서 토픽과 발행자 확인**

```bat
ros2 topic list -t --no-daemon --spin-time 5
ros2 topic info /g1/unitree_front/color/image_raw --verbose
ros2 topic info /g1/head/depth/image_rect_raw --verbose
```

- 두 토픽이 모두 보이지 않으면 Windows의 유선 IPv4 주소와 ROS 도메인 `0`을 확인한다. 한쪽에 발행자가 없으면 G1 컨테이너에서 해당 스트림의 수신을 확인한다. [G1 카메라 확인](operator-features-ko.md#depth)
- D435i의 USB 컬러를 직접 켠 구성에서는 RGB 토픽이 `/g1/head/color/image_raw`다. 이 경우 2단계 첫 명령과 RViz2의 RGB 디스플레이에 이 이름을 넣는다. Unitree 전방 RGB는 자체 DDS 영상 `rt/frontvideostream`을 PC2에서 디코딩한 것으로, 깊이와의 시간 동기화나 픽셀 정합은 별도 보정이 필요하다. [Unitree 전방 영상 변환](experiments/2026-11-23-front-rgb/README.md)
- 깊이 영상의 명암을 조정하려면 **Normalize Range**를 켠다. 3D 영역에 `No tf data`가 표시돼도 2D 영상은 각 **Image** 패널에서 확인할 수 있다. [RViz2 Image 디스플레이](https://github.com/ros2/rviz/blob/lyrical/rviz_default_plugins/src/rviz_default_plugins/displays/image/image_display.cpp)

**Windows 명령 프롬프트 · RViz2 창이 깜박이는 경우 창을 닫고 같은 Pixi 셸에서 실행**

```bat
set "QT_ENABLE_HIGHDPI_SCALING=0"
set "QT_SCREEN_SCALE_FACTORS=1"
set "QT_PLUGIN_PATH=%CONDA_PREFIX%\Library\lib\qt6\plugins"
rviz2
```

[Qt 화면 배율 설정](https://doc.qt.io/qt-6/highdpi.html#environment-variable-reference) · [RViz2 깜박임 보고](https://github.com/ros2/rviz/issues/1052)

</details>

**현장 확인 범위** · 2026-12-01에 G1 컨테이너에서 Unitree RGB와 D435i 깊이 프레임을 모두 수신했다. Windows에서 직접 확인한 기록은 2026-11-30의 D435i 깊이 영상(640×480, 약 30 Hz)이다.
