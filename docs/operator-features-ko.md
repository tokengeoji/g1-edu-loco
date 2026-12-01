<!-- Author: Codex (IIC) -->
# PC2 운영 컨테이너 기능별 실행 방법

USB로 연결된 D435i를 사용하는 연구실 G1의 `jsj-g1-tools` 기준이다. PC2에는 하나의 운영 컨테이너가 있고, 깊이 발행기는 그 안에서 상시 실행된다. 상태 확인, 키보드 조종, 계단 측정은 필요할 때 같은 컨테이너에 셸을 하나씩 열어 실행한다.

**G1 호스트 · PC2에 SSH로 로그인한 뒤, 새 터미널마다 실행**

```bash
docker exec -it jsj-g1-tools bash
```

기존 컨테이너가 정지 상태라면 PC2 호스트에서 `docker start jsj-g1-tools`를 실행한 뒤 접속한다. 이미 컨테이너 안에 있으면 아래에서 원하는 기능으로 바로 이동한다. 앞에서 실행한 명령이 계속 출력되는 동안 다른 기능을 사용하려면 새 터미널을 연다.

| 하고 싶은 일 | 시작할 곳 | 정상 동작 확인 |
| --- | --- | --- |
| 배터리·모터 온도 보기 | [상태 모니터링](#health) | 배터리와 모터별 온도가 갱신된다. |
| 키보드로 G1 조종 | [키보드 원격 조종](#teleop) | 모의 조작에서 이동 키와 정지 키의 응답을 확인한다. |
| D435i 컬러·깊이 확인 | [D435i 카메라](#depth) | 공식 ROS 2 CLI에서 프레임 수신을 확인하고 RViz2에서 영상을 본다. |
| 계단 단높이 측정 | [계단 측정](#stairs) | 단높이 표와 관측한 디딤면 지도가 출력된다. |

<a id="health"></a>
## 1. 상태 모니터링

**컨테이너 내부 · 모터 온도와 배터리 연속 표시**

```bash
g1 health eth0
```

첫 출력 이후 약 10초마다 값이 갱신된다. 종료는 `Ctrl+C`다. 상태 샘플 한 건만 확인하려면 다음 명령을 쓴다.

**컨테이너 내부 · 상태 한 번 읽기**

```bash
g1 monitor probe --nic eth0 --domain 0
```

**컨테이너 내부 · 웹 대시보드 실행**

```bash
g1 monitor serve --nic eth0 --domain 0
```

PC2의 기본 주소는 `http://127.0.0.1:8765/`다. 대시보드를 띄운 셸은 열어 둔다. [대시보드 사용과 상태 기록](../src/g1stairs/monitoring/README.md)

<a id="teleop"></a>
## 2. 키보드 원격 조종

**컨테이너 내부 · 현재 보행 상태 조회 후 키 연습**

```bash
g1 teleop --status --interface eth0 --domain 0
g1 teleop --dry-run
```

`--dry-run`은 기체를 움직이지 않는다. `?`로 전체 키를 보고 `Ctrl+C`로 연습을 끝낸다. 실기체 조종 전에는 모터 온도·배터리, 이동 공간, 기체 자세와 정지 수단을 확인한다. 숙련된 조작자가 물리 조종기를 들고 있는 상태에서 시작한다. [보행 전 점검과 모드 선택](teleop-preflight.md)

**컨테이너 내부 · 실기체 조종**

```bash
g1 teleop --live --interface eth0 --domain 0
```

| 키 | 동작 |
| --- | --- |
| `i` / `,` | 전진 / 후진 |
| `j` / `l` | 제자리 좌회전 / 우회전 |
| `k` 또는 스페이스 | 보행 정지 요청 |
| `f` / `?` | 현재 상태 / 전체 키 확인 |
| `Ctrl+C` | 정지 요청 후 종료. 기체가 멈췄는지 확인한다. |

<a id="depth"></a>
## 3. D435i 컬러·깊이 카메라

D435i가 USB로 깊이 프레임을 보내면, PC2의 `jsj-g1-tools`에서 실행 중인 `/g1_head_camera` 노드가 공식 RealSense SDK로 프레임을 읽고 ROS 2 이미지 메시지를 발행한다. **깊이 이미지 발행자는 하나다.** 전송에 Cyclone DDS를 사용하므로 ROS 2 구독기와 DDS 구독기가 같은 프레임을 각자의 토픽 이름으로 받을 수 있다.

| 구독 방식 | 깊이 영상 토픽 | 메시지 타입 |
| --- | --- | --- |
| ROS 2 | `/g1/head/depth/image_rect_raw` | `sensor_msgs/msg/Image` |
| Cyclone DDS 직접 구독 | `rt/g1/head/depth/image_rect_raw` | `sensor_msgs::msg::dds_::Image_` |

`/g1/head/depth/image_rect_raw`라는 이름은 프로젝트 발행 코드가 정한다. 메시지 구조는 ROS 2 표준이고, 발행기는 SDK가 보고하는 깊이 단위를 적용해 픽셀을 밀리미터 단위 `16UC1`로 보낸다. 같은 노드가 `/g1/head/depth/camera_info`에 카메라 보정 정보도 발행한다. [토픽 이름과 깊이 변환 코드](../src/g1stairs/camera/publish.py)

D435i 컬러는 `/g1/head/color/image_raw`에서 확인한다. Unitree의 `rt/frontvideostream`은 별도 전방 컬러 스트림이다. PC2와 Windows에서 발행자와 실제 프레임을 확인한 뒤 기본 RViz2의 `Image` 디스플레이 두 개에 컬러와 깊이 토픽을 지정한다. [공식 ROS 2 CLI와 RViz2의 컬러·깊이 확인 절차](camera-ros2-ko.md)

<a id="stairs"></a>
## 4. 계단 단높이와 디딤면 측정

카메라 자세를 고정하고 첫 단 앞의 바닥과 인접한 디딤면이 보이게 한다. 현재 자세와 깊이 광학 프레임에 맞는 **실측 보정 JSON**이 필요하다. 처음 측정할 때는 깊이를 기록하고 실측 기준점으로 보정 파일부터 만든다. 저장소의 `calibration.example.json`은 형식 예시다. [보정 파일 만드는 방법](stair-analysis.md#calibrate)

**컨테이너 내부 · 실행 중인 깊이 토픽으로 10초 측정**

```bash
read -r -p '현재 촬영 자세의 실측 보정 JSON 경로: ' CAL
G1_CAMERA_IFACE=eth0 G1_CAMERA_DOMAIN=0 g1 stairs live --source ros \
  --depth-topic /g1/head/depth/image_rect_raw --info-topic /g1/head/depth/camera_info \
  --depth-scale-m 0.001 --calibration "$CAL" --seconds 10 --map
```

출력의 **단높이**는 인접 면 사이의 높이 차이(cm)다. 영상에서 결정할 수 없는 값은 `--`로 표시한다. 이 명령은 측정만 수행한다. 기록을 남겨 나중에 다시 분석하는 절차도 있다. [깊이 기록과 저장된 계단 결과 보기](stair-analysis.md)
