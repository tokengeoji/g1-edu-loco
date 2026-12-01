<!-- Author: Codex (IIC) -->
# G1 컨테이너에서 실행하는 명령

연구실 G1 PC2의 기존 운영 컨테이너 `jsj-g1-tools`는 시작할 때 Unitree 전방 RGB와 RealSense D435i 깊이를 함께 발행한다. 이미 컨테이너 안이라면 [카메라 수신 확인](#depth)으로 바로 간다. Windows에서 영상을 볼 때는 [Windows용 ROS 2·RViz2 안내](camera-ros2-ko.md)를 사용한다.

**G1 호스트 · PC2에 SSH로 로그인한 뒤, 컨테이너가 정지해 있을 때만 실행**

```bash
docker start jsj-g1-tools
```

**G1 호스트 · 컨테이너 셸 열기**

```bash
docker exec -it jsj-g1-tools bash
```

이제부터 명령은 열린 컨테이너 셸에 입력한다. 모니터링과 다른 작업을 동시에 할 때는 새 터미널에서 같은 컨테이너 셸을 하나 더 연다.

| 하고 싶은 일 | 시작할 곳 | 정상 동작 확인 |
| --- | --- | --- |
| 배터리·모터 온도 보기 | [상태 모니터링](#health) | 배터리와 모터별 온도가 갱신된다. |
| 키보드로 G1 조종 | [키보드 원격 조종](#teleop) | 모의 조작에서 이동 키와 정지 키의 응답을 확인한다. |
| RGB·깊이 발행 확인 | [카메라 수신 확인](#depth) | 두 토픽 모두 검사 시간 동안 프레임이 들어온다. |
| 계단 앞에서 깊이 데이터 저장 | [깊이 5초 저장](#record-depth) | 저장 후 프레임 수와 깊이 결측 비율을 확인한다. |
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
## 3. RGB와 깊이 수신 확인

기존 연구실 컨테이너가 꺼져 있으면 [문서 맨 위의 G1 호스트 명령](#g1-컨테이너에서-실행하는-명령)으로 시작한다. 컨테이너가 실행 중이면 셸을 닫아도 발행을 계속한다. 아래 명령으로 ROS 2 도메인 `0`, 인터페이스 `eth0`에서 두 영상을 5초간 구독한다.

**G1 컨테이너 내부 · 실행 중인 카메라 확인**

```bash
G1_CAMERA_IFACE=eth0 G1_CAMERA_DOMAIN=0 g1 camera discover --seconds 5
```

출력의 `ros_images`에서 아래 두 토픽의 `samples_received`가 **각각 1 이상**이면 두 영상이 들어온 것이다. 이 구성은 전방 RGB와 D435i 깊이를 서로 다른 소스에서 읽는다.

| 영상 | G1에서 구독할 ROS 2 토픽 | 발행 형식 |
| --- | --- | --- |
| Unitree 전방 RGB | `/g1/unitree_front/color/image_raw` | 640×360, `bgr8` |
| D435i 깊이 | `/g1/head/depth/image_rect_raw` | 640×480, `16UC1` (mm) |

깊이 보정 정보는 `/g1/head/depth/camera_info`에 발행한다. Windows PC에서 같은 두 토픽을 보려면 [Windows에서 ROS 2·RViz2로 카메라 보기](camera-ros2-ko.md)를 따른다.

<a id="record-depth"></a>

### 계단 앞에서 깊이 데이터 5초 저장

**G1 컨테이너 내부 · 촬영 위치마다 아래 블록을 한 번 실행**

```bash
RUN_ID="stairs-$(date +%Y%m%d-%H%M%S)"
G1_CAMERA_IFACE=eth0 G1_CAMERA_DOMAIN=0 g1 camera record-ros \
  --run "$RUN_ID" --seconds 5 \
  --depth-topic /g1/head/depth/image_rect_raw \
  --info-topic /g1/head/depth/camera_info --depth-scale-m 0.001
```

이미 발행 중인 D435i 토픽을 구독해 원본 깊이 프레임, 촬영 시각, 카메라 내부 보정값을 `/workspace/runs/$RUN_ID/depth/`에 저장한다. 현재 발행기의 깊이 한 단위는 1 mm다. 더 길게 촬영할 때는 `--seconds 5`의 숫자를 바꾼다.

**G1 컨테이너 내부 · 기록을 마친 같은 셸에서 확인**

```bash
g1 camera replay --run "$RUN_ID"
```

`frame_count`가 1 이상이면 저장한 프레임이 있고, `invalid_depth_fraction`이 1보다 작으면 유효한 깊이 픽셀이 있다.

<details>
<summary>자동 발행기가 없는 컨테이너에서 USB D435i를 직접 켤 때</summary>

USB 장치가 컨테이너에 연결돼 있고 선택할 센서가 비어 있을 때 사용한다. 실행할 스트림을 **하나만** 선택한다.

| 보고 싶은 영상 | 시작 옵션 |
| --- | --- |
| D435i 컬러와 깊이 | `--stream both` (기본값) |
| D435i 깊이만 | `--stream depth` |
| D435i 컬러만 | `--stream color` |

**G1 컨테이너 내부 · D435i 컬러와 깊이 동시 시작**

```bash
G1_CAMERA_IFACE=eth0 G1_CAMERA_DOMAIN=0 g1 camera start --stream both
```

한 종류만 켜려면 위 명령의 `both`를 `depth` 또는 `color`로 바꾼다. 기본 영상 설정은 640×480, 30 fps다. 첫 프레임이 발행되면 해상도와 토픽이 출력된다. 발행하는 동안 이 셸을 열어 두고, 종료할 때 `Ctrl+C`를 누른다.

이 모드의 컬러 토픽은 `/g1/head/color/image_raw`, 깊이 토픽은 `/g1/head/depth/image_rect_raw`다. `DEVICE_BUSY`가 나오면 위 수신 확인 명령으로 기존 발행기를 확인한다. [USB 및 카메라 진단](camera-check.md)

</details>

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
