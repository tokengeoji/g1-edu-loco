<!-- Author: Codex (IIC) -->
# G1 컨테이너에서 실행하는 명령

아래 명령은 모두 **G1 PC2의 `jsj-g1-tools` 컨테이너 안에 열린 Bash 셸**에서 입력한다. 컨테이너에 들어가기 전에는 [G1 호스트에서 시작·접속](g1-host-ko.md)을 따른다. 처음 설치하는 PC2는 [컨테이너 생성](container-creation-ko.md)부터 진행한다.

| 하고 싶은 일 | 시작할 곳 | 정상 동작 확인 |
| --- | --- | --- |
| 배터리·모터 온도 보기 | [상태 모니터링](#health) | 배터리와 모터별 온도가 갱신된다. |
| 키보드로 G1 조종 | [키보드 원격 조종](#teleop) | 모의 조작에서 이동 키와 정지 키의 응답을 확인한다. |
| RGB·깊이 발행 확인 | [카메라 수신 확인](#depth) | 두 토픽 모두 검사 시간 동안 프레임이 들어온다. |
| RGB와 깊이 함께 저장 | [촬영 위치 한 곳 기록](#record-depth) | bag의 RGB·깊이·보정 정보 수신 건수와 분석용 깊이 프레임 수를 확인한다. |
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
| `8` → 4초 안에 `Enter` → `f` | 허리 3축 실기체의 501 보행 요청과 실제 FSM 확인. 고정구 제거와 Explore 앱 허리 잠금 해제 상태를 먼저 확인한다. [501 정면 출발 관측](teleop-802-501-comparison.md) |
| `i` / `,` | 전진 / 후진 |
| `j` / `l` | 제자리 좌회전 / 우회전 |
| `k` 또는 스페이스 | 보행 정지 요청 |
| `f` / `?` | 현재 상태 / 전체 키 확인 |
| `Ctrl+C` | 정지 요청 후 종료. 기체가 멈췄는지 확인한다. |

<a id="depth"></a>
## 3. 현재 연결된 RGB와 깊이 확인

컨테이너를 시작하거나 재시작한 뒤 두 영상이 실제로 들어오는지 확인한다. 기존 현장 컨테이너에 별도 발행기가 설정돼 있을 수 있다. 저장소 기본 이미지의 시작 명령은 `sleep infinity`다. [이미지 기본 명령](../docker/base/Dockerfile)

**G1 컨테이너 내부 · 카메라 수신 확인**

```bash
G1_CAMERA_IFACE=eth0 G1_CAMERA_DOMAIN=0 g1 camera discover --seconds 5
```

출력의 `ros_images`에서 아래 두 토픽의 `samples_received`가 각각 1 이상이면 두 영상이 수신 중이다.

| 영상 | ROS 2 토픽 | 발행 형식 |
| --- | --- | --- |
| Unitree 전방 RGB | `/g1/unitree_front/color/image_raw` | 640×360, `bgr8` |
| D435i 깊이 | `/g1/head/depth/image_rect_raw` | 640×480, `16UC1` (mm) |

D435i 깊이의 보정 정보는 `/g1/head/depth/camera_info`에 발행된다. USB 장치를 연결한 PC2에서 D435i 깊이 수신을 확인했고, 12월 1일에는 G1 컨테이너에서 표의 두 영상을 함께 수신했다. [날짜별 현장 기록](camera-check.md#field)

**G1 컨테이너 내부 · 깊이 발행자가 없고 전달된 D435i가 비어 있을 때, 별도 셸**

```bash
G1_CAMERA_IFACE=eth0 G1_CAMERA_DOMAIN=0 g1 camera start --stream depth
```

첫 깊이 프레임의 발행 메시지를 확인하고 이 셸을 열어 둔다. 원래 셸에서 위의 `discover`를 다시 실행한다. 장치를 이미 사용하는 프로그램이 있으면 해당 프로그램의 영상·보정 토픽을 확인한다. Unitree 전방 RGB는 별도 소스이므로 그 토픽이 없으면 현장 RGB 발행기를 확인한다. 깊이만 확보된 경우 [깊이만 기록하고 계단 치수 계산](stair-analysis.md#data)을 진행할 수 있다. [Windows Docker에서 두 영상 보기](camera-ros2-ko.md)

<a id="windows-relay"></a>

<details>
<summary>Windows의 Docker 개발 컨테이너로 두 영상을 보내는 경우</summary>

**G1 컨테이너 내부 · 중계 전용 셸**

```bash
G1_CAMERA_IFACE=eth0 G1_CAMERA_DOMAIN=0 g1 camera remote serve \
  --color-topic /g1/unitree_front/color/image_raw --color-info-topic /g1/unitree_front/color/camera_info
```

이 명령은 Unitree 전방 RGB와 D435i 깊이를 Windows로 중계한다. 전방 RGB의 CameraInfo는 현장 RGB 발행기가 제공하는 경우에만 해당 토픽으로 전달된다. 다른 카메라의 보정값을 RGB에 적용하지 않는다. 이 셸을 열어 두고 [Windows PowerShell에서 연결·표시](windows-development-pc.md)를 진행한다.

</details>

<a id="record-depth"></a>

### 촬영 위치 한 곳의 RGB와 깊이 함께 저장하기

G1을 평지에 세우고 촬영 자세를 고정한다. 아래 단계는 같은 기록 폴더에 **영상 확인용 ROS bag**(RGB·깊이·깊이 보정 정보)과 **계단 계산용 원본 깊이**(`depth/`)를 함께 저장한다. 연구실 구성의 전방 RGB와 D435i 깊이는 각각 다른 소스에서 오므로 같은 시간대에 녹화해도 두 영상의 픽셀과 촬영 시각은 서로 다를 수 있다.

**1. G1 컨테이너 내부 · 새 기록 폴더 만들기**

```bash
RUN_ID="stairs-$(date +%Y%m%d-%H%M%S)"
DIR="/workspace/runs/$RUN_ID"
mkdir -p "$DIR"
echo "$RUN_ID"
```

<details>
<summary>관절과 IMU도 함께 기록할 때</summary>

**G1 컨테이너 내부 · 별도 셸에서 먼저 시작**

```bash
read -rp '1번에 출력된 RUN_ID: ' RUN_ID
g1 monitor record --nic eth0 --domain 0 --run "$RUN_ID" --seconds 20
g1 monitor inspect --run "$RUN_ID"
```

상태 기록기가 실행되는 동안 원래 셸에서 2번을 시작한다. 상태 샘플은 `state/samples.jsonl`에 저장된다. 깊이와 상태의 `host_rx_monotonic_ns`로 두 기록이 겹치는 구간을 확인한다.

</details>

**2. G1 컨테이너 내부 · 1번 셸에서 두 영상 녹화 및 저장 결과 확인**

```bash
export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="eth0"/></Interfaces></General></Domain></CycloneDDS>'

G1_CAMERA_IFACE=eth0 G1_CAMERA_DOMAIN=0 g1 camera record-ros \
  --run "$RUN_ID" --seconds 5 --depth-scale-m 0.001 \
  --depth-topic /g1/head/depth/image_rect_raw --info-topic /g1/head/depth/camera_info &
depth_pid=$!

timeout --signal=INT 12s ros2 bag record -o "$DIR/camera-bag" \
  /g1/unitree_front/color/image_raw /g1/head/depth/image_rect_raw /g1/head/depth/camera_info
wait "$depth_pid"
ros2 bag info "$DIR/camera-bag"
```

bag은 약 12초 뒤 자동으로 닫힌다. 기동과 토픽 발견 시간에 따라 수신 구간은 다를 수 있다. 같은 시간대에 계단 계산용 깊이 기록기는 첫 깊이·보정 쌍이 들어온 뒤 5초간 저장한다.

| 위치 | 저장한 내용 | 현장에서 볼 값 |
| --- | --- | --- |
| `$DIR/camera-bag/` | Unitree 전방 RGB, D435i 깊이 영상, 깊이 보정 정보 | `ros2 bag info`에서 **세 토픽 각각** `Count`가 1 이상 |
| `$DIR/depth/` | 원본 깊이 `frames/*.npy`, 프레임별 시각 `frames.jsonl`, 단위와 내부 보정값 `manifest.json` | 기록기 출력에서 `frame_count`가 1 이상, `invalid_depth_fraction`이 1 미만 |

세 토픽 중 하나라도 0이거나 빠졌으면 수신 확인으로 돌아가 토픽을 확인하고 새 기록 이름으로 다시 촬영한다. 저장한 `depth/`를 나중에 다시 검사할 때는 같은 기록 이름으로 다음 명령을 실행한다.

**G1 컨테이너 내부 · 분석용 깊이 기록 재검사**

```bash
g1 camera replay --run "$RUN_ID"
```

**3. G1 컨테이너 내부 · 줄자 실측값과 촬영 위치 메모 저장**

```bash
cat >> "$DIR/field-notes.txt"
```

기록 이름, 발끝부터 첫 단까지의 거리, 카메라 높이·방향, 단별 수직 높이와 앞 모서리 간 수평거리, 총 단수·폭·계단참 길이를 단위와 함께 입력한다. 깊이로 치수를 계산하려면 사진이나 스케치에 기준점 번호를 표시하고, 영상에서 찾을 수 있는 점의 현장 좌표도 미터 단위로 남긴다(보정용 비공선 3점 이상 + 별도 검증점 1개 이상). Enter를 누른 다음 빈 줄에서 Ctrl+D로 저장한다. 현장 사진에도 같은 기록 이름을 붙인다.

촬영을 마치면 기록 폴더 전체를 백업한다. 보정과 치수 계산 후에는 결과를 포함해 새 백업을 만든다. [Windows에서 백업](stair-record-backup-ko.md) · [G1에서 저장한 깊이로 계단 치수 계산](stair-record-processing-ko.md)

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
