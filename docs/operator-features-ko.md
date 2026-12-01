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

### 계단 답사 기록 저장

기본 기록은 **촬영 위치 한 곳당 5초의 원본 깊이 + 실측 메모 한 건**이다. G1을 평지에 세우고 자세를 고정한다. RGB와 관절·IMU도 같은 시간에 담으려면 아래 1번에서 이름을 만든 뒤 접힌 추가 기록 절차를 먼저 시작한다.

**1. G1 컨테이너 내부 · 촬영 위치마다 새 기록 이름 만들기**

```bash
RUN_ID="stairs-$(date +%Y%m%d-%H%M%S)"
DIR="/workspace/runs/$RUN_ID"
mkdir -p "$DIR"
echo "$RUN_ID"
```

<details>
<summary>같은 구간의 전방 RGB·깊이 ROS bag 또는 관절·IMU도 저장할 때</summary>

**G1 컨테이너 내부 · 별도 터미널에서 ROS bag 녹화**

```bash
read -rp '1번에 출력된 RUN_ID: ' RUN_ID
export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="eth0"/></Interfaces></General></Domain></CycloneDDS>'
ros2 bag record -o "/workspace/runs/$RUN_ID/camera-bag" \
  /g1/unitree_front/color/image_raw /g1/head/depth/image_rect_raw /g1/head/depth/camera_info
```

세 토픽의 구독 메시지가 뜨면 원래 터미널에서 2번 깊이 기록을 실행한다. 2번이 끝나면 bag 터미널에서 Ctrl+C를 한 번 누르고 셸로 돌아올 때까지 기다린다. 이 bag은 세 ROS 토픽을 다시 읽을 때 쓰고, 계단 계산기는 2번의 `depth/`를 읽는다. Unitree 전방 RGB와 D435i 깊이는 서로 다른 영상 소스다. 같은 시간대의 bag에도 두 영상 간 픽셀 정합이나 촬영 시각 동기화는 보장되지 않는다.

**G1 컨테이너 내부 · 같은 bag 터미널에서 확인**

```bash
ros2 bag info "/workspace/runs/$RUN_ID/camera-bag"
```

세 토픽의 `Count`가 각각 1 이상인지 확인한다. 녹화 시간에 따라 용량이 빠르게 증가한다. 이 기체의 짧은 검증 기록은 약 5.5초에 111 MiB였다.

**G1 컨테이너 내부 · 관절·IMU가 필요할 때 별도 터미널에서 시작**

```bash
read -rp '1번에 출력된 RUN_ID: ' RUN_ID
g1 monitor record --nic eth0 --domain 0 --run "$RUN_ID" --seconds 20
g1 monitor inspect --run "$RUN_ID"
```

이 기록기가 실행 중일 때 원래 터미널에서 2번을 진행한다. 상태 샘플은 `state/samples.jsonl`에 저장된다. 깊이와 상태를 비교할 때는 각 파일의 `host_rx_monotonic_ns`로 두 기록이 겹치는 시간대를 찾는다.

</details>

**2. G1 컨테이너 내부 · 1번과 같은 셸에서 깊이 저장 및 확인**

```bash
G1_CAMERA_IFACE=eth0 G1_CAMERA_DOMAIN=0 g1 camera record-ros \
  --run "$RUN_ID" --seconds 5 \
  --depth-topic /g1/head/depth/image_rect_raw \
  --info-topic /g1/head/depth/camera_info --depth-scale-m 0.001
```

기록이 끝나면 자동으로 파일을 다시 읽어 요약을 출력한다. `frame_count`가 1 이상이고 `invalid_depth_fraction`이 1보다 작은지 확인한다. 현재 발행기에서 1은 1 mm, 0은 결측이다. 파일은 `$DIR/depth/frames/*.npy`(원본 깊이), `frames.jsonl`(파일명·시각), `manifest.json`(내부 보정값·단위·프레임 수)에 있다. 다시 확인할 때는 같은 셸에서 아래 명령을 쓴다.

**G1 컨테이너 내부 · 저장된 깊이 기록 다시 검사**

```bash
g1 camera replay --run "$RUN_ID"
```

**3. G1 컨테이너 내부 · 줄자 실측값과 촬영 위치 메모 저장**

```bash
cat >> "$DIR/field-notes.txt"
```

기록 이름, 발끝부터 첫 단까지의 거리, 카메라 높이·방향, 단별 수직 높이와 앞 모서리 간 수평거리, 총 단수·폭·계단참 길이를 단위와 함께 입력한다. 깊이로 치수를 계산하려면 사진이나 스케치에 기준점 번호를 표시하고, 영상에서 찾을 수 있는 점의 현장 좌표도 미터 단위로 남긴다(보정용 비공선 3점 이상 + 별도 검증점 1개 이상). Enter를 누른 다음 빈 줄에서 Ctrl+D로 저장한다. 현장 사진에도 같은 기록 이름을 붙인다.

**촬영을 마치면** [Windows PowerShell에서 기록 폴더 전체 백업](stair-record-backup-ko.md)을 진행한다. [G1에서 깊이 보정 → 계단 치수 계산 → 줄자 실측과 비교](stair-record-processing-ko.md)까지 마친 뒤 결과가 추가된 폴더도 백업한다.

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
