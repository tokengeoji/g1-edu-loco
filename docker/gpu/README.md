<!-- Author: Codex (IIC) -->
# PC2 운영 컨테이너를 NVIDIA 이미지 하나로 교체하기

현재 PC2의 운영 대상은 **`jsj-g1-gpu-d435i` 한 개**다. 평지 텔레옵, 카메라, B0 계단 정책 진단과 모니터를 이 컨테이너에서 실행한다. 개발 작업본과 기존 세션은 `jsj-g1-gpu`에 보존한다. 장치 이관을 마쳤다면 1절을 다시 실행하지 않는다. [현재 판정](#b0-profile) · [운영 셸 열기](../../docs/real/README.md#shell)

**GPU 텔레옵 시작 안내에 ‘WalkRun FSM 802에서 s’가 표시되는 버전에만 아래 전환 절차가 적용된다.** 현재 평지 조종에는 [내장 보행기](../../src/g1_teleop/README.md)를 사용한다. D435i는 텔레옵과 독립적으로 계속 실행된다. [별도 기록·진단 명령](../../docs/real/stair-policy.md#diagnostics)은 제어권을 바꾸거나 모터 명령을 보내지 않는다.

개발본 GPU 텔레옵에서 `s`는 B0를 선택한다. WalkRun(FSM 802)에서 정지와 센서·CUDA 검사를 거치고 현장 조작자의 확인 후 인계를 요청한다. 실제 FSM 1000 확인 후 관절 명령을 보낼 수 있어 거치대와 하네스로 기체를 매단 시험에 한정한다. [실기 상행 실패와 한 단 모드](../../docs/real/single-step.md)를 확인한다. 한 단 정지는 실기 미검증이다. [전진·정지·제어권 복귀와 한계](../../docs/real/stair-policy.md#b0-control)

## 컨테이너 수동 시작과 카메라 자동 실행

최초 이관과 D435i 장치 재매핑 모두 컨테이너를 만들 때 `--restart=no`를 지정하고 이관 검사에 필요한 첫 실행을 한다. 이후에는 [운영자가 컨테이너를 시작할 때](../../docs/real/README.md#resume)만 카메라가 함께 켜진다. SSH 접속을 종료해도 컨테이너는 계속 실행된다.

기존 컨테이너에는 소스 갱신만으로 재시작 정책이 바뀌지 않는다. **G1 호스트 · PC2 SSH 셸**에서 본인 소유의 운영 컨테이너와 이미지 ID, 역할(`operator-gpu`), 시작 명령(`g1 camera keep-alive`)을 확인한다.

```bash
docker image inspect g1-jsj:gpu -f '{{.Id}} {{index .Config.Labels "org.iic.g1.role"}}'
docker inspect --type container jsj-g1-gpu-d435i -f '{{.Image}} {{index .Config.Labels "org.iic.g1.role"}} {{.HostConfig.RestartPolicy.Name}} {{json .Config.Cmd}}'
```

**G1 호스트 · PC2 SSH 셸**에서 대상이 일치하고 재시작 정책이 `no`가 아닐 때만 아래 명령을 한 번 실행한다. 실행 중인 카메라와 셸은 유지된다.

```bash
docker update --restart=no jsj-g1-gpu-d435i
docker inspect -f '{{.HostConfig.RestartPolicy.Name}} {{json .Config.Cmd}}' jsj-g1-gpu-d435i
```

<a id="camera-remap"></a>

## D435i 장치 번호가 바뀐 GPU 컨테이너 이관

PC2의 USB 목록에서 D435i가 보이는데 `g1 camera status`에 영상 장치 매핑 누락이 표시되면 이 절차를 사용한다. 2026-12-30에는 머리 D435i의 영상 장치가 `video0`~`video5`였고 기존 컨테이너의 영상 장치는 D405에 속했다. SDK가 RGB 모듈을 찾지 못했다. 장치 번호는 부팅할 때 달라질 수 있으므로 [명령 생성기](remap-camera)가 현재 USB 부모 장치에 연결된 노드를 다시 조회한다.

내장 보행기의 제어 상태와 기체의 실제 정지를 확인한 뒤 기존 텔레옵을 Ctrl+C로 종료하고 기록을 마친다. 기존 컨테이너를 실행 상태로 두고 다음 명령을 입력한다.

**G1 호스트 · PC2 SSH 셸**

```bash
docker exec jsj-g1-gpu bash /opt/g1-stair/docker/gpu/remap-camera
```

출력된 Docker 명령 전체를 **같은 G1 호스트 SSH 셸**에서 한 번만 실행한다. 현재 GPU 이미지 ID와 역할, ARM64, 텔레옵 종료와 장치 목록을 확인한다. 기존 이미지로 `jsj-g1-gpu-d435i`를 만들고, 운영 코드와 B0에 추가한 CUDA 커널·라이브러리, `/workspace/runs`를 이관한다. 소스와 기록의 해시를 대조하고 B0 CUDA 검사를 실행한다. 마지막으로 컬러·깊이 유효 프레임을 각각 30장 이상 받았는지 확인한다. 기존 컨테이너에 개발 작업본, 이전 백업과 로그인 상태가 남는다. 이름이 이미 사용 중이거나 검증에 실패하면 해당 단계에서 멈춘다. 카메라 수신 검사에서 실패하면 이관을 반복하지 말고 아래 상태 조회만 사용한다.

**G1 호스트 · 이관 후 확인**

```bash
docker exec jsj-g1-gpu-d435i g1 camera status --wait 20
docker exec -it jsj-g1-gpu-d435i bash
```

성공 후 텔레옵·모니터·카메라·B0를 모두 새 컨테이너에서 실행한다. 아래의 최초 이관과 이름 변경 절차는 건너뛴다. 카메라 발행기 하나가 USB를 열고 SDK의 깊이 단위, 내부 보정, 프레임 번호와 수신 시각을 포함한 Z16 영상을 컨테이너 내부 소켓으로 제공한다. 컬러와 깊이는 기존 ROS 토픽에서도 구독할 수 있다. 발행기가 중단되면 5초 후 다시 시도한다. 장치 매핑이 바뀌면 재시도만으로는 새 장치에 접근할 수 없다.

USB 컬러와 깊이 동시 요청에서 `DEVICE_BUSY`가 발생하면 해당 프로세스 종료를 확인한 뒤 새 프로세스에서 D435i의 깊이만 연다. 이때 전방 컬러는 [Unitree SDK2 VideoClient](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/unitree_sdk2py/go2/video/video_client.py)의 `GetImageSample()`을 통해 받는다. 상태에 `videohub`가 표시되면 [두 영상의 출처와 시각](../../docs/real/stair-data.md)을 구분한다. 동일한 JPEG가 연속으로 도착하면 새 프레임으로 세지 않는다. 전방 컬러 수신이 끊겨도 깊이 처리는 계속된다. 깊이 단독 연결도 실패하면 상태에 해당 오류가 표시된다. 호스트 서비스, 펌웨어 및 USB 드라이버는 변경하지 않는다.

USB가 연결된 상태에서 영상 노드 번호가 바뀌면 **컨테이너 내부**에서 `g1 camera setup`을 실행한다. 같은 USB 인터페이스에 접근 가능한 영상 노드가 남아 있으면 RealSense SDK로 실제 스트림을 확인한다. 이관 직후의 이전 발행기가 부가 노드 누락으로 대기하고 있어도 컨테이너를 중지하지 않고 다시 시도한다. 작업자가 USB를 열기 전에 컨테이너 안에서 공통 잠금을 획득한다. USB 인터페이스 전체가 누락되면 장치 매핑을 다시 확인해야 한다. Docker 생성 시 지정한 장치 경로가 사라진 경우 다음 컨테이너 시작에 실패할 수 있다.

### 2026-12-30 PC2 장치 이관과 검증

| 검사 | 관측 결과 |
|---|---|
| 운영 데이터 | 원본과 대상의 기록 파일 2,207개, 디렉터리 215개, 심볼릭 링크 3개, 총 269,844,381바이트와 트리 해시가 일치했다. 기존 GPU 이미지로 만든 대상에 운영 코드를 복사하고 해시를 검증했다. 이미지 자체는 갱신하지 않았다. |
| 대상 컨테이너 | `jsj-g1-gpu-d435i`에서 B0의 네 연산 경로가 CUDA였고 29축 대응과 CRC 검사를 통과했다. 모터 명령은 0건이다. 이관 당시의 `unless-stopped`를 운영자가 `no`로 변경했다. 변경 직후 Docker 조회에서 `no`와 시작 명령 `["g1","camera","keep-alive"]`를 확인했다. 변경 후 PC2 재부팅과 수동 시작은 미검증이다. |
| 수동 시작 설정 검증 | PC2 운영 컨테이너에 `dev`의 `d1d56fe`를 반영하고 두 이관 스크립트의 출력을 검사했다. 각각 생성 명령에 `--restart=no`가 한 번 있고 이후 정책 변경 명령은 없었다. 새 이미지의 기본 명령과 재매핑 명령 모두 `g1 camera keep-alive`였다. 이미지 재빌드와 컨테이너 재생성은 하지 않았다. |
| 갱신 후 시험 | 기존 D435i의 컬러·깊이 유효 프레임 수가 증가했다. 모의 USB 시험 한 건이 실행 중인 공유 카메라에 연결되어 실패해 해당 시험에서 공유 경로를 모의 처리했다. 최종 결과는 카메라 59건, 텔레옵 151건, 기하 계산 34건, 하드웨어 진단 51건 통과다. 실기체 동작은 시험하지 않았다. |
| 카메라 진단 | 당일 USB 동시 연결과 첫 깊이 재시도에서 `VIDIOC_S_FMT` 오류 16이 발생했다. 점유 프로세스는 확인되지 않았다. Unitree SDK에서 전방 JPEG 1920×1080을 수신했고, 별도 수신기에서 640×360으로 변환한 10장을 약 4.95 Hz로 받았다. 이후 RGB 노드가 `video4,5`에서 `video5,18`로 바뀌어 기존 매핑 검사가 중단됐다. |
| USB 수신 복구 | 운영자가 대상에서 `g1 camera setup`을 포함한 패치를 실행했다. RealSense SDK가 D435i의 640×480 컬러와 깊이를 각각 60 Hz로 설정하고 유효 프레임을 각각 62장과 61장 수신했다. 이 값은 시작 시점의 누적 수량이다. |
| ROS 2 독립 수신 | 기존 컨테이너에서 영상과 보정 정보를 구독했다. 첫 중복 구독 구간에서는 깊이 120장 중 119장에 보정 정보가 일치했다. 이후 단일 검증기에서 2초 대기 후 10초 동안 유효한 깊이 298장(16UC1, 29.8 Hz), 컬러 296장(bgr8, 29.6 Hz)을 받았다. 640×480 두 영상 모두 프레임 ID·시각·해상도가 일치하는 CameraInfo를 각 프레임에서 확인했다. 깊이 발행자는 `/g1_head_camera` 하나였다. ROS 발행기는 USB 60 Hz 입력의 두 프레임 중 하나를 보낸다. 실제 거리 정확도, B0의 연속 수신 지연, 재부팅 복구는 별도 검증이 필요하다. |
| 자동 시험 | PC2의 기존 GPU 컨테이너에서 텔레옵 151건, 카메라 59건, 기하 계산 34건, 하드웨어 진단 32건을 통과했다. 기하 계산은 이미지에 빌드한 CUDA 라이브러리로 검사했다. 카메라 테스트의 비유한 깊이 비교에서 기존 경고가 발생했다. |
| 텔레옵 | 당시 설치본의 오프라인 터미널에서 모의 FSM 501 진입, 기존 `s` 키 처리, 전진과 오른쪽 옆걸음, 정지, 일반 조종 복귀와 종료를 확인했다. 이 시험에는 B0 제어권 전환이 없었다. 실기 평지 보행과 계단 등반은 시험하지 않았다. |

## 1. PC2에서 이관 명령 출력

대상은 ARM64 Orin SM 87, [JetPack 5.1.1 계열](https://developer.nvidia.com/embedded/jetpack-sdk-511), L4T 35.3.1, CUDA 11.4, cuDNN 8.6이다. 기존 PC2 운영 컨테이너에 이번 작업본이 배치된 경우에 사용한다. 기존 셸에서 텔레옵과 기록을 종료하고 D435i를 점유하는 프로그램을 닫는다. 기존 컨테이너는 실행 상태로 둔다. **두 컨테이너에서 동시에 텔레옵을 열 수 없도록 운영자가 관리한다.** 잠금 파일은 컨테이너별로 분리된다.

**G1 호스트 SSH 셸**

```bash
docker exec jsj-g1-tools /workspace/g1-dev-ac4da5b/docker/gpu/migration
```

위 명령은 USB D435i 한 대를 찾아 명령을 출력한다. **출력된 첫 `docker exec`부터 마지막 `g1 teleop --status`까지 확인한 뒤 같은 G1 호스트 SSH 셸에서 전체를 한 번 실행한다.** 출력 후 USB를 재연결했다면 다시 출력한다. [명령 생성 코드](migration)에는 기존 컨테이너를 중지하거나 지우는 명령이 없다.

1. Docker의 `nvidia` 런타임, 원본 컨테이너와 `g1-jsj:base`의 이미지 ID, 역할, 아키텍처, 새 이름 충돌과 텔레옵 잠금을 확인한다. 대상은 본인 소유의 PC2 환경으로 한정한다.
2. 공개 GitHub `dev`에서 [Dockerfile](Dockerfile)을 빌드하고 `--runtime=nvidia`와 해당 카메라의 USB·영상 장치로 컨테이너를 시작한다. 호스트에 드라이버, 패키지, 체크아웃, 마운트를 추가하지 않는다. 런타임이 없으면 그 단계에서 중단한다.
3. 실제 CUDA 색 변환과 보정 좌표 계산을 검사한다. `/workspace/runs` 전체를 같은 위치에, 이전 소스와 네이티브 빌드 백업을 `/workspace/previous/`에 복사한다. 각 디렉터리의 파일 내용·상대 경로·빈 디렉터리·심볼릭 링크 대상을 SHA-256으로 대조한다. 기록과 모델 가중치, 인증 정보는 GitHub나 이미지에 넣지 않는다.
4. Codex 버전, B0 모델 해시와 29축·CRC, GPU 연산, 실제 D435i의 유효한 컬러와 깊이 각 30장 이상, 기체의 읽기 전용 상태를 확인한다. `backends`의 네 항목은 모두 `cuda`, `motor_commands_sent`는 0이어야 한다. 카메라 발행기가 컬러와 깊이 ROS 토픽을 제공한다. 프레임 수신 검사는 영상을 파일로 저장하지 않는다.

실패하면 원본을 유지하고 오류가 난 단계를 확인한다. 기존 이미지나 컨테이너가 생긴 뒤에는 처음부터 다시 실행하면 이름 충돌 검사에서 멈춘다. 이미 복사한 데이터에 덮어쓰지 않는다. 원본의 사용자 설정 등 위 세 디렉터리 밖에 필요한 파일이 남았는지도 확인한다.

## 2. 새 컨테이너에서 로그인과 재점검

**G1 호스트 SSH 셸**

```bash
docker exec -it jsj-g1-gpu bash
```

**새 컨테이너 내부**

```bash
codex login --device-auth
codex login status
g1-stair --check
g1 camera status --wait 20
g1 teleop --status
```

[공식 ARM64 Codex CLI 0.180.0](https://github.com/openai/codex/releases/tag/rust-v0.180.0)을 빌드 중 설치하고 버전과 SHA-256을 확인한다. 기존 로그인과 대화 기록은 자동 복사하지 않는다. [기기 인증](https://developers.openai.com/codex/auth/)에 쓰는 일회용 코드와 로그인 파일은 공유하지 않는다. 새 소스는 `/workspace/g1-source`에서 볼 수 있다. 모터 온도·배터리 경보, 기체 지지와 물리 조종기를 현장에서 확인하기 전에는 실기 텔레옵을 시작하지 않는다. [실기체 운용 절차](../../docs/real/README.md)

## 3. 운영 이름 전환

새 컨테이너가 검증된 뒤 기존 세션의 작업을 저장하고 두 컨테이너의 텔레옵·카메라·기록을 모두 종료한다. 원본에서 이관 이후 추가 기록이 생겼다면 먼저 보존한다. 보관용 이름이 이미 사용 중이면 비어 있는 다른 보관용 이름을 선택한다. 원본 중지 시 그 안에서 열린 Codex와 셸도 종료된다. 아래 명령은 이전 컨테이너를 정지 상태로 보관한다.

**G1 호스트 SSH 셸**

```bash
docker exec jsj-g1-gpu codex login status && \
docker exec jsj-g1-gpu g1-stair --check --backend cuda && \
docker exec jsj-g1-gpu python3 -B /opt/g1-stair/docker/gpu/verify-runs.py --expect "$(docker exec jsj-g1-tools python3 -B /workspace/g1-dev-ac4da5b/docker/gpu/verify-runs.py)" && \
docker rename jsj-g1-tools jsj-g1-tools-saved && \
docker rename jsj-g1-gpu jsj-g1-tools && \
docker stop jsj-g1-tools-saved && \
docker inspect jsj-g1-tools --format '{{.Config.Image}} {{.HostConfig.Runtime}} {{.State.Status}}' && \
docker exec -it jsj-g1-tools bash
```

두 번째 이름 변경에서 멈추면 원본은 `jsj-g1-tools-saved`로 계속 실행된다. 두 이름을 확인한 다음 필요하면 원본 이름만 되돌린다. 전환이 성공하면 `g1-jsj:gpu nvidia running`이 표시된다. 이전 컨테이너가 정지한 상태에서 2절의 로그인 상태와 장치 점검을 다시 통과하고, 실기 운용 절차에 따라 기존 8번 평지 보행과 필요한 파일까지 확인한 후에만 이전 컨테이너를 정리한다. 복구가 필요하면 새 컨테이너의 작업을 먼저 저장한 뒤 다음 순서로 이름을 되돌린다.

**G1 호스트 SSH 셸 · 복구 시에만**

```bash
docker stop jsj-g1-tools && docker rename jsj-g1-tools jsj-g1-gpu && docker rename jsj-g1-tools-saved jsj-g1-tools && docker start jsj-g1-tools
```

## 실행 장치와 점검 범위

| 기능 | 처리 위치 |
|---|---|
| 8번 평지 보행, SDK, 모니터 | PC2 CPU에서 기존 고수준 SDK 경로를 유지한다. 기체 내장 보행기의 내부 연산 장치는 여기서 지정하지 않는다. |
| 카메라 | [D435i의 D4](https://dev.realsenseai.com/docs/depth-post-processing-for-intel-realsense-depth-camera-d400-series/)가 원시 깊이를 계산한다. [Unitree TeleImager](https://github.com/unitreerobotics/teleimager/blob/main/src/teleimager/server.py#L1372-L1386)처럼 Z16과 센서의 깊이 단위를 사용한다. PC2에서 RGB 발행용 YUYV → BGR8 변환은 CUDA, USB 수신·ROS 발행은 CPU다. |
| 계단 거리 측정 | `g1 stairs live`와 `measure`에서 RealSense SDK가 계산한 광선에 깊이와 실측 보정을 적용하는 XYZ 변환은 CUDA다. 기존 평면 검출과 치수 판정은 CPU다. |
| B0 | 18×32 깊이 단위 변환·필터·정규화는 CUDA, 인코더·행동 정책은 Jetson ONNX Runtime GPU 1.16.0의 CUDA Graph, F200은 원본과 대조한 CUDA 커널이다. 각 그래프에서 주요 연산이 CUDA에 배치됐는지 예열 프로필을 읽고 CPU 기준값과 비교한다. 텐서 준비, 일부 ONNX 연산, 입력 기한·가상 토크·CRC 검사는 CPU에서 수행한다. GPU 연산이 확인되지 않으면 진단을 중단한다. |

[HALO의 G1 배포 사례](https://github.com/apple-aiml-research/ml-halo/blob/main/tracker/deploy_cpp/docs/depth.md)에서는 IR 두 장으로 깊이를 추정하는 TensorRT 경로와 D435i 자체 깊이를 구분한다. 여기서는 기존 B0 모델과 카메라의 Z16 입력을 유지한다. 개발본의 텔레옵 B0와 독립 진단의 `g1-stair --capture`, `g1-stair --live`는 상시 발행기의 640×480 60 Hz 깊이 스트림을 공유한다. 별도 B0 진단과 기록은 내장 보행기가 제어하고 기체가 실제로 정지한 상태에서 하나씩 실행한다.

## 2026-12-29 PC2에서 확인한 범위

- 기존 컨테이너에서 텔레옵 132개, 카메라 32개, 기하 계산 34개, 하드웨어 진단 15개 테스트를 통과했다. `--dry-run`에서 8번 요청과 `s` 잠금, 이동 입력 차단 및 평지 입력 복귀를 검증했다. 실물 전환 명령은 전송하지 않았다.
- D435i 깊이 단독 640×480 Z16에서 59.91 fps를 확인했다. CPU 변환으로 컬러·깊이 각 30장 이상과 ROS 루프백 수신을 확인했다. 외부 RViz 전송은 확인하지 않았다.
- FSM 1 기록 117쌍을 사용한 CPU 재생에서 추론 97회, 첫 목표각 차이 최대 약 127.5°, 가상 토크 최대 1.27배가 관찰됐다. 501 시작 자세를 검증한 결과로 쓸 수 없다. CPU 실시간 입력 시험 한 회에서는 400주기 중 123회가 5 ms를 넘었고 다른 시험에서는 20 ms 지연 차단도 있었다.

### 통합 NVIDIA 컨테이너 실측

PC2 호스트에서 [dev e26d3c8](https://github.com/tokengeoji/g1-edu-loco/commit/e26d3c860876a08e46ef3b44c8739a824baa3e2e)로 빌드한 이미지가 `--runtime=nvidia`로 시작됐다. 빌드에서 위 213개 테스트를 다시 통과했다. 다음은 운영자가 제공한 호스트 실행 결과다.

| 항목 | 확인 결과 |
|---|---|
| 데이터 이관 | 모델을 포함한 기록 2,207개 파일과 이전 소스 99개, 네이티브 백업 40개를 복사했다. 세 트리의 SHA-256이 각각 원본과 일치했다. |
| D435i | 640×480 실시간 USB에서 CUDA 색 변환 후 유효한 BGR8 33장과 깊이 30장을 받았다. 프레임 개수로 FPS를 판정하지 않았다. |
| CUDA 기준값 | YUYV 기준색 및 검정 영상 검사 통과. 합성 깊이·보정값을 사용한 Z16 → XYZ 검사에서 CPU 대비 최대 오차 0 m. 실제 공간의 거리 정확도는 별도로 측정해야 한다. |
| B0 | 깊이 전처리, 인코더, 행동 정책, F200 피드백에서 CUDA 실행을 확인했다. 29축 대응과 비활성 35개 메시지 슬롯의 CRC 검사를 통과했다. |
| 텔레옵 | `eth0`, DDS 0에서 읽기 전용 조회가 성공했다. 응답은 FSM 1(댐핑)이었다. 새 컨테이너의 실제 FSM 501 평지 보행 및 계단 전환은 시험하지 않았다. |
| Codex | CLI 0.180.0 실행을 확인했다. 빌드 시 기본 홈에 생긴 임시 디렉터리 정리 경고가 있었다. [Codex의 정리 코드](https://github.com/openai/codex/blob/rust-v0.180.0/codex-rs/arg0/src/lib.rs#L392-L418)는 이 경고 후에도 실행을 계속한다. 이후 빌드에서는 임시 홈에서만 버전을 검사한다. |

#### 같은 정지 기록으로 B0 재생

FSM 1에서 얻은 동일한 117쌍에 `--prior load`를 적용했다. 기존 컨테이너의 CPU(ONNX Runtime 1.17.3)와 새 컨테이너의 CUDA(1.16.0)에서 각각 97회 정책 출력을 계산했다. 각각 한 번 재생한 결과이며, 추론 시간에는 카메라 수신, 깊이 전처리, 제어기 전체 지연이 포함되지 않는다. 서로 다른 런타임과 환경이므로 장치 자체의 성능 비교로 일반화하지 않는다.

| 재생 환경 | 추론 p95 | 추론 p99 | 최대 | 모터 전송 |
|---|---:|---:|---:|---:|
| 기존 CPU | 1.29 ms | 1.41 ms | 2.34 ms | 0 |
| 새 CUDA | 5.72 ms | 7.07 ms | 7.08 ms | 0 |

두 재생 모두 오른쪽 어깨 롤에서 첫 목표각 차이가 약 127.5°이고 가상 요구 토크 최대치는 상한의 1.27배였다. 토크 상한 초과 41회, 목표 변화량 한계 초과 3회가 관찰됐다. 이 기록은 내장 보행 제어권 이양, 양발 지지, 실제 모터 토크 또는 501의 시작 자세를 검증하지 않는다. GPU 실시간 입력 지연과 기체 구동은 미검증 상태다.

<a id="b0-profile"></a>

## 통합 컨테이너에서 재측정한 지연과 전환 조건 · 2026-12-29

**현재 판정은 계단 구동 금지, 기존 CPU 컨테이너 보존이다.** PC2의 Ubuntu 20.04.6 ARM64, Python 3.8.10, CUDA 11.4, cuDNN 8.6, ONNX Runtime GPU 1.16.0에서 [기록 재생](../../docs/real/stair-policy.md)을 진행했다. CPU도 같은 컨테이너의 같은 런타임을 사용했다. 이전 표의 CPU 1.17.3과 구분한다.

### [프로파일러](../../evaluation/hardware/profile_b0.py) 결과

기존 비교와 같은 117쌍에 `--prior load`를 사용했다. 각 경로의 첫 재생을 버리고 매회 이력을 초기화했다. 순서를 순환하며 경로별 97주기 × 10회, 총 970주기의 경과시간을 집계했다. 한 기록의 반복이며 독립적인 실기 시험 10회가 아니다. 정책 입력 준비와 가상 목표 검사를 포함한다. 모델 로드, 그래프 캡처, 컴파일, 카메라·DDS 수신, 깊이 전처리와 가상 PD는 제외한다.

| 경로 | p50 ms | p95 ms | p99 ms | 최대 ms |
|---|---:|---:|---:|---:|
| CPU | 1.302 | 1.498 | 1.938 | 2.415 |
| 기존 CUDA | 4.084 | 4.955 | 5.662 | 7.141 |
| 최적화 CUDA | 1.493 | 1.647 | 1.780 | 3.127 |

CUDA의 p95가 66.8% 줄었다. 이번 비교에서 CPU보다 여전히 약 0.15 ms 길다. 한 번 더 재생해 각 동기 호출을 따로 측정했다. 인코더 p95는 1.343 → 0.824 ms, 행동 정책은 0.709 → 0.256 ms, F200은 2.811 → 0.204 ms였다. 호스트 호출과 복사 비용이 포함된다. 단계별 백분위수를 합산하지 않는다.

- 가장 긴 F200에서 작은 산술 노드가 반복되며 ORT 예열 중 CPU Sign 2회, GPU와 호스트 간 복사 노드 4회를 확인했다. [고정 그래프 전용 변환](../../evaluation/hardware/cuda_feedback.py)은 해시가 일치해야만 실행한다. ORT가 없앤 연속 형변환 22쌍을 반영하고 연산 결합에 따른 반올림 변화를 막았다. 초기화 중 한 번 컨테이너의 임시 디렉터리에서 nvcc로 [커널](../../evaluation/hardware/feedback.cu)을 컴파일한다. 원본 CUDA와 예열 출력이 다르면 중단한다. ONNX와 protobuf는 B0 전용 경로에만 설치했다.
- 인코더와 행동 정책은 [ORT CUDA Graph와 I/O Binding](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#using-cuda-graphs-preview)으로 고정 주소를 재사용한다. 세션별 단일 스레드에서 입력을 갱신한다. 저장본의 깊이 변환은 최대 100장씩 처리해 97장 전체 단일 측정이 8.148 → 1.283 ms였다. 실시간 입력은 한 장씩 처리한다.
- 기록 3개 × 이력 2종(`load`, `pose`)에서 깊이, 잠재 벡터, 행동 정책, F200과 보정 후 목표의 기존 CUDA 대비 최대 절대 차이가 모두 0이었다. 합성 F200 2,048개도 일치했다. CPU 비교는 기존 예열 허용치인 절대 1e-4, 상대 1e-3을 적용했다. 대표 기록의 `load` 목표각 최대 절대 차이는 9.14e-7 rad였다. 200 Hz 전체 실시간 처리와 기체 응답은 미검증이다.

### 시작 자세와 제어권

- 기존 기록 3개에는 FSM 정보가 없다. 운영 기록상 FSM 1인 비교 자료를 501로 간주하지 않는다. 읽기 전용 현재 조회도 FSM 1, GetFsmMode 0이었다. [SDK2 관절 표](https://github.com/unitreerobotics/unitree_sdk2/blob/aaf69cb56c9d5ed63d8b284008ec3a8ab999bec1/example/g1/low_level/g1_ankle_swing_example.cpp#L93-L125)와 학습 순서의 29축 및 부호, 비활성 35슬롯 CRC 검산을 통과했다. 허리 3축만 부호를 바꾼다.
- 오른쪽 어깨 롤은 SDK 23, 정책 4, 부호 +1(0 기반)이다. `load`에서 첫 측정각 약 −0.026 rad, 이력 환산 목표 −0.028 rad, 원시 행동 정책의 환산값 −2.363 rad, F200 후 −2.2515 rad였다. `pose`와 `load` 모두 첫 차이 127.5°와 가상 요구 토크 최대 1.269배가 남았다. `load`에서 첫 측정각 대비 20 ms 이동각 비율은 오른쪽 고관절 요가 최대 3.17배였다. 이후 연속 목표 초과 3회와 가상 토크 초과 41회도 유지됐다. 한계 변경이나 목표 보간으로 초과를 숨기지 않았다.
- 실제 501 정지 자세, 양발 하중, 직립 복귀와 제어권 이양이 미확인이다. [전환 검증 범위와 연구 사례](../../docs/real/stair-policy.md)를 따른다. 모터 전송은 0건이다.

### 기존 컨테이너 보존 사유

운영 경로의 Python, 네이티브 SDK, CUDA 라이브러리와 모델은 통합 컨테이너에서 확인했다. D435i CUDA 컬러 32장·깊이 30장, 합성 색상·XYZ 검사와 읽기 전용 상태 조회에 성공했다. 자동 테스트는 텔레옵 135개, 카메라 32개, 기하 34개, 진단 22개가 통과했다. 카메라 테스트에서 유효하지 않은 깊이 비교 경고가 있었다. 당시의 CUDA 최적화는 실행 중이던 컨테이너에 반영했다. 기존 이미지 자체는 갱신하지 않았다.

이관한 세 트리의 일반 파일은 각각 2,207개, 99개, 40개다. 과거 백업의 `before/{g1,g1stairs,g1_teleop}` 링크 3개가 이관 범위 밖의 `/workspace/g1-jsj-b5b164f`를 가리킨다. [검증 도구](verify-runs.py)는 링크 문자열을 해시한다. 해당 커밋의 소스는 Git 이력에 있지만 로컬 수정본의 존재는 확인할 수 없다. 운영 명령은 이 링크들을 사용하지 않는다.

원본에서 이관 이후 변경과 이관 범위 밖의 필요 파일을 확인·보존해야 한다. 컨테이너 내부에서는 호스트 Docker 상태를 확인하지 않았다. 원본 중지 후 통합 컨테이너 단독으로 모니터·카메라·상태·기록 재생을 재확인하고, 조작자 승인과 안전 점검을 거친 실제 8번 평지 보행·정지를 검증할 때까지 원본을 유지한다.
