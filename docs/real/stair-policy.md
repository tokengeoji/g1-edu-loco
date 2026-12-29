<!-- Author: Codex (IIC) -->
# PC2에서 계단 정책을 실센서로 점검하기

**용도는 정지한 기체에서 출력을 계산해 보는 것이다. 계단을 걷게 하는 명령은 없다.** 내장 보행기의 제어권을 유지한다. 모터 명령 발행, 사용자 제어 전환, 서비스 변경을 하지 않는다. 첫 점검은 계단·낭떠러지에서 떨어진 수평 바닥에서 한다. 기체와 어댑터의 첫 연결은 아직 확인하지 않았다.

[실기 텔레옵](../../src/g1_teleop/README.md)에서 조작자가 `s`로 정지와 이동키 잠금을 요청한다. 정지 응답, 기체의 실제 정지, 모터 온도, 배터리와 통신을 운영자가 각각 확인한다. 물리 조종기와 지지 수단, 숙련자 입회 등 [실기 운용 규칙](../../AGENTS.md)을 따른다. 입력 잠금은 다른 조종기나 프로그램을 차단하지 않는다. 아래 진단은 보행 중이나 저수준 제어 작업 중에는 사용하지 않는다.

## 1. 별도 진단 컨테이너 준비

G1 PC2에 SSH로 접속한다. **기존 운영 컨테이너를 교체하지 않는다.** 현재 프로젝트의 [ARM64 기본 이미지](../container-creation-ko.md)와 이름, 소유 대상, 역할, 이미지 ID를 확인한다. 아래 빌드는 프로젝트의 `g1-jsj:base`가 이미 PC2에 있을 때만 한다. 같은 이름의 진단 컨테이너가 있거나 다른 소유자의 이미지가 있으면 먼저 확인하고 보존한다. 새 빌드와 이미지 ID가 다른 컨테이너를 그대로 재사용하지 않는다.

**G1 호스트 · 로컬 이미지와 컨테이너 확인**

```bash
docker image inspect g1-jsj:base --format '{{.Id}} {{.Architecture}} {{index .Config.Labels "org.iic.g1.role"}}'
docker image ls --no-trunc g1-jsj:stair-shadow
docker ps -a --filter 'name=^/jsj-g1-stair-shadow$' --no-trunc
```

기본 이미지에 `arm64`, `operator-tools`가 표시되어야 한다. SDK 소스와 ARM64 CRC 라이브러리 해시가 다르면 빌드는 중단된다. CPU용 NumPy 1.24.4와 ONNX Runtime 1.17.3은 전용 경로에 해시를 검증해 설치한다. PC2 호스트에 저장소, 패키지, 모델을 직접 두지 않는다.

**G1 호스트 · 새 진단 이미지와 장치 목록을 확인하는 명령**

```bash
docker build --pull=false --platform linux/arm64 -f docker/stair/Dockerfile -t g1-jsj:stair-shadow 'https://github.com/tokengeoji/g1-edu-loco.git#dev'
docker image inspect g1-jsj:stair-shadow --format '{{.Id}} {{.Architecture}} {{index .Config.Labels "org.iic.g1.role"}}'
docker run --rm --pull never --runtime=runc --network none --cap-drop ALL --security-opt no-new-privileges:true g1-jsj:stair-shadow g1-stair-create-command
```

출력된 생성 명령에서 이름 `jsj-g1-stair-shadow`, 역할 `stair-shadow`, 해당 D435i의 USB·영상 장치만 포함됐는지 확인한다. 새 컨테이너가 필요할 때만 **G1 호스트**에서 출력된 Docker 명령을 실행한다. D435i가 한 대로 확인되지 않으면 명령을 출력하지 않는다. 운영 컨테이너에서 카메라가 사용 중이면 동시 점유를 시도하지 않는다. 마운트나 특권 모드를 쓰지 않는다.

**G1 호스트 · 생성 결과를 확인한 뒤 진단 셸 접속**

```bash
docker inspect jsj-g1-stair-shadow --format '{{.Image}} {{index .Config.Labels "org.iic.g1.role"}} {{.State.Status}}'
docker exec -it jsj-g1-stair-shadow bash
```

## 2. 동결 모델 확인

연구실의 GPU 1 실행 폴더에서 `gpu1_u346_f200_settled_20261229.tar`의 파일 ID를 확인한다. 승인된 계정의 단기 읽기 전용 OAuth 액세스 토큰이 있을 때만 비공개 파일을 받는다. ID는 링크의 파일 식별자다. 비밀번호나 인증 키를 명령줄, 대화, 파일, 환경 변수에 입력하지 않는다. 토큰은 컨테이너에서 화면에 표시되지 않는 프롬프트에만 입력한다. 이미 모델을 받은 경우 `g1-stair --check`만 실행한다.

**컨테이너 내부 · jsj-g1-stair-shadow**

```bash
g1-stair-fetch DRIVE_FILE_ID
g1-stair --check
```

[Drive 파일 다운로드 API](https://developers.google.com/workspace/drive/api/guides/manage-downloads)를 통해 쓰기 레이어의 `/workspace/runs/`에만 저장한다. 기존 파일을 덮어쓰지 않는다. 전체 5,335,040바이트와 SHA-256 `6e2f727f29c0f4e382c78951b035391d698283329cbc1b9bcf3fce03aa0bd48c`, 내부 구성 파일 4개의 해시를 검증한다. `--check`는 세 모델을 CPU에 로드하고 SDK 메시지의 35개 슬롯을 비활성으로 둔 채 메모리에서 29축 대응과 직렬화 전후 CRC를 점검한다. 통신 채널은 열지 않는다.

## 3. 정지 상태에서 진단

실기 텔레옵에서 정지 잠금을 유지한다. 직접 수신과 텔레옵의 `Enter` 센서 기록을 동시에 사용하지 않는다. 기본 NIC는 `eth0`, 도메인은 0이다. 환경과 다르면 운영자가 확인한 값을 사용한다.

**컨테이너 내부 · jsj-g1-stair-shadow, 정지 확인 후**

```bash
g1-stair --live --interface eth0 --domain 0 --prior load
```

- D435i의 USB Z16 640×480 60 Hz 영상과 SDK가 제공한 내부 보정·깊이 단위를 사용한다. 18×32 영역의 광선을 투영한다. 프레임 수신 후 최소 20 ms가 지난 영상만 고른다. 노출 시각, 장착 회전, 전송 시간은 별도 실측이 필요하다.
- SDK2의 `rt/lowstate`와 `rt/secondary_imu`를 구독한다. 29축 PR, 기체 유형 5, CRC, 온도, 각도·각속도·추정 토크, 시각 역전과 입력 누락을 검사한다. 80 °C는 연구실 경보 기준이다. 실기 발별 하중은 확인하지 못한다.
- 1초간 정지 이력을 채운 뒤 1초간 가상 전진 0.50 m/s를 넣는다. 정책 50 Hz, 가상 PD·발목 감쇠 200 Hz를 목표로 계산한다. 로봇은 출력에 반응하지 않는다. 직접 수신 모드는 원시 영상을 디스크에 저장하지 않는다.
- `--prior load`는 정지 중 측정한 각도·속도·추정 토크를 연구용 정지 제어기의 등가 목표각으로 바꿔 이전 행동 입력에만 쓴다. 내장 보행기의 실제 목표각과 이득은 알 수 없다. 비교용 `--prior pose`는 측정각을 그대로 넣는다. 두 방법 모두 네트워크는 고정한다.
- `missed_5ms`, 센서별 `repeated_*`, 수신 경과시간과 추론 소요 시간을 확인한다. 센서 수신 경과시간이 40 ms를 넘거나 한 처리 주기가 예정 시각에서 20 ms 이상 지연되면 진단을 중단한다. 이 기준은 진단을 위한 값이다. 실제 허용 제어 지연은 확인되지 않았다.
- `first_pose_gap_rad`는 첫 목표와 측정각의 차이다. `target_step_over_cycles`는 연속 목표각의 변화량이 20 ms 동안 최대 각속도로 이동할 수 있는 각도보다 컸던 횟수다. 실제 속도는 `dq`로 따로 검사한다. `peak_unclipped_pd_ratio`가 1을 넘으면 가상 PD가 모터 상한보다 큰 토크를 요구했다. 실제 추정 토크와 구분한다.

### 이미 기록한 신호 재사용

실기 텔레옵의 [정지 후 센서 기록](stair-data.md)이 있으면 USB를 다시 열지 않고 확인할 수 있다. 두 컨테이너가 모두 본인 소유인지 확인한다. 아래의 `stair-input-RUN`을 실제 폴더명으로 바꾼다. 대상에 같은 이름이 없을 때만 한 번 복사한다. 호스트 디스크에 중간 파일을 만들지 않는다.

**G1 호스트 · 같은 PC2의 두 컨테이너 사이에서만 전송**

```bash
docker exec jsj-g1-stair-shadow test ! -e /workspace/runs/stair-input-RUN && docker cp jsj-g1-tools:/workspace/runs/stair-input-RUN - | docker cp - jsj-g1-stair-shadow:/workspace/runs/
```

**컨테이너 내부 · jsj-g1-stair-shadow**

```bash
g1-stair --state /workspace/runs/stair-input-RUN/state --prior load
g1-stair --state /workspace/runs/stair-input-RUN/state --prior pose
```

두 계산은 같은 자료를 쓴다. 저장본은 50 Hz로 재표본화하며 누락된 200 Hz 상태나 원래 SDK 메시지의 CRC를 복원할 수 없다. 직접 수신과 재생 모두 `motor_commands_sent=0`, `transition_verified=false`, `support_verified=false`여야 한다. 정상 종료가 보행 승인이나 실기 성공을 의미하지 않는다.

## 실제 보행을 아직 허용할 수 없는 이유

[Unitree의 사용자 제어 전환 안내](https://support.unitree.com/home/en/G1_developer/sport_services_interface)는 내장 제어와 사용자 제어를 전환할 때 사용자 제어의 첫 자세와 마지막 자세가 모두 표준 직립이어야 한다고 명시한다. [공식 SDK의 전환 함수](https://github.com/unitreerobotics/unitree_sdk2/blob/aaf69cb56c9d5ed63d8b284008ec3a8ab999bec1/include/unitree/robot/g1/loco/g1_loco_client.hpp#L186-L211)를 자동 호출하지 않는다. 보행기의 제어권과 모터 발행은 이 진단과 분리한다.

모의시험에서는 별도 평지 정책과 시뮬레이터의 양발 하중·질량중심을 이용해 정지하고, 도착 평지에서 계속 전진한 상태로 평가를 마쳤다. 내장 보행기의 실제 제동 자세, 양발 지지, 표준 직립 복귀, 토크 포화와 통신 중단 시 동작을 검증하지 못했다. [같은 가중치로 측정한 결과와 한계](../experiments/2026-12-27-stairs/pc2_stairs_20261229.md)를 함께 확인한다. 저수준 작업은 별도의 공식 절차로 고수준 제어를 해제하고 기체를 거치대에 매단 상태에서만 진행한다.
