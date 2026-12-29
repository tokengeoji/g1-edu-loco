<!-- Author: Codex (IIC) -->
# PC2에서 계단 정책을 실센서로 점검하기

**용도는 정지한 기체에서 출력을 계산해 보는 것이다. 계단을 걷게 하는 명령은 없다.** 내장 보행기의 제어권을 유지한다. 모터 명령 발행, 사용자 제어 전환, 서비스 변경을 하지 않는다. 첫 점검은 계단·낭떠러지에서 떨어진 수평 바닥에서 한다. [같은 입력의 성능과 전환 차단 사유](../../docker/gpu/README.md#b0-profile)를 먼저 확인한다.

[실기 텔레옵](../../src/g1_teleop/README.md)에서 조작자가 `s`로 정지와 이동키 잠금을 요청한다. 정지 응답, 기체의 실제 정지, 모터 온도, 배터리와 통신을 운영자가 각각 확인한다. 물리 조종기와 지지 수단, 숙련자 입회 등 [실기 운용 규칙](../../AGENTS.md)을 따른다. 입력 잠금은 다른 조종기나 프로그램을 차단하지 않는다. 아래 진단은 보행 중이나 저수준 제어 작업 중에는 사용하지 않는다.

## 1. 통합 운영 셸

**G1 호스트 · SSH 셸**에서 현재 GPU 컨테이너에 접속한다. [이름 전환](../../docker/gpu/README.md) 후에는 동일 컨테이너의 새 이름을 사용한다. 별도 CPU 또는 계단 진단 컨테이너를 시작하지 않는다.

```bash
docker exec -it jsj-g1-gpu bash
```

## 2. 동결 모델 확인

**컨테이너 내부**에서 이관한 모델의 무결성과 실행 장치를 점검한다. 추가 다운로드는 필요 없다.

```bash
g1-stair --check --backend cuda
```

모델 묶음은 5,335,040바이트이며 SHA-256은 `6e2f727f29c0f4e382c78951b035391d698283329cbc1b9bcf3fce03aa0bd48c`다. 내부 파일 4개의 해시, CUDA 실행과 CPU 기준값, 29축 순서와 부호를 확인한다. SDK 메시지의 35개 슬롯을 비활성으로 유지하고 직렬화 전후의 CRC를 검산한다. 통신 채널을 열지 않는다.

## 3. 정지 상태에서 진단

텔레옵의 `s`는 정지 요청과 이동 입력 잠금만 수행한다. 이어서 `Enter`를 눌러도 기록이나 추론을 시작하지 않는다. 진단이 필요하면 잠금을 유지한 채 같은 컨테이너의 별도 셸을 사용한다. 아래 두 명령과 카메라 발행기는 D435i를 직접 열므로 한 번에 하나만 실행한다. 기본 NIC는 `eth0`, 도메인은 0이다. 환경과 다르면 운영자가 확인한 값을 사용한다.

### FSM 501 정지 자세만 기록하기

**컨테이너 내부 · 별도 셸, 실제 정지 확인 후**

```bash
g1-stair --capture --interface eth0 --domain 0
```

기록 중에는 텔레옵 키에서 손을 뗀다. 비상시에는 기록보다 현장의 정지 조치를 우선한다. 별도 읽기 전용 클라이언트가 2초간의 [센서 수집](stair-data.md#teleop-inputs) 전후에 `GetFsmId`와 `GetFsmMode`를 조회한다. 두 시점 모두 FSM 501, 모드 0(정적 상태)을 확인해야 저장한다. 자동 재생이나 B0 추론은 없다. 필요한 경우 출력된 `state` 경로로 아래의 `--state` 명령을 따로 실행한다.

기존 텔레옵 기록 프로세스는 시스템 Python 패키지에서 `crc_aarch64.so`를 찾지 못해 CRC 초기화에 실패했다. `g1-stair`는 이 라이브러리가 포함된 컨테이너의 `/opt/unitree_sdk2_python`에서 SDK를 불러온다. CRC 검사는 유지한다.

### 저장 없이 실시간으로 B0 진단하기

**컨테이너 내부 · 정지 확인 후**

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

[기록](stair-data.md)이 있는 운영 셸에서 `stair-input-RUN`을 실제 폴더명으로 바꾼다. 카메라나 DDS에 접속하지 않는다. 마지막 명령은 CPU와 CUDA 두 경로(기존·최적화)를 차례로 재생한다. 초기화·예열과 단계별 계측은 추론 통계에서 제외한다. `equivalent`가 거짓이면 오류로 종료한다.

**컨테이너 내부**

```bash
state=/workspace/runs/stair-input-RUN/state
g1-stair --state "$state" --prior load
g1-stair --state "$state" --prior pose
g1-stair --profile --state "$state" --prior load --repeats 10
```

`first_gap_detail`에서 최대 차이 축의 SDK 및 정책 인덱스(0부터), 부호, 측정각, 이력과 행동 정책·피드백·최종 목표를 대조한다. `first_pose_to_speed_ratio`는 첫 측정각과 첫 가상 목표의 차이를 20 ms 동안의 최대 이동각으로 나눈 29축 최댓값이다. 실제 각속도와 구별한다. 이후 연속 목표의 초과 횟수는 별도로 집계한다.

`entry_fsm_id`와 `entry_fsm_mode`는 `--capture`가 기록 직전에 확인한 값이다. 이전 자료와 직접 수신 진단은 미상으로 남긴다. 정지 이력의 수평 속력·몸통 각속도·관절 속력은 [모의 정지 판정](../../simulation/teleop/stop_balance.py)의 0.03 m/s, 0.08 rad/s, 0.30 rad/s와 비교한다. 실기체의 3차원 골반 속도, 양발 하중이나 지속 정지를 보증하지 않는다. `entry_blockers`는 미확인 항목과 초과 원인을 표시하며 `transfer_allowed`는 항상 거짓이다.

저장본은 50 Hz로 재표본화하며 누락된 200 Hz 상태나 원래 SDK 메시지의 CRC를 복원할 수 없다. 직접 수신과 재생 모두 `motor_commands_sent=0`, `transition_verified=false`, `support_verified=false`여야 한다. 정상 종료가 보행 승인이나 실기 성공을 의미하지 않는다.

## 실제 보행을 아직 허용할 수 없는 이유

[Unitree의 사용자 제어 전환 안내](https://support.unitree.com/home/en/G1_developer/sport_services_interface)는 내장 제어와 사용자 제어를 전환할 때 사용자 제어의 첫 자세와 마지막 자세가 모두 표준 직립이어야 한다고 명시한다. [공식 SDK의 전환 함수](https://github.com/unitreerobotics/unitree_sdk2/blob/aaf69cb56c9d5ed63d8b284008ec3a8ab999bec1/include/unitree/robot/g1/loco/g1_loco_client.hpp#L186-L211)를 자동 호출하지 않는다. 보행기의 제어권과 모터 발행은 이 진단과 분리한다.

모의시험에서는 별도 평지 정책과 시뮬레이터의 양발 하중·질량중심을 이용해 정지하고, 도착 평지에서 계속 전진한 상태로 평가를 마쳤다. 내장 보행기의 실제 제동 자세, 양발 지지, 표준 직립 복귀, 토크 포화와 통신 중단 시 동작을 검증하지 못했다. [같은 가중치로 측정한 결과와 한계](../experiments/2026-12-27-stairs/pc2_stairs_20261229.md)를 함께 확인한다. 저수준 작업은 별도의 공식 절차로 고수준 제어를 해제하고 기체를 거치대에 매단 상태에서만 진행한다.

### 공식 예제와 연구의 적용 범위

- PC2에 설치된 [SDK2 aaf69cb의 사용자 제어 예제](https://github.com/unitreerobotics/unitree_sdk2/blob/aaf69cb56c9d5ed63d8b284008ec3a8ab999bec1/example/g1/high_level/g1_userctrl_dds_example.cpp#L92-L138)는 FSM 1에서만 시작한다. FSM 501에서 바로 인계할 수 있다는 근거가 없다. [서비스 해제를 사용하는 저수준 예제](https://github.com/unitreerobotics/unitree_sdk2/blob/aaf69cb56c9d5ed63d8b284008ec3a8ab999bec1/example/g1/low_level/g1_ankle_swing_example.cpp#L177-L195)도 별도 절차다. 연구실 지정 SDK 가이드와 사용자 매뉴얼 v1.5.3의 조작 절차를 함께 확인한다.
- [Hiking in the Wild](https://arxiv.org/html/2601.07718v2#A2)는 G1에서 비동기 깊이 처리와 50 Hz 정책을 사용한다. 카메라 프로필과 처리 지연은 PC2에서 다시 측정해야 한다. [InstinctMJ](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/README.md#attention)가 지적한 학습·배포 관절 순서 차이를 고려해 이 프로젝트는 SDK 슬롯과 학습 축을 독립된 표로 대조한다.
- 다음 검증에는 조작자 확인과 안전 준비를 갖춘 평지의 실제 501 정지 기록이 필요하다. 시작·복귀 직립, 양발 지지, 이전 목표와 이득, 통신 단절·지연·포화 시 중단과 복귀를 각각 검증한다. 모의시험은 지정 Sim PC에서 진행한다. 실기체에서 이 조건을 입증하기 전에는 `s`에 제어권 전환을 연결하지 않는다.

### 2026-12-29 기록 경로 분리 점검

운영자 로그에서 FSM 501과 정지 요청 수락을 확인했다. 이전 경로는 CRC 초기화에서 중단돼 해당 시도의 관절 자세와 B0 출력을 얻지 못했다. 통합 컨테이너에서 기본 Python의 라이브러리 누락을 재현했다. `g1-stair --check` 경로에서 실제 SDK의 합성 HG LowState를 검사하고, 별도 시험에서 손상된 CRC가 차단되는지 확인했다. 텔레옵 133개와 진단 25개 테스트가 통과했다. 기록 전후 상태 검사는 모의 응답으로 검증했다. 분리 후 실제 FSM 501에서의 USB·DDS 동시 기록은 미검증이다.
