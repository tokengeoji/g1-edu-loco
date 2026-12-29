<!-- Author: Codex (IIC) -->
# Real · G1 EDU 실기체 사용 가이드

**계단 실기 보행은 보류 중이다.** 현재 [계단 정책의 PC2 점검 절차](stair-policy.md)는 정지한 기체의 센서로 출력을 계산한다. 모터 명령은 보내지 않는다. [전환과 제어 지연 시험 결과](../experiments/2026-12-27-stairs/pc2_stairs_20261229.md)

[PC2 통합 NVIDIA 컨테이너로 교체하기](../../docker/gpu/README.md) · 한 컨테이너에서 8번 평지 텔레옵은 기존 CPU 경로를 유지하고, 카메라 색 변환, 계단 측정용 3차원 좌표 변환과 B0 깊이 전처리·정책 추론은 GPU를 사용한다. FSM 501에서 `s`로 정지와 입력 잠금을 요청하면 [B0 계단 모드](stair-policy.md)가 D435i와 기체 상태를 실시간으로 읽어 가상 목표를 계산한다. 센서 파일은 저장하지 않으며 내장 보행기가 제어권을 유지한다. [가상 전진과 평지 복귀 키](../../src/g1_teleop/README.md)

**G1 EDU의 내장 보행기를 키보드로 조종하려면** Windows에서 PC2에 접속한 뒤 [보행 상태 확인과 키보드 조종](#monitoring)으로 이동한다. **카메라를 보려면** D435i를 G1 PC2에 USB로 연결하고 아래 1~3단계를 따른다.

12월 3일 운영자는 `--waist-3dof`로 시작해 `v → Enter`를 누른 뒤 전후진·옆걸음·대각선 이동을 관찰했다. 그때 기체가 회신한 FSM 번호는 남아 있지 않다. 12월 7일에는 FSM 501 응답과 전후진·정지를 확인했다. 논문의 깊이 정책으로 연구실 기체를 구동하는 실물 계단 시험은 아직 수행하지 않았다. [실기체 보행 기록](../teleop-802-501-comparison.md) · [실기체 계단 데이터 흐름](stair-data.md) · [개발 PC에서 논문 원본 실행](../sim/paper-original.md)

<a id="pc2"></a>
<a id="create"></a>

현재 PC2의 운영 대상은 `jsj-g1-gpu` 하나다. 이미 이관한 장비에서는 빌드와 복사를 반복하지 않는다. Windows 영상 수신에는 [Windows 개발 컨테이너](../windows-development-pc.md#1-windows-개발-컨테이너-준비)를 사용한다.

<a id="shell"></a>
<a id="resume"></a>

## 1. Windows에서 G1 PC2에 접속

**Windows PowerShell**에서 연구실 유선망에 연결된 PC2에 로그인한다.

```powershell
ssh unitree@192.168.123.164
```

**G1 호스트 · SSH로 로그인한 터미널**에서 운영 컨테이너에 들어간다. 아래 명령은 이름 변경 전 기준이다. [운영 이름 전환](../../docker/gpu/README.md)을 완료했다면 같은 GPU 컨테이너의 새 이름을 쓴다.

```bash
docker exec -it jsj-g1-gpu bash
```

<a id="camera"></a>

## 2. PC2에서 USB 카메라 켜기

**G1 컨테이너 내부 · 첫 번째 SSH 터미널**에서 D435i의 컬러·깊이 발행기를 시작한다. 이미 이 발행기가 켜져 있으면 두 번째 SSH 터미널의 중계 단계로 간다.

```bash
g1 camera start
```

**G1 컨테이너 내부 · 두 번째 SSH 터미널**에서 Windows로 보낼 영상을 중계한다. 새 PowerShell에서 1번처럼 접속한 뒤 실행하고, 영상을 보는 동안 두 SSH 터미널을 열어 둔다.

```bash
g1 camera remote serve
```

## 3. Windows에서 영상 보기

**Windows PowerShell · 새 창**에서 수신기를 시작하고 SSH 인증 후 창을 열어 둔다. Windows 개발 컨테이너가 멈춰 있으면 먼저 `docker start jsj-g1-dev`를 실행한다.

```powershell
docker exec -it jsj-g1-dev g1 camera connect unitree@192.168.123.164
```

**Windows PowerShell · 다른 창**에서 RViz2를 연다.

```powershell
docker exec -it jsj-g1-dev g1 camera rviz
```

Windows 브라우저에서 아래 화면을 열고 RViz2 터미널에 표시된 암호를 입력한다. `Head color`와 `Head depth`에서 D435i의 두 영상을 확인한다. [Windows 로컬 RViz2 화면](http://127.0.0.1:6080/vnc.html?autoconnect=true&resize=scale)

<a id="monitoring"></a>

## 온도 확인과 키보드 조종

연구실에서 만든 `g1 teleop`은 Unitree SDK2로 속도·정지·모드 요청을 보내는 키보드 조종기다. 요청을 받은 **G1의 기존 내장 보행기**가 균형을 잡고 발을 디딘다. [실기체 방향 이동과 발 디딤 관찰](../teleop-802-501-comparison.md)

**G1 컨테이너 내부 · 첫 번째 셸**에서 모터 온도와 배터리를 확인하고 보행 중에도 모니터를 열어 둔다.

```bash
g1 health eth0
```

**G1 컨테이너 내부 · 별도 SSH 셸**에서 보행 서비스를 조회한 뒤 키보드 조종기를 연다. 기본 연결은 PC2의 `eth0`, DDS 도메인 0이다.

```bash
g1 teleop --status
g1 teleop
```

허리 3축 기체의 고정구 제거와 앱 잠금 해제를 확인하고 `8 → Enter`를 누른다. `f`로 실제 FSM 501을 확인한 뒤 `i` 전진, `,` 후진, `k` 정지를 사용한다. [보행 전 점검과 모드 선택](../teleop-preflight.md)

<a id="geometry"></a>
<a id="sdk"></a>

[촬영 기록과 계단 측정](../operator-features-ko.md#record-depth) · [실기체 SDK와 이미지 구성](../../docker/base/README.md) · [Sim 가이드](../sim/README.md)
