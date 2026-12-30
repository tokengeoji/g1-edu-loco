<!-- Author: Codex (IIC) -->
# Real · G1 EDU 실기체 사용 가이드

**GPU 텔레옵 시작 안내에 ‘B0 거치대 지지 시험용’이 표시되는 버전에만 아래 전환 절차가 적용된다.** 평지에서는 내장 보행기를 사용한다. D435i는 텔레옵과 독립적으로 계속 실행된다. 모델과 센서를 확인하는 [별도 진단](stair-policy.md#diagnostics)은 모터 명령을 보내지 않는다.

**개발본의 `s`는 GPU 실기 텔레옵에서 B0 정책을 선택한다.** FSM 501에서 정지를 요청하고 깊이·관절·몸통 IMU와 CUDA 추론을 검사한다. 준비 후 현장 조작자가 `Enter`로 확인하면 사용자 제어 인계를 요청한다. 거치대와 하네스로 기체를 매단 시험 전용이다. B0의 실제 평지·계단 보행은 시험하지 않았다. [인계·전진·정지·복귀 조건](stair-policy.md#b0-control) · [텔레옵 키 안내](../../src/g1_teleop/README.md#b0-control)

**G1 EDU의 내장 보행기를 키보드로 조종하려면** Windows에서 PC2에 접속한 뒤 [보행 상태 확인과 키보드 조종](#monitoring)으로 이동한다. **카메라를 보려면** D435i를 G1 PC2에 USB로 연결하고 아래 1~3단계를 따른다.

12월 3일 운영자는 `--waist-3dof`로 시작해 `v → Enter`를 누른 뒤 전후진·옆걸음·대각선 이동을 관찰했다. 그때 기체가 회신한 FSM 번호는 남아 있지 않다. 12월 7일에는 FSM 501 응답과 전후진·정지를 확인했다. 논문의 깊이 정책으로 연구실 기체를 구동하는 실물 계단 시험은 아직 수행하지 않았다. [실기체 보행 기록](../teleop-802-501-comparison.md) · [실기체 계단 데이터 흐름](stair-data.md) · [개발 PC에서 논문 원본 실행](../sim/paper-original.md)

<a id="pc2"></a>
<a id="create"></a>

PC2에서는 GPU 컨테이너 하나로 카메라와 텔레옵을 운영한다. D435i 장치 매핑을 갱신했다면 `jsj-g1-gpu-d435i`, 기존 구성이라면 `jsj-g1-gpu`를 쓴다. [D435i 장치 매핑 갱신](../../docker/gpu/README.md#camera-remap) · [Windows 개발 컨테이너](../windows-development-pc.md#1-windows-개발-컨테이너-준비)

<a id="shell"></a>
<a id="resume"></a>

## 1. Windows에서 G1 PC2에 접속

**Windows PowerShell**에서 연구실 유선망에 연결된 PC2에 로그인한다.

```powershell
ssh unitree@192.168.123.164
```

**G1 호스트 · SSH로 로그인한 터미널**에서 운영 컨테이너에 들어간다. 아래 명령은 장치 매핑 갱신 후 기준이다. 기존 구성이면 이름을 `jsj-g1-gpu`로 바꾼다.

```bash
docker exec -it jsj-g1-gpu-d435i bash
```

<a id="camera"></a>

## 2. PC2에서 카메라 수신 확인과 영상 중계

새 GPU 컨테이너가 시작되면 `g1 camera keep-alive`가 D435i를 열고 컬러와 깊이를 계속 발행한다. **G1 컨테이너 내부**에서 `setup`으로 발행기를 확인한다. 꺼져 있으면 시작하고 실행 중이면 기존 발행기를 사용한다. 유효 프레임을 각각 30장 이상 받을 때까지 최대 20초간 기다린다. 이후 `status`는 현재 수신 상태만 조회한다.

```bash
g1 camera setup
g1 camera status
```

상태에 `Unitree videohub`가 표시되면 D435i USB 깊이와 Unitree 전방 컬러를 따로 요청한다. 두 영상의 촬영 시각과 시야 일치는 보장되지 않는다. 한쪽이 미수신이면 다른 쪽의 유효 프레임이 늘어나는지 확인한다. 깊이 미수신 상태에서는 계단 진단에 필요한 거리 자료가 없다. [영상 출처와 보정 정보](stair-data.md)

**G1 컨테이너 내부 · 같은 셸**에서 확인이 성공하면 ROS 영상을 Windows로 중계한다. 중계 시작 시 현재 컬러 소스를 선택한다. 영상을 보는 동안 이 SSH 터미널을 열어 둔다. 장치 매핑 누락이 표시되면 [카메라 연결 복구 절차](../../docker/gpu/README.md#camera-remap)를 따른다.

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

Windows 브라우저에서 아래 화면을 열고 RViz2 터미널에 표시된 암호를 입력한다. `Head color`에서 선택된 컬러 영상, `Head depth`에서 D435i 깊이를 확인한다. [Windows 로컬 RViz2 화면](http://127.0.0.1:6080/vnc.html?autoconnect=true&resize=scale)

<a id="monitoring"></a>

## 온도 확인과 키보드 조종

내장 보행기 조종 시 `g1 teleop`은 Unitree SDK2로 속도·정지·모드 요청을 보낸다. 요청을 받은 **G1의 기존 내장 보행기**가 균형을 잡고 발을 디딘다. [실기체 방향 이동과 발 디딤 관찰](../teleop-802-501-comparison.md)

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
