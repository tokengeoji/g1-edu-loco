<!-- Author: Codex (IIC) -->
# Real · G1 EDU 실기체 사용 가이드

RealSense D435i를 **G1 PC2에 USB로 연결**하고, **Windows 개발 PC에서 SSH를 통해 컬러와 깊이 영상을 본다**. PC2에서 카메라를 켜고 Windows에서 화면을 여는 순서다.

계단 깊이의 단위·보정값·촬영 시각과 기체 IMU·관절 기록의 관계는 [실기체 계단 데이터 흐름](stair-data.md)에서 확인한다.

<a id="pc2"></a>
<a id="create"></a>

처음 설치할 때는 D435i를 연결한 상태로 [G1 PC2에 USB 장치를 전달하는 컨테이너 생성](../container-creation-ko.md)과 [Windows 개발 컨테이너 준비](../windows-development-pc.md#1-windows-개발-컨테이너-준비)를 한 번 진행한다.

<a id="shell"></a>
<a id="resume"></a>

## 1. Windows에서 G1 PC2에 접속

**Windows PowerShell**에서 연구실 유선망에 연결된 PC2에 로그인한다.

```powershell
ssh unitree@192.168.123.164
```

**G1 호스트 · SSH로 로그인한 터미널**에서 운영 컨테이너에 들어간다. 멈춰 있으면 먼저 `docker start jsj-g1-tools`를 실행한다.

```bash
docker exec -it jsj-g1-tools bash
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

**G1 컨테이너 내부**에서 `g1 health eth0`로 모터 온도와 배터리를 확인한다. 보행 실험 때는 모니터를 켜 두고 별도 G1 컨테이너 셸에서 `g1 teleop --status --interface eth0 --domain 0`로 상태를 확인한다. 실기체 조작 시 `g1 teleop --live --interface eth0 --domain 0`을 실행한다. 허리 3축 기체의 고정구 제거와 앱 잠금 해제를 확인하고 `8 → Enter`를 누른다. `f`로 실제 FSM 501을 확인한 뒤 `i` 전진, `,` 후진, `k` 정지를 사용한다. [보행 전 점검과 모드 선택](../teleop-preflight.md)

<a id="geometry"></a>
<a id="sdk"></a>

[촬영 기록과 계단 측정](../operator-features-ko.md#record-depth) · [실기체 SDK와 이미지 구성](../../docker/base/README.md) · [Sim 가이드](../sim/README.md)
