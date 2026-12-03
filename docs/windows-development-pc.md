<!-- Author: Codex (IIC) -->
# Windows에서 G1의 USB 카메라 영상 보기

RealSense D435i 한 대를 G1 PC2에 USB로 연결한다. Windows 개발 PC는 연구실 유선망에서 PC2에 SSH로 연결해 이 카메라의 컬러와 깊이를 함께 본다.

<a id="linux-engine"></a>

## 1. Windows 개발 컨테이너 준비

Windows x64 PC에서 Docker Desktop을 **Linux containers** 모드로 시작한다. PowerShell에서 `docker info --format '{{.OSType}}'`의 출력이 `linux`인지 확인한다. [Docker Desktop 설치 안내](https://docs.docker.com/desktop/setup/install/windows-install/)

**Windows PowerShell · 처음 한 번** 인터넷에 연결한 상태에서 실행한다.

```powershell
docker build --pull=false --platform linux/amd64 -f docker/windows/Dockerfile -t g1-jsj:windows-foxy 'https://github.com/tokengeoji/g1-edu-loco.git#jsj'
docker run -d --pull never --name jsj-g1-dev -e G1_RVIZ_BIND=0.0.0.0 -p 127.0.0.1:6080:6080 g1-jsj:windows-foxy
```

이미 만든 컨테이너가 꺼져 있으면 PowerShell에서 `docker start jsj-g1-dev`로 시작한다.

## 2. G1에서 실측 데이터 송신 시작

PC2에서 USB D435i 발행기와 SSH 중계기를 켜 둔다. 이미 둘 다 실행 중이면 바로 3단계로 간다. [Real 가이드 · PC2에서 USB 카메라 켜기](real/README.md#camera)

## 3. Windows에서 실시간으로 보기

**Windows PowerShell · 터미널 1**에서 수신기를 실행한다. PC2에 SSH 인증한 뒤 이 창을 열어 둔다.

```powershell
docker exec -it jsj-g1-dev g1 camera connect unitree@192.168.123.164
```

**Windows PowerShell · 터미널 2**에서 RViz2를 실행한다.

```powershell
docker exec -it jsj-g1-dev g1 camera rviz
```

Windows 브라우저에서 아래 화면을 열고 터미널 2에 표시된 일회성 VNC 암호를 입력한다. `Head color`와 `Head depth`에 같은 D435i의 컬러·깊이 영상이 갱신되면 연결된 것이다. [Windows 로컬 RViz2 화면 열기](http://127.0.0.1:6080/vnc.html?autoconnect=true&resize=scale)
