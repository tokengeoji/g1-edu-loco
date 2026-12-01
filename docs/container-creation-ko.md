<!-- Author: Codex (IIC) -->
# 컨테이너 최초 생성 명령

연구실 G1에 `jsj-g1-tools`가 이미 있으면 [G1 호스트에서 기존 컨테이너 시작·접속](g1-host-ko.md)으로 간다. 이 문서는 처음 설치하는 G1과 Windows에서 Docker 방식으로 영상을 수신할 때 사용한다.

## G1 PC2 호스트 · 운영 컨테이너 만들기

PC2에 SSH로 로그인한 셸에서 실행한다. USB D435i를 PC2에 연결한다.

**G1 호스트 · 기존 이름 확인**

```bash
docker ps -a --filter 'name=^/jsj-g1-tools$' --format '{{.Names}}  {{.Status}}'
```

출력이 비어 있을 때 아래 절차를 진행한다. 기존 컨테이너에는 실험 기록과 연구실의 RGB·깊이 자동 발행 설정이 들어 있을 수 있다. 교체가 필요하면 먼저 기록을 보관한다. [기존 운영 컨테이너 보관](previous-runs.md)

**G1 호스트 · ARM64 운영 이미지 빌드**

```bash
docker build --pull=false --platform linux/arm64 -f docker/base/Dockerfile -t g1-jsj:base 'https://github.com/tokengeoji/g1-edu-loco.git#jsj'
```

**G1 호스트 · 이 PC2의 USB 장치 경로를 포함한 생성 명령 출력**

```bash
docker run --pull never --rm --runtime=runc --network none --cap-drop ALL --security-opt no-new-privileges:true --entrypoint /usr/local/bin/g1-pc2-create-command g1-jsj:base
```

출력에서 `--device`와 D435i 장치 경로를 확인한다. **출력된 `docker create … && docker start jsj-g1-tools` 한 줄 전체를 같은 G1 호스트 셸에 복사해 실행한다.** 장치 번호는 PC2에서 감지한 값을 사용한다. ‘네트워크 전용 명령’이 출력되면 USB 연결을 확인하고 생성 명령을 다시 출력한다. [장치 탐색·생성 명령 구현](../docker/tools/pc2.sh)

새 기본 이미지는 컨테이너 시작 후 셸 접속을 기다린다. [G1 호스트에서 접속](g1-host-ko.md)한 뒤, USB D435i의 컬러·깊이 센서를 사용할 수 있으면 [컨테이너 내부 카메라 절차](operator-features-ko.md#depth)의 `--stream both`로 두 영상을 켠다. 기존 연구실 컨테이너의 Unitree 전방 RGB·D435i 깊이 자동 발행기는 그 컨테이너에 별도로 구성돼 있다.

## Windows PowerShell · 개발 컨테이너 만들기 (Docker 수신 시)

Windows에서 [ROS 2와 RViz2를 직접 실행](camera-ros2-ko.md)하는 경우에는 해당 안내로 간다. Docker로 수신하려면 Windows x64 PC에서 Docker Desktop을 Linux containers 모드로 시작한다.

**Windows PowerShell · 기존 이름 확인**

```powershell
docker ps -a --filter 'name=^/jsj-g1-dev$' --format '{{.Names}}  {{.Status}}'
```

**Windows PowerShell · 이름이 비어 있을 때 개발 이미지 빌드 및 컨테이너 생성**

```powershell
docker build --pull=false --platform linux/amd64 -f docker/windows/Dockerfile -t g1-jsj:windows-foxy 'https://github.com/tokengeoji/g1-edu-loco.git#jsj'
docker create --pull never --name jsj-g1-dev -e G1_RVIZ_BIND=0.0.0.0 -p 127.0.0.1:6080:6080 g1-jsj:windows-foxy
```

Windows에 만든 `jsj-g1-dev`를 처음 시작하거나 정지 후 재개할 때는 아래 한 줄을 실행한다. 이후 PowerShell에서 SSH 수신과 RViz2를 연다. [Windows Docker로 두 영상 수신](windows-development-pc.md)

**Windows PowerShell · 생성한 개발 컨테이너 시작**

```powershell
docker start jsj-g1-dev
```
