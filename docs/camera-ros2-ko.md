<!-- Author: Codex (IIC) -->
# 별도 실험 · Unitree 전방 RGB와 D435i 깊이 함께 보기

PC2에서 받은 Unitree 전방 RGB와 D435i 깊이를 Windows의 `jsj-g1-dev` Docker 컨테이너로 전달한다. 두 영상은 서로 다른 광학 좌표계를 사용한다. 아래 토픽은 2026년 12월 1일 연구실 G1 컨테이너에서 수신한 구성이다. 11월 30일 Windows에서 관측한 깊이 약 30 Hz는 별도 현장 기록이며, 이 Docker 중계 경로의 기본 송신 한도는 채널당 5 Hz다. [카메라 현장 기록](camera-check.md#field) · [중계 채널과 속도](remote-camera.md)

| 영상 | PC2에서 확인할 토픽 | Windows 개발 컨테이너에서 확인할 토픽 |
| --- | --- | --- |
| Unitree 전방 컬러, 640×360 `bgr8` | `/g1/unitree_front/color/image_raw` | `/g1_remote/color/image_raw` |
| D435i 깊이, 640×480 `16UC1`, mm | `/g1/head/depth/image_rect_raw` | `/g1_remote/depth/image_rect_raw` |

1. **G1 컨테이너 내부**에서 [두 영상의 수신 확인](operator-features-ko.md#depth)을 진행하고 [SSH 중계](operator-features-ko.md#windows-relay)를 별도 셸에서 시작한다.
2. **Windows PowerShell**에서 [Windows Docker 접속·수신](windows-development-pc.md)을 따라 `jsj-g1-dev`의 수신기를 시작한다. 수신 터미널을 열어 둔다.
3. **Windows PowerShell · 두 번째 터미널**에서 한 장씩 수신하고 개발 컨테이너의 RViz2를 연다.

```powershell
docker exec -it jsj-g1-dev g1 camera remote tty --topic /g1_remote/color/image_raw --once
docker exec -it jsj-g1-dev g1 camera remote tty --topic /g1_remote/depth/image_rect_raw --once
docker exec -it jsj-g1-dev g1 camera rviz
```

Windows 브라우저에서 [로컬 RViz2 화면](http://127.0.0.1:6080/vnc.html?autoconnect=true&resize=scale)을 열고 터미널에 표시된 암호를 입력한다. 각 Image 디스플레이에서 프레임이 갱신되는지 확인한다. 한쪽만 보이면 먼저 PC2에서 해당 토픽의 `samples_received`가 증가하는지 살펴본다. [수신 문제 점검](windows-development-pc.md)
