<!-- Author: Codex (IIC) -->
# Windows PC에서 G1 깊이 영상 보기

G1의 머리 D435i가 USB로 PC2에 깊이 프레임을 보낸다. PC2의 `/g1_head_camera` 노드가 `/g1/head/depth/image_rect_raw`를 발행한다. Windows 모니터는 로봇 유선망에서 이 토픽을 Cyclone DDS로 직접 구독한다. 모니터를 닫아도 PC2의 발행은 계속된다.

## 현재 Windows 작업 폴더에서 TTY로 보기

Windows 작업 폴더에 있는 `depth_tty.py`를 PowerShell에서 실행한다.

```powershell
Set-Location 'C:\Users\LG\Documents\Codex\2026-11-30\pc2-d435i-device-busy-0-1\work\G1-depth-monitor-Windows-x64'
& '.\runtime\python.exe' -B '.\depth_tty.py' --port 8767
```

이 명령은 해당 폴더에 이미 있는 TTY 스크립트와 Python 런타임을 사용한다. 아래 GitHub ZIP에 포함된 프로그램은 별도의 OpenCV 그래픽 뷰어다.

## GitHub 그래픽 뷰어 열기

1. **Windows x64 PC**를 로봇 유선망에 연결한다. 이 현장의 수신 PC 유선 주소는 `192.168.123.99`, DDS 도메인은 `0`이다.
2. [Windows 모니터가 들어 있는 브랜치 ZIP](https://github.com/tokengeoji/g1-edu-loco/archive/refs/heads/camera/windows-depth-viewer.zip)을 다운로드한 뒤 탐색기에서 **모두 압축 풀기**를 선택한다.
3. 풀린 저장소 폴더에서 **`tools\windows-depth\run.cmd`**를 더블클릭한다. 첫 실행은 인터넷에서 Windows용 Python 런타임과 필요한 패키지를 받고 파일 해시를 확인한다. 다음 실행부터 준비된 런타임을 재사용한다.
4. **G1 depth monitor** 창의 상태가 **LIVE**로 바뀌면 수신 중이다. 영상에 마우스를 올려 해당 픽셀의 깊이를 확인한다. 창에서 **Esc** 또는 **q**를 누르면 종료한다.

미리 구성된 포터블 ZIP `G1-depth-monitor-Windows-x64.zip`을 가지고 있으면 압축을 풀고 그 폴더 맨 위의 `run.cmd`를 실행한다. 이 배포본에는 런타임이 포함돼 있다.

## 화면 읽기

| 화면 항목 | 의미 |
| --- | --- |
| 깊이 색상과 검정 픽셀 | 색은 카메라 광축을 따른 깊이 Z(m)다. 검정은 측정값이 없는 픽셀이다. 아래 색상 눈금으로 거리를 읽는다. |
| Center patch median Z / Cursor pixel | 중앙 5×5 영역의 유효 깊이 중앙값과 마우스가 가리키는 원본 픽셀의 좌표·깊이다. |
| Valid pixels / P10·median·P90 | 프레임의 유효 픽셀 비율과 유효 깊이의 10·50·90백분위수다. |
| Last received / Hz | 마지막 프레임 수신 후 경과 시간과 뷰어가 실제로 처리한 수신 빈도다. 2초간 새 프레임이 없으면 이전 영상은 화면에서 숨긴다. |

## 다른 유선 주소 또는 색상 범위 사용

**Windows PowerShell · 압축을 푼 저장소의 최상위 폴더**

```powershell
ipconfig
.\tools\windows-depth\run.cmd --address 192.168.123.99 --domain 0 --range 0.6 1.5
```

`--address`에는 `ipconfig`에 표시된 Windows PC의 로봇망 **이더넷 IPv4**를 넣는다. 위 예시는 0.6~1.5 m를 색상 눈금으로 쓴다. 색상 범위 밖의 유효 픽셀은 끝 색으로 표시하고 수치는 원래 깊이를 유지한다. 화면 없이 수치를 보려면 명령 뒤에 `--terminal`을 붙인다.

## 화면이 대기 상태일 때

- **WAITING FOR DEPTH**가 계속되면 Windows 유선 IPv4와 도메인을 확인한다. DDS 탐색과 영상 수신에는 로봇 유선망에서 DDS UDP 트래픽이 Windows까지 도달해야 한다. PC2 원본 발행 상태는 [카메라 수신 검사](camera-check.md)에서 확인할 수 있다.
- 창이 열린 후 **STALE**로 바뀌면 이전에 수신했지만 새 깊이 프레임이 끊긴 상태다. 창 옆 터미널의 마지막 메시지와 수신 경과 시간을 확인한다.
- PowerShell의 `python3`가 `Python`만 출력하고 종료되는 PC에서도 위 실행 파일을 사용한다. 이 실행기는 함께 준비한 Python을 사용한다.

2026년 11월 30일 PC2에서 발행자 `/g1_head_camera`와 640×480 `16UC1` 원본 프레임을 확인했다. 도메인 0에서 4초 동안 ROS 2 프레임 82장을 수신했고, 뷰어의 네이티브 DDS 경로로도 `rt/g1/head/depth/image_rect_raw`를 직접 구독해 픽셀값을 확인했다. Windows PC에서의 수신 여부는 그 PC의 **LIVE** 상태로 확인한다.
