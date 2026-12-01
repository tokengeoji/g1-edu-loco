<!-- Author: Codex (IIC) -->
# G1-EDU 현장 시작 가이드

## 1. 실행할 위치 선택

처음 설치하는 PC2에서는 [컨테이너 생성 명령](container-creation-ko.md)을 사용한다. 이미 운영 중인 연구실 G1은 [G1 호스트에서 기존 컨테이너 접속](g1-host-ko.md)부터 진행한다. 접속한 다음 카메라를 사용할 때는 [컨테이너 내부 RGB·깊이 확인](operator-features-ko.md#depth)으로 바로 간다. 아래 소스 갱신 절차는 기존 이미지에 최신 도구를 적용하는 경우에 사용한다.

<a id="update-tools"></a>

## 2. 기존 컨테이너에서 최신 jsj 소스 사용

기존 텔레옵과 카메라 세션을 끝낸 뒤 한 셸에서 갱신한다. 체크아웃과 빌드 결과는 컨테이너 안에 저장된다. 기존 통합 이미지에 설치된 공식 C++ SDK(`/opt/unitree_robotics`)로 텔레옵 호출부를 빌드한다. 새 이미지에 포함된 버전을 그대로 쓸 때는 이 절을 건너뛴다.

**G1 컨테이너 내부 · 터미널 1 · 최초 체크아웃 또는 업데이트**

```bash
(
  set -e
  src=/workspace/jsj-teleop-src
  if [ -d "$src/.git" ]; then
    git -C "$src" status --short --branch
    test "$(git -C "$src" rev-parse --abbrev-ref HEAD)" = jsj
    git -C "$src" pull --ff-only origin jsj
  else
    git clone --depth 1 --branch jsj https://github.com/tokengeoji/g1-edu-loco.git "$src"
  fi
  cmake -S "$src/src/g1_teleop/native" -B /tmp/g1-loco-build \
    -Dunitree_sdk2_DIR=/opt/unitree_robotics/lib/cmake/unitree_sdk2 -DCMAKE_BUILD_TYPE=Release
  cmake --build /tmp/g1-loco-build --parallel 2
  cmake --install /tmp/g1-loco-build --prefix /workspace/jsj-teleop-native
  git -C "$src" log -1 --oneline
)
```

마지막 줄에 적용할 커밋이 출력됐는지 확인한다. **기존 이미지에서 갱신한 경우 새 PC2 셸을 열 때마다** 다음 블록을 먼저 실행한다. C++ 모듈은 `/workspace/jsj-teleop-native/`, 두 Python 패키지는 `/workspace/jsj-teleop-src/src/` 아래를 가리켜야 한다.

**G1 컨테이너 내부 · 터미널마다**

```bash
export PYTHONPATH="/workspace/jsj-teleop-src/src:/workspace/jsj-teleop-native${PYTHONPATH:+:$PYTHONPATH}"
cd /workspace
python3 -c 'from pathlib import Path; import _g1_loco, g1_teleop, g1stairs; print(*(Path(m.__file__).resolve() for m in (_g1_loco, g1_teleop, g1stairs)), sep="\n")'
```

## 3. 온도와 텔레옵

**G1 컨테이너 내부 · 터미널 1 · 첫 출력 후 10초마다 온도와 배터리 표시**

```bash
g1 interfaces
g1 health eth0
```

**G1 컨테이너 내부 · 터미널 2 · 실제 상태 조회 후 모의 조작**

```bash
g1 teleop --status --interface eth0 --domain 0
g1 teleop --dry-run
```

`i`와 `,`는 초기 배율에서 각각 `Move(0.3, 0, 0)`과 `Move(-0.3, 0, 0)`을 요청한다. `x` 한 번으로 순수 전후진 속도를 0.27 m/s로 낮출 수 있다. 상한은 0.30 m/s이며 `--straight-speed`를 명시하면 지정한 값으로 고정된다. `k` 또는 스페이스는 `StopMove()`, `Ctrl+C`는 최종 정지 후 종료다. 실제 상태를 읽고 같은 키를 모의 입력할 때는 `g1 teleop --preview --interface eth0 --domain 0`을 쓴다. [보행 전 점검](teleop-preflight.md)

**G1 컨테이너 내부 · 터미널 3 · 실제 변위를 읽기 전용으로 표시**

```bash
g1 teleop --feedback --interface eth0 --domain 0
```

실기체 비교는 숙련자가 물리 조종기를 들고 입회한 상태에서 온도·배터리, 기체 지지, 이동 공간을 확인한 뒤 진행한다. 802에서는 내장 보행기가 팔을 흔들 수 있다.

**G1 컨테이너 내부 · 터미널 2 · 조작자가 승인한 실기체 시험**

```bash
g1 teleop --live --interface eth0 --domain 0
```

1. `f`로 실제 FSM을 확인한다. 허리 3축 모델에서 고정구가 제거되고 Explore 앱의 허리 잠금이 해제됐으면 `8` → 4초 안에 `Enter`로 501을 요청할 수 있다. `f`에서 501이 표시되고 기체가 안정적으로 서 있는지 확인한다. 802 전환이 필요하면 `2`의 요청 대상이 802인지 확인한다. 대상이 801이면 `--run-fsm 802`를 명시해 다시 시작한다. 자세와 지지를 확인한 뒤 `2` → 4초 안에 `Enter`로 요청하고 `f`에서 **802**가 표시되는지 확인한다. `?`는 전체 키와 모드를 표시한다.
2. 정지 상태에서 `i`를 한 번 누르고 `k`로 정지한다. 터미널 3의 **시작 전방 Δ**와 실제 발걸음을 확인한다. 후진을 따로 비교할 때는 기체를 정지시키고 피드백을 다시 시작한 뒤 `,`를 누른다. 전진이면 양수, 후진이면 음수 방향의 변화를 본다.
3. 키 한 번은 1초짜리 `Move` 한 번을 요청한다. 같은 키를 길게 누르면 새 터미널 입력을 최대 10 Hz로 전송한다. 마지막 입력에서 1초가 지나면 `StopMove()`를 요청한다. `Ctrl+C`는 속도 0 응답을 출력하고 종료한다. 현장에서 기체 정지를 확인한다. 종료 정지 미확인이 표시되면 물리 조종기로 상태를 확인한다.

`Move(7105) 수락`은 보행 서비스가 반환한 코드 0이다. 11월 23일의 두 시험에서는 FSM 802에서 ±0.15 m/s를 요청하고도 기체가 제자리에 머물렀다. 이후 운영자는 +0.30 m/s 전진을 관찰했다. 순수 후진 −0.30 m/s에서의 결과는 별도 확인이 필요하다. 2차 시험의 타이머 반복 방식은 `--timed-velocity`로 선택한다. [실험 기록과 이후 전진 관찰](../src/g1_teleop/README.md#no-motion)

## 4. G1 컨테이너에서 카메라 켜기

현재 연구실의 `jsj-g1-tools`를 시작하면 전방 RGB와 D435i 깊이가 자동 발행된다. 컨테이너 안에서 [RGB·깊이 수신 확인](operator-features-ko.md#depth) 후 [같은 기록에 두 영상 저장](operator-features-ko.md#record-depth)을 실행한다.

## 5. Windows에서 두 영상 보기

유선으로 연결한 Windows PC에서 [Windows 명령 프롬프트와 RViz2 실행 순서](camera-ros2-ko.md)를 따른다. Docker Desktop으로 수신하는 PC에는 [PowerShell·SSH 중계 절차](windows-development-pc.md)가 있다.

## 6. 계단 치수 분석

기체를 고정한 상태로 [RGB와 깊이를 함께 기록](operator-features-ko.md#record-depth)한다. 같은 실험 폴더의 깊이 원본과 실측 기준점으로 [보정 → 단별 치수 계산 → 실측 비교](stair-record-processing-ko.md)를 진행한다. 발 디딤 후보 검사가 필요하면 [상세 측정 안내](stair-analysis.md)를 따른다.
