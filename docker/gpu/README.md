<!-- Author: Codex (IIC) -->
# PC2 운영 컨테이너를 NVIDIA 이미지 하나로 교체하기

운영 시에는 **`jsj-g1-tools` 한 개**에서 평지 텔레옵, 카메라, B0 계단 정책 진단, 모니터와 Codex를 실행한다. 복사와 점검을 마칠 때까지 새 컨테이너 이름은 `jsj-g1-gpu`다. 기존 컨테이너가 없어도 새 컨테이너는 자체 소스, SDK, 모델과 기록으로 작동하도록 구성했다. 이미지의 기반은 PC2에 이미 있는 `g1-jsj:base`다.

**실기체 계단 보행은 아직 보류 중이다.** 8번의 공식 [G1 LocoClient](https://github.com/unitreerobotics/unitree_sdk2/blob/main/include/unitree/robot/g1/loco/g1_loco_client.hpp#L217-L221)와 속도·정지 처리는 유지한다. 501에서 `s`는 정지 요청과 이동 입력 잠금이다. 실제 정지를 확인하고 4초 안에 `Enter`를 누르면 USB 깊이와 관절·몸통 IMU 등을 2초 기록하고 방금 받은 입력으로 B0를 계산한다. 관절 명령을 발행하거나 제어권을 넘기지 않는다. [평지 입력 복귀와 키 안내](../../src/g1_teleop/README.md) · [제어 전환 시험 결과](../../docs/real/stair-policy.md)

## 1. PC2에서 이관 명령 출력

대상은 ARM64 Orin SM 87, [JetPack 5.1.1 계열](https://developer.nvidia.com/embedded/jetpack-sdk-511), L4T 35.3.1, CUDA 11.4, cuDNN 8.6이다. 기존 PC2 운영 컨테이너에 이번 작업본이 배치된 경우에 사용한다. 기존 셸에서 텔레옵과 기록을 종료하고 D435i를 점유하는 프로그램을 닫는다. 기존 컨테이너는 실행 상태로 둔다. **두 컨테이너에서 동시에 텔레옵을 열 수 없도록 운영자가 관리한다.** 잠금 파일은 컨테이너별로 분리된다.

**G1 호스트 SSH 셸**

```bash
docker exec jsj-g1-tools /workspace/g1-dev-ac4da5b/docker/gpu/migration
```

위 명령은 USB D435i 한 대를 찾아 명령을 출력한다. **출력된 첫 `docker exec`부터 마지막 `g1 teleop --status`까지 확인한 뒤 같은 G1 호스트 SSH 셸에서 전체를 한 번 실행한다.** 출력 후 USB를 재연결했다면 다시 출력한다. [명령 생성 코드](migration)에는 기존 컨테이너를 중지하거나 지우는 명령이 없다.

1. Docker의 `nvidia` 런타임, 원본 컨테이너와 `g1-jsj:base`의 이미지 ID, 역할, 아키텍처, 새 이름 충돌과 텔레옵 잠금을 확인한다. 대상은 본인 소유의 PC2 환경으로 한정한다.
2. 공개 GitHub `dev`에서 [Dockerfile](Dockerfile)을 빌드하고 `--runtime=nvidia`와 해당 카메라의 USB·영상 장치로 컨테이너를 시작한다. 호스트에 드라이버, 패키지, 체크아웃, 마운트를 추가하지 않는다. 런타임이 없으면 그 단계에서 중단한다.
3. 실제 CUDA 색 변환과 보정 좌표 계산을 검사한다. `/workspace/runs` 전체를 같은 위치에, 이전 소스와 네이티브 빌드 백업을 `/workspace/previous/`에 복사한다. 각 디렉터리의 파일 내용·상대 경로·빈 디렉터리·심볼릭 링크 대상을 SHA-256으로 대조한다. 기록과 모델 가중치, 인증 정보는 GitHub나 이미지에 넣지 않는다.
4. Codex 버전, B0 모델 해시와 29축·CRC, GPU 연산, 실제 D435i의 유효한 컬러와 깊이 각 30장 이상, 기체의 읽기 전용 상태를 확인한다. `backends`의 네 항목은 모두 `cuda`, `motor_commands_sent`는 0이어야 한다. USB 영상은 외부로 송신하거나 저장하지 않는다.

실패하면 원본을 유지하고 오류가 난 단계를 확인한다. 기존 이미지나 컨테이너가 생긴 뒤에는 처음부터 다시 실행하면 이름 충돌 검사에서 멈춘다. 이미 복사한 데이터에 덮어쓰지 않는다. 원본의 사용자 설정 등 위 세 디렉터리 밖에 필요한 파일이 남았는지도 확인한다.

## 2. 새 컨테이너에서 로그인과 재점검

**G1 호스트 SSH 셸**

```bash
docker exec -it jsj-g1-gpu bash
```

**새 컨테이너 내부**

```bash
codex login --device-auth
codex login status
g1-stair --check
python3 -B /opt/g1-stair/docker/gpu/check-camera.py
g1 teleop --status
```

[공식 ARM64 Codex CLI 0.180.0](https://github.com/openai/codex/releases/tag/rust-v0.180.0)을 빌드 중 설치하고 버전과 SHA-256을 확인한다. 기존 로그인과 대화 기록은 자동 복사하지 않는다. [기기 인증](https://developers.openai.com/codex/auth/)에 쓰는 일회용 코드와 로그인 파일은 공유하지 않는다. 새 소스는 `/workspace/g1-source`에서 볼 수 있다. 모터 온도·배터리 경보, 기체 지지와 물리 조종기를 현장에서 확인하기 전에는 실기 텔레옵을 시작하지 않는다. [실기체 운용 절차](../../docs/real/README.md)

## 3. 운영 이름 전환

새 컨테이너가 검증된 뒤 기존 세션의 작업을 저장하고 두 컨테이너의 텔레옵·카메라·기록을 모두 종료한다. 원본에서 이관 이후 추가 기록이 생겼다면 먼저 보존한다. 보관용 이름이 이미 사용 중이면 비어 있는 다른 보관용 이름을 선택한다. 원본 중지 시 그 안에서 열린 Codex와 셸도 종료된다. 아래 명령은 이전 컨테이너를 정지 상태로 보관한다.

**G1 호스트 SSH 셸**

```bash
docker exec jsj-g1-gpu codex login status && \
docker exec jsj-g1-gpu g1-stair --check --backend cuda && \
docker exec jsj-g1-gpu python3 -B /opt/g1-stair/docker/gpu/verify-runs.py --expect "$(docker exec jsj-g1-tools python3 -B /workspace/g1-dev-ac4da5b/docker/gpu/verify-runs.py)" && \
docker rename jsj-g1-tools jsj-g1-tools-saved && \
docker rename jsj-g1-gpu jsj-g1-tools && \
docker stop jsj-g1-tools-saved && \
docker inspect jsj-g1-tools --format '{{.Config.Image}} {{.HostConfig.Runtime}} {{.State.Status}}' && \
docker exec -it jsj-g1-tools bash
```

두 번째 이름 변경에서 멈추면 원본은 `jsj-g1-tools-saved`로 계속 실행된다. 두 이름을 확인한 다음 필요하면 원본 이름만 되돌린다. 전환이 성공하면 `g1-jsj:gpu nvidia running`이 표시된다. 이전 컨테이너가 정지한 상태에서 2절의 로그인 상태와 장치 점검을 다시 통과하고, 실기 운용 절차에 따라 기존 8번 평지 보행과 필요한 파일까지 확인한 후에만 이전 컨테이너를 정리한다. 복구가 필요하면 새 컨테이너의 작업을 먼저 저장한 뒤 다음 순서로 이름을 되돌린다.

**G1 호스트 SSH 셸 · 복구 시에만**

```bash
docker stop jsj-g1-tools && docker rename jsj-g1-tools jsj-g1-gpu && docker rename jsj-g1-tools-saved jsj-g1-tools && docker start jsj-g1-tools
```

## 실행 장치와 점검 범위

| 기능 | 처리 위치 |
|---|---|
| 8번 평지 보행, SDK, 모니터 | PC2 CPU에서 기존 고수준 SDK 경로를 유지한다. 기체 내장 보행기의 내부 연산 장치는 여기서 지정하지 않는다. |
| 카메라 | [D435i의 D4](https://dev.realsenseai.com/docs/depth-post-processing-for-intel-realsense-depth-camera-d400-series/)가 원시 깊이를 계산한다. [Unitree TeleImager](https://github.com/unitreerobotics/teleimager/blob/main/src/teleimager/server.py#L1372-L1386)처럼 Z16과 센서의 깊이 단위를 사용한다. PC2에서 RGB 발행용 YUYV → BGR8 변환은 CUDA, USB 수신·ROS 발행은 CPU다. |
| 계단 거리 측정 | `g1 stairs live`와 `measure`에서 RealSense SDK가 계산한 광선에 깊이와 실측 보정을 적용하는 XYZ 변환은 CUDA다. 기존 평면 검출과 치수 판정은 CPU다. |
| B0 | 18×32 깊이 단위 변환·필터·정규화는 CUDA, 인코더·행동 정책·F200 피드백은 Jetson ONNX Runtime GPU 1.16.0이다. 각 그래프에서 주요 연산이 CUDA에 배치됐는지 예열 프로필을 읽고 CPU 기준값과 비교한다. 텐서 준비, 일부 ONNX 연산, 입력 기한·가상 토크·CRC 검사는 CPU에서 수행한다. GPU 연산이 확인되지 않으면 진단을 중단한다. |

[HALO의 G1 배포 사례](https://github.com/apple-aiml-research/ml-halo/blob/main/tracker/deploy_cpp/docs/depth.md)에서는 IR 두 장으로 깊이를 추정하는 TensorRT 경로와 D435i 자체 깊이를 구분한다. 여기서는 기존 B0 모델과 카메라의 Z16 입력을 유지한다. 별도 CPU 비교에는 `g1-stair --check --backend cpu`, `g1 camera start --color-backend cpu`를 쓴다. 카메라 발행기, 텔레옵 USB 기록, `g1-stair --live`는 같은 카메라를 직접 열므로 하나씩 실행한다.

## 2026-12-29 PC2에서 확인한 범위

- 기존 컨테이너에서 텔레옵 132개, 카메라 32개, 기하 계산 34개, 하드웨어 진단 15개 테스트를 통과했다. `--dry-run`에서 8번 요청과 `s` 잠금, 이동 입력 차단 및 평지 입력 복귀를 검증했다. 실물 전환 명령은 전송하지 않았다.
- D435i 깊이 단독 640×480 Z16에서 59.91 fps를 확인했다. CPU 변환으로 컬러·깊이 각 30장 이상과 ROS 루프백 수신을 확인했다. 외부 RViz 전송은 확인하지 않았다.
- FSM 1 기록 117쌍을 사용한 CPU 재생에서 추론 97회, 첫 목표각 차이 최대 약 127.5°, 가상 토크 최대 1.27배가 관찰됐다. 501 시작 자세를 검증한 결과로 쓸 수 없다. CPU 실시간 입력 시험 한 회에서는 400주기 중 123회가 5 ms를 넘었고 다른 시험에서는 20 ms 지연 차단도 있었다.

### 통합 NVIDIA 컨테이너 실측

PC2 호스트에서 [dev e26d3c8](https://github.com/tokengeoji/g1-edu-loco/commit/e26d3c860876a08e46ef3b44c8739a824baa3e2e)로 빌드한 이미지가 `--runtime=nvidia`로 시작됐다. 빌드에서 위 213개 테스트를 다시 통과했다. 다음은 운영자가 제공한 호스트 실행 결과다.

| 항목 | 확인 결과 |
|---|---|
| 데이터 이관 | 모델을 포함한 기록 2,207개 파일과 이전 소스 99개, 네이티브 백업 40개를 복사했다. 세 트리의 SHA-256이 각각 원본과 일치했다. |
| D435i | 640×480 실시간 USB에서 CUDA 색 변환 후 유효한 BGR8 33장과 깊이 30장을 받았다. 프레임 개수로 FPS를 판정하지 않았다. |
| CUDA 기준값 | YUYV 기준색 및 검정 영상 검사 통과. 합성 깊이·보정값을 사용한 Z16 → XYZ 검사에서 CPU 대비 최대 오차 0 m. 실제 공간의 거리 정확도는 별도로 측정해야 한다. |
| B0 | 깊이 전처리, 인코더, 행동 정책, F200 피드백에서 CUDA 실행을 확인했다. 29축 대응과 비활성 35개 메시지 슬롯의 CRC 검사를 통과했다. |
| 텔레옵 | `eth0`, DDS 0에서 읽기 전용 조회가 성공했다. 응답은 FSM 1(댐핑)이었다. 새 컨테이너의 실제 FSM 501 평지 보행 및 계단 전환은 시험하지 않았다. |
| Codex | CLI 0.180.0 실행을 확인했다. 빌드 시 기본 홈에 생긴 임시 디렉터리 정리 경고가 있었다. [Codex의 정리 코드](https://github.com/openai/codex/blob/rust-v0.180.0/codex-rs/arg0/src/lib.rs#L392-L418)는 이 경고 후에도 실행을 계속한다. 이후 빌드에서는 임시 홈에서만 버전을 검사한다. |

#### 같은 정지 기록으로 B0 재생

FSM 1에서 얻은 동일한 117쌍에 `--prior load`를 적용했다. 기존 컨테이너의 CPU(ONNX Runtime 1.17.3)와 새 컨테이너의 CUDA(1.16.0)에서 각각 97회 정책 출력을 계산했다. 각각 한 번 재생한 결과이며, 추론 시간에는 카메라 수신, 깊이 전처리, 제어기 전체 지연이 포함되지 않는다. 서로 다른 런타임과 환경이므로 장치 자체의 성능 비교로 일반화하지 않는다.

| 재생 환경 | 추론 p95 | 추론 p99 | 최대 | 모터 전송 |
|---|---:|---:|---:|---:|
| 기존 CPU | 1.29 ms | 1.41 ms | 2.34 ms | 0 |
| 새 CUDA | 5.72 ms | 7.07 ms | 7.08 ms | 0 |

두 재생 모두 오른쪽 어깨 롤에서 첫 목표각 차이가 약 127.5°이고 가상 요구 토크 최대치는 상한의 1.27배였다. 토크 상한 초과 41회, 목표 변화량 한계 초과 3회가 관찰됐다. 이 기록은 내장 보행 제어권 이양, 양발 지지, 실제 모터 토크 또는 501의 시작 자세를 검증하지 않는다. GPU 실시간 입력 지연과 기체 구동은 미검증 상태다.
