<!-- Author: Codex (IIC) -->
# G1 카메라

[기체 소프트웨어](../README.md) · [실측 영상과 깊이 품질](../../docs/camera-check.md) · [센서 기록 형식](../../docs/real/stair-data.md)

머리의 D435i와 기체 전방 컬러 카메라는 시점이 다르다. 전방 영상의 한 픽셀에 D435i 거리를 대응시키려면 두 카메라 사이의 보정값과 촬영 시각이 필요하다.

| 작업 | 코드 | 확인할 값 |
|---|---|---|
| D435i 원본 깊이 수신 | [realsense.py](realsense.py) | SDK가 제공하는 내부 보정값, 깊이 단위, 프레임 번호와 시각 |
| 최신 깊이 공유 | [shared_depth.py](shared_depth.py) · [keepalive.py](keepalive.py) | 스트림 상태와 새 프레임 수신 여부 |
| ROS 영상 변환·기록 | [publish.py](publish.py) · [ros_depth.py](ros_depth.py) | 발행 단위와 영상에 대응하는 `CameraInfo` |
| 기체 전방 영상 수신 | [front_video.py](front_video.py) | 색상 형식과 수신 시각 |
| 시뮬레이션 영상 저장 | [simulated.py](simulated.py) | 시뮬레이션 시각, 깊이 범위와 결측값 |

## 기록을 읽는 순서

[재생 코드](__main__.py)는 `depth/manifest.json`에서 해상도와 깊이 단위를 읽고, `depth/frames.jsonl`의 순서대로 `frames/*.npy`를 확인한다. Z16에서 0은 결측이다. 유효한 픽셀에 `depth_scale_m`을 곱하면 미터 단위 거리가 된다.

[계단 정책의 센서 처리](../g1_teleop/stair_sensors.py)는 B0가 사용하는 18×32개 지점을 선택한다. [계단 치수 분석](../g1stairs/)에는 원본 깊이와 자세 보정 정보가 필요하다. 18×32개 값만 저장한 시도에서는 원본 전체 영상을 복원할 수 없다.

저장된 깊이 기록이 있다면 저장소 루트에서 아래와 같이 검사한다. 경로와 실행 이름은 해당 기록에 맞춘다.

```bash
PYTHONPATH=src python3 -B -m g1_camera replay --runs-dir simulation/runs --run stairs-001
```
