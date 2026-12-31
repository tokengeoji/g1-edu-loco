<!-- Author: Codex (IIC) -->
# 전신 상태 기록과 첫걸음 분석

[상태 기록기](telemetry.py)는 29축 관절과 몸통 IMU의 수신 시각을 보존한다. [보행 요청 기록기](teleop_trace.py)는 속도 요청과 보행 상태 전환을 같은 단조 시계로 기록한다.

| 자료 | 관찰 가능한 값 |
|---|---|
| `state/samples.jsonl` | 관절별 실측각, 각속도, 추정 토크, IMU 자세·각속도·가속도 |
| `state/teleop.jsonl` | 기록기가 관측한 속도·정지 요청과 보행 모드 변화 |
| `state/manifest.json` | 기록 시간, 표본 수, 최대 간격, 누락 및 해석 실패 건수 |
| [온도 기록](../g1_health_monitor/README.md) | 최초 표본과 이후 10초 이상 지난 첫 표본의 온도. 그 사이에는 직전 값과 해당 값의 수신 시각을 유지한다. |

## 한 시도의 자료 찾기

[공통 저장 코드](session.py)는 같은 실행 이름 아래에 기체 상태를 `state/`, [카메라](../g1_camera/) 영상을 `depth/`, [계단 측정값](../g1stairs/)을 `geometry/`로 구분한다. 각 폴더에 완료된 기록의 `manifest.json`이 있다. 시도마다 저장한 항목이 다르므로 [수신 시각과 누락 구간](../../docs/real/stair-data.md)을 먼저 확인한다.

저장소 루트에서 다음 명령으로 표본 수와 처음·마지막 표본을 조회한다. `walk-01`은 `state/samples.jsonl`이 있는 실행의 예시다.

```bash
PYTHONPATH=src python3 -B -m g1_recording inspect --runs-dir simulation/runs --run walk-01
```

## 첫걸음 비교

첫 동적 상태 전환을 기준으로 앞뒤의 몸통 피치와 양다리 실측각을 비교한다. 같은 구간에 속도 요청이 있으면 전진·회전 성분과 지속시간을 함께 본다. 기록기가 관측한 요청 시각은 실제 키 입력이나 발 착지 시각과 다를 수 있다. 요청 기록이 비어 있어도 내장 제어기의 내부 속도를 0으로 간주하지 않는다.

[기존 텔레옵 실측](../../docs/teleop-802-evidence.md) · [계단 정책 인계 기록](../../docs/experiments/2026-12-30-pc2/README.md) · [실험 자료 색인](../../docs/records.md)
