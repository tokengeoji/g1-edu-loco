<!-- Author: Codex (IIC) -->
# G1-EDU 계단 공개 기준 정책 · MuJoCo 연구용

이 ZIP에는 Hiking in the Wild 저자 공개 Stair ONNX와 환경 설정 원본, 그 평균 정책을 다시 내보낸 단일 ONNX, 연구실 MuJoCo의 29축 명령·제어 계약이 있다. 학습 업데이트는 0회다. 상승·하강별 최적 모델 선발은 후속 과제다. 사용 범위는 SIM 추론이다. [공개 모델 출처](https://project-instinct.github.io/hiking-in-the-wild/) · [연구실 로더와 PD 제어](https://github.com/tokengeoji/g1-edu-loco/blob/d780f75/simulation/policy/rollout.py)

현재 센서 기준은 MuJoCo 3.2.3의 각 광선별 최근접 교차와 양안 가림으로 생성한 깊이 이력이다. 보관된 이전 배치 광선 기록과 현재 센서 버전 모두에 모델 수치 검산을 수행했다. 현재 완주율은 교정한 광선 계산의 짝지은 실험에서 확인한다. [광선 교정·보행 비교](https://github.com/tokengeoji/g1-edu-loco/tree/jsj/docs/experiments/2026-12-10-stair-descent/optics-comparison)

| 파일 | 사용 방법 |
|---|---|
| `exported/0-depth_encoder.onnx`, `exported/actor.onnx`, `params/env.yaml` | 공개 원본의 폴더 구조와 SHA-256을 보존했다. 연구실 `StairPolicy`에 ZIP을 푼 디렉터리를 전달하면 이 경로를 읽는다. |
| `stair_mean.onnx` | float32의 `body_history[B,768]`, `depth_history[B,8,18,32]`를 입력하면 `raw_action[B,29]`가 나온다. 깊이 이력은 오래된 프레임부터 각각 거리 포화·crop·blur·정규화가 적용된 정책 입력이다. 신체 이력은 관측 항목별로 8개 시점을 배열한다. |
| `sim-control.json` | 출력 29개의 관절 이름·부호·기본각·스케일·게인·각도·속도·토크 제약. 기존 실행기의 20 ms 목표 제한, PD, 매 2 ms 속도 방향별 토크 제한·실제 상태 검사까지 함께 적용한다. |
| `sha256.json` | 위 파일들의 SHA-256. ZIP과 검증에 쓴 실행별 최대 오차는 저장소의 export 영수증과 CSV에 있다. |

다음은 압축을 푼 위치에서 수행하는 **개발 PC의 오프라인 SIM 추론 검산**이다. 저장된 실제 시뮬레이션의 `policy_steps.npz`를 환경 변수 `G1_TRACE`에 지정한다.

```python
import os
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("stair_mean.onnx", providers=["CPUExecutionProvider"])
with np.load(os.environ["G1_TRACE"]) as trace:
    inputs = {"body_history": trace["body_history"][:1], "depth_history": trace["encoder_input"][:1]}
    raw_action, = session.run(["raw_action"], inputs)
    np.testing.assert_allclose(raw_action, trace["action"][:1], rtol=0, atol=1e-5)
```

원시 출력은 단위 없는 관절 위치 행동이다. 각 축의 명령값으로 변환하고 기존 SIM 제어기에서 하드웨어 제한을 적용한다. 별도 학습 가중치·최적화기·실기체 운용 검증은 이 릴리스의 범위 밖이다. 실제 가중치의 후속 학습·재배포 조건은 기존 감사에서 미확인으로 남아 있어 이 번들은 로컬 연구 자료로 보존했다. [모델 감사](https://github.com/tokengeoji/g1-edu-loco/blob/d780f75/docs/experiments/2026-12-09-hiking-reproduction/model-audit.md)
