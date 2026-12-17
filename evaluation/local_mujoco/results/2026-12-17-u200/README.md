# G1 계단 정책 U200 재평가 · 2026-12-17

**Isaac Sim에서 GPU 0은 7/8, GPU 1은 6/8로 U100의 완주 수를 유지했습니다. MuJoCo에서는 두 모델 모두 3/8에서 2/8로 줄었습니다.** 두 엔진에서 공통으로 완주한 코스 수도 GPU 0이 3개에서 2개로, GPU 1이 3개에서 1개로 줄었습니다.

[비교표와 영상 묶음 다운로드](https://github.com/tokengeoji/g1-edu-loco/releases/download/g1-stairs-2026-12-17-u200/g1-u200-comparison.zip) · [영상 16개가 담긴 HTML](https://github.com/tokengeoji/g1-edu-loco/releases/download/g1-stairs-2026-12-17-u200/isaac_gallery_standalone.html) · [변화 요약 CSV](https://github.com/tokengeoji/g1-edu-loco/releases/download/g1-stairs-2026-12-17-u200/update_summary.csv) · [U200 상세 CSV](https://github.com/tokengeoji/g1-edu-loco/releases/download/g1-stairs-2026-12-17-u200/isaac_vs_mujoco.csv)

압축을 풀고 `update_comparison.html`을 열면 코스별 변화와 두 엔진의 표를 볼 수 있습니다. **영상 16개 보기**에서 환경과 엔진을 선택하세요. 영상은 왼쪽부터 public_stair, gpu0_u200, gpu1_u200 순서입니다.

## U100에서 U200으로 바뀐 결과

| 엔진 | 모델 | 완주 | 평균 단수 통과율 | 모서리 침범률 (CoP) |
| --- | --- | --- | --- | --- |
| Isaac Sim | public_stair | 1/8 → 1/8 | 68.75% → 68.75% | 6.16% → 6.16% |
| Isaac Sim | GPU 0 | 7/8 → 7/8 | 90.62% → 93.75% | 5.72% → 2.06% |
| Isaac Sim | GPU 1 | 6/8 → 6/8 | 81.25% → 87.50% | 8.02% → 6.34% |
| MuJoCo | public_stair | 0/8 → 0/8 | 57.81% → 57.81% | 1.19% → 1.19% |
| MuJoCo | GPU 0 | 3/8 → 2/8 | 84.38% → 50.00% | 4.77% → 1.98% |
| MuJoCo | GPU 1 | 3/8 → 2/8 | 71.88% → 56.25% | 5.20% → 5.47% |

- **GPU 0**은 Isaac의 24×28 상행에서 U100보다 한 단 더 올라 2단까지 통과했지만 낙상했습니다. MuJoCo에서는 1프레임 지연 상행을 새로 완주했고, 이전에 완주한 17×33 하행과 19×29 상행에서 관절 한계에 걸렸습니다.
- **GPU 1**은 Isaac에서 저마찰 하행을 새로 완주했습니다. 14×30 연속 코스에서는 8단 중 6단까지 통과한 뒤 이탈했습니다. MuJoCo에서는 이 연속 코스를 완주했고, 19×29 상행 완주를 놓쳤습니다.
- **MuJoCo에서 두 U200이 실패한 12건**은 모두 관절각 한계 초과로 종료했습니다. 발목 롤이 10건, 오른쪽 무릎이 2건입니다. GPU 0의 19×29 상행은 1단에서 종료했고 이때 발 지지 표본은 27개였습니다. 조기 종료가 많은 모델은 낮은 침범률만으로 발 디딤이 좋아졌다고 판단하기 어렵습니다.

## U200 환경별 판정

각 칸은 **Isaac Sim / MuJoCo** 순서입니다. 한계는 관절각 한계 초과, 이탈은 코스 이탈을 뜻합니다. 치수는 높이 × 디딤판 깊이(cm)입니다.

| 환경 | public_stair | gpu0_u200 | gpu1_u200 |
| --- | --- | --- | --- |
| A · 17×33 상행 중앙 | 완주 / 한계 | 완주 / 한계 | 완주 / 한계 |
| A · 17×33 하행 중앙 | 이탈 / 한계 | 완주 / 한계 | 완주 / 한계 |
| B · 14×30 상행 | 이탈 / 한계 | 완주 / 완주 | 완주 / 완주 |
| B · 19×29 상행 | 낙상 / 한계 | 완주 / 한계 | 완주 / 한계 |
| B · 24×28 상행 | 낙상 / 한계 | 낙상 / 한계 | 이탈 / 한계 |
| B · 14×30 연속 4+4단 | 낙상 / 한계 | 완주 / 한계 | 이탈 / 완주 |
| C-2 · 17×33 하행 마찰 0.5 | 이탈 / 한계 | 완주 / 한계 | 완주 / 한계 |
| C-2 · 17×33 상행 깊이 1프레임 지연 | 낙상 / 한계 | 완주 / 완주 | 완주 / 한계 |

## 평가 조건과 검증

- 동기화된 최신 체크포인트 두 개 모두 내부 업데이트 번호가 200입니다. GPU 0은 17×33 고정 학습, GPU 1은 14×30 순차 학습입니다. 각 파일의 SHA-256을 원본과 대조했습니다. 최고 성능 기준으로 따로 선별하지 않았습니다.
- 공개 모델을 포함해 엔진마다 3개 정책 × 8개 환경을 각 한 번씩 총 48회 새로 실행했습니다. 비교 기준은 12월 16일 U100 결과입니다. 공개 모델의 8개 비교 행과 Isaac 링크 자세 파일 8개가 이전 기록과 일치했습니다.
- 공통 조건은 물리 500 Hz, 정책 50 Hz, 깊이 30 Hz, 전진 명령 0.5 m/s입니다. 완주하려면 모든 단을 순서대로 통과하고 도착 지점에서 1초 연속 정지해야 합니다. 고정 조건에서 한 번씩 측정한 결과로 실기체 성능과 무작위 환경의 성공 확률은 확인하지 않았습니다.
- 통과율과 모서리 침범률은 각 코스의 비율을 동일 가중치로 평균했습니다. 모서리 판정은 발의 압력중심(CoP)을 50 Hz로 측정하고 디딤판 안쪽 15 mm 경계를 적용합니다. MuJoCo 영상에는 별도 지표인 500 Hz 발바닥 외곽 침범률이 표시됩니다.
- Isaac Sim 5.1.0과 Isaac Lab 2.3.0에서 PhysX 및 30 Hz Warp 양안 깊이를 사용했습니다. 서버 RTX 카메라와 픽셀 단위 동등성은 확인하지 못했습니다. 영상은 PhysX의 링크 자세를 기록한 뒤 MuJoCo 메시로 재생했습니다.
- MuJoCo 3.2.3은 관절 한계를 처음 넘은 스텝에서 종료합니다. Isaac은 관절각이 한계에서 0.05 rad를 초과해 벗어나거나 한계 위반이 150틱 지속될 때, 속도와 토크는 50틱 연속 초과할 때 종료합니다. 접촉 모델과 센서, 종료 기준이 달라 엔진 간 차이를 단일 원인으로 확정하기 어렵습니다.
- 평균 정책 가중치를 엄격하게 로드하고 ONNX opset 17로 변환했습니다. 모델별 무작위 입력 5개에서 PyTorch와 ONNX Runtime 간 최대 절대 오차는 GPU 0이 9.30×10⁻⁶, GPU 1이 8.11×10⁻⁶으로 모두 10⁻⁵ 미만입니다.

[이전 U100 평가](../2026-12-16-u100/README.md) · [MuJoCo 관절별 초과량과 모서리 지표](edge_and_limits.csv) · [가중치 해시와 변환 오차](model_checks.json) · [첨부 파일 SHA-256](SHA256SUMS.txt)

## 동일 조건으로 다시 실행하기

[평가 폴더의 초기 설치 안내](../../README.md)를 따라 두 컨테이너와 공개 모델을 준비합니다. 이 평가에서 사용한 학습 코드 커밋은 `76a7c8fc0b772917400e1333384505e822b8e8e9`입니다. 두 체크포인트는 별도로 준비해야 합니다. 저장소 루트에서 시작하고, `runs/2026-12-17-u200/checkpoints` 아래에 `gpu0_u200.pt`와 `gpu1_u200.pt`가 있어야 합니다. 기존 결과가 있으면 새 실행 폴더를 선택하세요. 호스트 EGL 렌더링용 라이브러리 경로는 `G1_MUJOCO_RENDER_LIB`로 지정할 수 있습니다.

```bash
cd evaluation/local_mujoco
run=runs/2026-12-17-u200
python3 prepare_update_run.py "$run" --update 200
(
  set -e
  cd "$run"
  python3 export_pt_to_onnx.py
  python3 render_compare_grid.py --force-sim
  python3 audit_sim_to_sim.py
  python3 tests/verify_gallery.py
  ./run_isaac_live.sh --batch
)
python3 compare_updates.py \
  --baseline results/2026-12-16-u100/isaac_vs_mujoco.csv \
  --current "$run/results/isaac_vs_mujoco.csv" --out-dir "$run/results"
```

결과는 실행 폴더의 `results/update_comparison.html`에서 확인합니다. U100의 특정 제동 이탈을 검산하는 절차는 U200에 적용하지 않습니다. 접촉, 단수 통과와 관절 한계 판정은 기존 평가 방식을 유지합니다.
