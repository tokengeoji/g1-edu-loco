<!-- Author: Codex (IIC) -->
# 시뮬레이션 기록의 단위와 재현 방법

원자료 루트는 개발 PC의 `/home/jsj/g1-hiking-verification/runs/matrix-1209`다. 예를 들어 M0의 15 cm 중앙 조건 첫 회는 `M0/M0-stairs15-v050-r1/`에 있다. 접두사가 같은 이름을 실행 ID로 사용한다. 컨테이너 안에서는 루트가 `/tmp/hiking/runs/matrix-1209`였다. 동일한 파일을 단계별로 압축한 사본은 개발 PC의 `runs/matrix-1209-archives`에 두었다. 압축 폴더에 있는 M3는 이미 실행한 M0 기록을 참조한다. [파일별 SHA-256·바이트 수](raw-files.csv.gz) · [단계별 압축파일·크기·해시](raw-archives.csv) · [실행 행렬](preregistration.md)

| 파일 | 시간과 배열을 읽는 방법 |
|---|---|
| manifest.json, terrain.json | 모델·실행 코드 SHA-256, 코드 커밋, 실행 인자, 장치와 라이브러리 버전, 초기 qpos/qvel·seed, 지형의 world geom·마찰, 센서 장착과 제어 주기. seed에서 뽑은 y는 실행기에 명시적 수치로 전달했다. `opened_utc`는 벽시계이고 이하 배열의 초 단위 시각은 SIM clock이다. |
| depth_frames.npz | 실제 노출 때마다 frame_id, exposure_s, raw_axial_m [36,64] m, invalid_mask, processed [18,32], 왼눈 origin_xyz_m 및 축 회전 행렬. 정책 격자의 초점거리는 fx=64/(2 tan(HFOV/2)), fy=36/(2 tan(VFOV/2)), 주점은 픽셀 중심 좌표 (31.5,17.5)이다. 각 눈의 실제 VGA 시야 검사를 따로 적용한다. visible_geom_id는 각 유효 픽셀의 평가용 SIM 교점이다. |
| policy_steps.npz | 50 Hz 추론 ID와 시각에 96개 raw_body, normalized_body, 768개 body_history, 프레임 8개의 ID·노출 시각·나이, 실제 encoder_input [8,18,32], embedding [128], actor_input [896], previous_action·action [29]가 연결된다. raw_body의 q는 기본 자세 대비 rad이고, dq는 rad/s이다. 두 값은 저자 torso-root 부호로 변환된 값이다. |
| commands.npz | 추론마다 vx/vy/yaw 지령, raw_policy_target_rad와 mapped_target_rad, 각도 제한 후 및 변화율 제한 후 목표각, 직전 목표 및 두 clip mask. joint_names는 Actor 순서, signs는 Unitree 로컬축과의 변환, 기본자세·배율·Kp/Kd·적용 한계를 같은 파일에 담았다. |
| physics_steps.npz, contacts.csv, rejected_step.json | 추론 ID로 2 ms 후보와 연결한다. q/dq와 토크의 단위는 rad, rad/s, N·m. accepted가 참인 행만 궤적에 포함한다. 접촉력은 적분을 계산한 시작 자세에서 나온 값, 몸통·발 자세와 여유 높이는 적분 후 값이다. 폐기한 후보는 시각과 초과한 모든 축을 기록한다. [필드 설명과 지지·미끄러짐 proxy](physics-data.md) |
| state/samples.jsonl, trajectory.csv, result.json | 기존 10 Hz 관절 표본, 제어 주기별 마지막 수락 자세, 최종 판정·첫 접촉·종료 사유. 새 기록은 동일 실행 ID에 함께 저장된다. `trace_status`는 로그 검사 결과, `outcome`은 보행 판정이다. 실행 및 스키마 검사 반환 코드는 단계별 `_records/<id>.log`의 명령 출력과 같은 이름 JSON으로 확인한다. |

**기록 동등성.** 5 cm 상단 도달과 15 cm 무릎 속도 거부에서 기록 on/off를 각각 새로 실행했다. 벽시계 시작시각·기록 상태 필드를 제외한 결과, 궤적 CSV, 관절 표본, 접근·마지막 깊이 NPZ가 같았다. 0추론/0스텝과 첫 후보 거부 시에도 별도 회귀시험에서 빈 행렬의 모양과 폐기 상태를 확인했다. 합성 실패를 보행 시험 분모에 넣지 않았다. 파일이 없거나 재계산이 실패하면 실행기가 INVALID로 보존한다. [동등성 비교와 공통 해시](recording-parity.json) · [검증 함수](../../../simulation/policy/check_episode.py) · [회귀시험](../../../simulation/policy/test_episode_trace.py)

**SIM 컨테이너 내부.** 기존 연구실 환경의 실제 `g1 stairs run`과 동일한 실행기다. CLI는 새 출력 폴더를 요구한다. 아래 코드에서 RUN_ROOT는 아직 사용하지 않은 상위 경로, G1_SOURCE_COMMIT은 검증에 쓰는 checkout의 SHA로 설정한다. 모델과 URDF·XML은 기존 설치 절차와 같다. 행렬 실행에는 네트워크가 필요하지 않다. [설치 및 기본 명령](../../sim/README.md#stairs)

```bash
python simulation/policy/prepare.py
g1 stairs run --help
g1-sim limits --terrain stairs
python -m unittest simulation.policy.test_rollout simulation.policy.test_episode_trace simulation.mujoco.test_g1_model_check simulation.mujoco.test_g1_hardware
g1 stairs run --step-height 0.15 --steps 4 --approach-m 0.85 --step-depth 0.35 --speed 0.50 \
  --full-trace --source-commit "$G1_SOURCE_COMMIT" --output "$RUN_ROOT/verification-15cm"
python simulation/policy/check_episode.py "$RUN_ROOT/verification-15cm"
python simulation/policy/reproduction_matrix.py --plan
python simulation/policy/reproduction_matrix.py --stage all --output "$RUN_ROOT/matrix" --source-commit "$G1_SOURCE_COMMIT" --workers 8
```

이 작업에서는 기존 연구실 이미지 `g1-jsj:unitree-rl-mujoco` (sha256:cb4decd603231f252a0c325b4408cd879fc264bfe007125a4a3398763daf6511)의 별도 `--network none` 컨테이너를 사용했다. 기존 폴더의 추적 소스와 해시 확인된 모델을 컨테이너 레이어에 복사했다. 설치된 Ubuntu 20.04, Python 3.8.10, MuJoCo 3.2.3, ONNX Runtime 1.17.3 CPU, NumPy 1.24.4를 사용했다. 행렬의 실험 코드 커밋은 `8a12a1c888da77665f4ca657b90c8d6d0d8a3a02`다. 스케줄러의 설계 SHA는 사전등록 문서와 각 기록에서 대조할 수 있다. 전체 결과를 내려받은 브랜치에서 위 재현 명령을 실행할 수 있다. [모델 감사](model-audit.md) · [행렬 실행 코드](../../../simulation/policy/reproduction_matrix.py)

**GitHub의 실제 수치 표본.** 두 파일에는 마지막 추론의 원시 영상 8장과 전처리 영상 8장, 전체 768/128/896/29 텐서, 명령 및 마지막 물리 후보가 함께 들어 있다. 5 cm 파일의 `accepted`는 참이고 15 cm 파일은 거짓이다. 전체 원자료 6개 압축 파일을 다시 열어 3,019개 구성 파일의 크기와 SHA-256을 인덱스와 대조했다. [5 cm 표본](samples/M0-05-final.npz) · [15 cm 표본](samples/M0-15-final.npz) · [표본 추출 코드](export_sample.py)

**SIM 컨테이너 내부**, 아래 예시는 액추에이터 이름으로 잘못된 열 선택을 피하고, 첫 위반 후보와 작동 중이던 목표를 같은 시각의 기록으로 읽는다.

```bash
python - <<'PY'
import numpy as np
path = "docs/experiments/2026-12-09-hiking-reproduction/samples/M0-15-final.npz"
with np.load(path, allow_pickle=False) as sample:
    j = list(sample["joint_names"]).index("left_knee_joint")
    print(sample["run_id"], sample["time_s"], sample["time_post_s"], sample["accepted"])
    print(sample["frame_id"], sample["actor_input"].shape, sample["action"][j])
    print(sample["applied_target_rad"][j], sample["dq_post_rad_s"][j])
PY
```

마지막 코드 검토에서는 한도 초과 직후 기록기가 예외를 내는 경우에도 원상복구되도록 `finally`로 복원을 보장했다. 이 경로를 포함한 16개 회귀시험을 통과했다. 수정 후 5 cm와 15 cm를 각각 다시 실행해 기존 A2의 모든 수치 배열, 궤적, 상태 로그가 일치함을 확인했다. 이 두 회귀 실행은 행렬 167회의 분모와 별도다. [재검증 결과](rollback-regression.json)
