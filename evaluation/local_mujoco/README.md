# G1 로컬 계단 정책 비교 · Isaac Sim과 MuJoCo

## [12월 24일 · 18 cm 계단 학습 명령 재현과 속도별 비교](results/2026-12-24-eng5-speed/README.md)

0.30~0.60 m/s에서 속도별로 같은 출발점 100개씩을 비교했다. 무경고 완주는 상행 U296 0.60 m/s에서 74회, 하행 U325 0.50 m/s에서 82회로 가장 많았다. [그래프 포함 PDF](results/2026-12-24-eng5-speed/report.pdf) · [속도별 집계](results/2026-12-24-eng5-speed/speed-summary.csv) · [관절별 집계](results/2026-12-24-eng5-speed/joint-limits.csv)

## [12월 24일 · 18 cm 10단 고정 정책 평가](results/2026-12-24-eng5-18cm/README.md)

GPU 0 U324·325와 GPU 1 U295·296을 6개 조건에서 평가했다. 1,200회 중 372회가 완주했고, 34회는 관절 한계를 지켰다. [29개 관절별 초과 집계](results/2026-12-24-eng5-18cm/joint-limits.csv)

## [12월 19~21일 · 계단 검증 기록과 집계표](results/2026-12-21-verification/README.md)

[16·18 cm 10단, Depth 30·60 Hz](results/2026-12-21-verification/depth.md) · [16 cm 모델 4종과 속도 한계 정정](results/2026-12-21-verification/eng5.md) · [엔진별 차이와 19종 체크포인트](results/2026-12-21-verification/sim-to-sim.md)

## [11번 · 12월 17~19일 후속 평가 및 배포 판정](./results/2026-12-19-gate/README.md)

GPU 1 Mix U75는 랜덤 상행 38/45, 하행 6/18을 완주했습니다. Rand-Brake U25와 U50은 하행을 각각 12/18 완주했으나 세 후보 모두 배포 기준에 미달했습니다. 핵심 회귀의 경계 상행은 20×28 cm입니다. [영상 내장 보고서 6개와 CSV](https://github.com/tokengeoji/g1-edu-loco/releases/tag/g1-stairs-2026-12-19-gate)

[10번 환경 명세 · GPU 0과 신규 GPU 1, 로컬 8개 시나리오, Unitree 원문 대조](../../docs/g1-stair-environments-2026-12-17.md)

**2026-12-17 20:20 KST** · 아래 09번 표의 GPU 1 U100·U200은 전환 전 Stage 1 기록입니다. GPU 0 U225와 신규 GPU 1 U25의 [서버 평가 집계](../../docs/experiments/2026-12-17-stair-training/server-evaluations.csv)는 아래 로컬 8개 환경 평가와 별도로 관리합니다.

## [G1 계단 정책 4자 비교 · Unitree 공식 기준과 관절 안전](./results/2026-12-17-unitree-official/README.md)

[4자 비교 HTML 다운로드](https://github.com/tokengeoji/g1-edu-loco/releases/download/g1-stairs-2026-12-17-u200/g1-mujoco-unitree-official-40.html) · [40회 전체 CSV](./results/2026-12-17-unitree-official/episodes.csv) · [정책별 요약](./results/2026-12-17-unitree-official/summary.csv) · [발목 피치 종료 14건 추적](./results/2026-12-17-unitree-official/aligned_ankle_pitch_14.csv)

**Unitree 공식 종료 기준을 적용한 로컬 MuJoCo에서 27/40회(67.5%) 완주했습니다.** GPU 0 U100이 7/8회(87.5%)로 가장 높았습니다. 로컬 Isaac도 총 27회 완주했지만, 10개 조합에서 결과가 달랐습니다. MuJoCo에서만 완주한 경우와 Isaac에서만 완주한 경우가 각각 5건입니다.

| 정책 | strict (참고) | Isaac 통일 (참고) | Unitree 공식 기준 | 로컬 Isaac |
| --- | --- | --- | --- | --- |
| public_stair | 0/8 (0.0%) | 1/8 (12.5%) | **4/8 (50.0%)** | 1/8 (12.5%) |
| GPU 0 U100 | 3/8 (37.5%) | 6/8 (75.0%) | **7/8 (87.5%)** | 7/8 (87.5%) |
| GPU 0 U200 | 2/8 (25.0%) | 4/8 (50.0%) | **5/8 (62.5%)** | 7/8 (87.5%) |
| GPU 1 U100 | 3/8 (37.5%) | 5/8 (62.5%) | **6/8 (75.0%)** | 6/8 (75.0%) |
| GPU 1 U200 | 2/8 (25.0%) | 5/8 (62.5%) | **5/8 (62.5%)** | 6/8 (75.0%) |
| 전체 | 10/40 (25.0%) | 21/40 (52.5%) | **27/40 (67.5%)** | 27/40 (67.5%) |

**완주 27건 중 9건에 관절 경고가 있었습니다.** 5건은 Isaac 통일 기준에서 종료될 조건을 충족했고, 다른 4건은 무릎이 0° 미만으로 내려갔습니다. GPU 0 U100의 오른쪽 발목 피치는 하한을 최대 9.25° 초과했습니다. 무릎 0° 미만 진입은 전체 10/40건이고 최저각은 GPU 1 U200의 −7.06°였습니다.

---

## 기존 aligned 기준(참고/보존)

### [MuJoCo 통일 기준 상세 비교표 · 5개 정책 × 8개 환경](./results/2026-12-17-aligned/README.md)

**완주율 25.0%(10/40) → 52.5%(21/40)** · GPU 0 U100이 6/8로 1위입니다. 새 관절 한계 종료 15건 중 14건은 발목 피치에서 발생했습니다.

[통일 기준 상세 비교표 HTML 다운로드](https://github.com/tokengeoji/g1-edu-loco/releases/download/g1-stairs-2026-12-17-u200/g1-mujoco-aligned-40.html) · [40회 상세 CSV](./results/2026-12-17-aligned/episodes.csv) · [체크포인트 요약](./results/2026-12-17-aligned/summary.csv) · [U200 기존 실패 12건 추적](./results/2026-12-17-aligned/u200_previous_12.csv)

## 기존 strict 기준(참고/보존)

아래의 이전 영상과 실행 절차는 MuJoCo 1틱 종료 기준입니다.

**2026-12-17** · [U100 → U200 비교표와 재실행 방법](./results/2026-12-17-u200/README.md) · [표와 영상 ZIP](https://github.com/tokengeoji/g1-edu-loco/releases/download/g1-stairs-2026-12-17-u200/g1-u200-comparison.zip) · [변화 요약 CSV](results/2026-12-17-u200/update_summary.csv)

**2026-12-16** · [U100 두 모델과 공개 정책의 8환경 결과](./results/2026-12-16-u100/README.md) · [HTML 다운로드](https://github.com/tokengeoji/g1-edu-loco/releases/download/g1-stairs-2026-12-16-u100/isaac_gallery_standalone.html) · [CSV](results/2026-12-16-u100/isaac_vs_mujoco.csv)

비교 자료만 보려면 HTML 한 파일을 내려받아 브라우저에서 여세요. 평가용 소프트웨어 설치 없이 세 모델의 보행을 나란히 볼 수 있습니다. 이 문서 아래 기존 37개 환경 평가와 이번 8개 환경 기록은 별도로 관리합니다.

## U100의 8개 환경 다시 평가하기

아래 명령은 **로컬 Linux 시뮬레이션 PC 호스트**의 저장소 루트에서 시작합니다. 평가 폴더는 `evaluation/local_mujoco`입니다. 실행 시 생성되는 `results/` 작업 파일과 이번 날짜별 기록을 구분하세요.

1. NVIDIA GPU, Docker와 NVIDIA Container Toolkit, MuJoCo 3.2.3 및 G1 XML을 갖춘 기존 `jsj-g1-mujoco-official` 컨테이너가 필요합니다. [Sim 실행 환경](../../docs/sim/README.md#sim-versions)을 참조하세요.
2. 호스트에서 Python 3.10, NumPy, MuJoCo 3.2.3의 EGL 렌더링, Pillow, Noto Sans CJK, DejaVu Sans Mono, H.264 인코딩을 지원하는 ffmpeg가 필요합니다. 변환에는 PyTorch 2.4.1, ONNX 1.17.0, ONNX Runtime 1.19.2를 사용했습니다.
3. 직접 확보한 업데이트 100 체크포인트를 평가 폴더 속 `checkpoints/gpu0_u100.pt`와 `checkpoints/gpu1_u100.pt`에 놓으세요. [해시와 검증 결과](results/2026-12-16-u100/model_checks.json)를 대조하세요. 모델 가중치, 원본 체크포인트와 시뮬레이션 로그는 배포하지 않습니다.
4. 초기 설치에는 여유 공간 25 GB 이상과 로컬 X11 연결을 확인하세요. `setup_isaac_local.sh`는 NVIDIA 이미지 이용 약관에 동의한 환경을 전제로 하며 `xhost +local:docker`를 적용합니다. G1 USD와 학습 저장소를 준비하고 학습 저장소의 `prepare.sh`를 컨테이너에서 실행합니다.

**시뮬레이션 PC 호스트에서 실행**

```bash
cd evaluation/local_mujoco
python3 simulation/policy/prepare.py --dest models/public_stair
python3 export_pt_to_onnx.py
python3 render_compare_grid.py
python3 audit_sim_to_sim.py
./setup_isaac_local.sh
./run_isaac_live.sh --batch
```

MuJoCo 단계에서 에피소드별 장면과 물리 기록을 생성합니다. 접촉 분석을 마친 후 Isaac 배치를 실행하면 24행 비교표와 양쪽 영상 16개가 포함된 `results/isaac_gallery_standalone.html`을 생성합니다. 정지한 Isaac 컨테이너는 배치 실행 시 자동으로 시작됩니다. 준비된 환경에서 Isaac 평가만 갱신하려면 마지막 명령을 실행하세요.

기본 배치는 화면을 띄우지 않고 NVIDIA Warp 양안 깊이를 사용합니다. RTX 호환 드라이버에서만 `--depth rtx`를 선택하세요. 8개 환경은 한 장면에 배치되며 CSV의 시드는 원래 평가 매트릭스의 값입니다. Isaac은 공통 초기화 시드 1001을 사용하고 도메인 랜덤화, 관측 잡음, 모터 지연은 끕니다. 지연 조건에서만 30 Hz 카메라의 직전 노출을 전달합니다.

**시뮬레이션 PC 호스트에서 확인**

```bash
docker exec jsj-g1-isaaclab-local bash -c 'cat /isaac-sim/VERSION; echo; cat /workspace/isaaclab/VERSION; git -C /workspace/g1-edu-loco rev-parse HEAD'
python3 tests/verify_isaac.py
python3 tests/verify_isaac_gallery.py
```

---

# G1 로컬 MuJoCo 계단 RL 정책 비교 평가 환경 (`evaluation/local_mujoco`)

로컬 개발 PC의 기존 MuJoCo 컨테이너(`jsj-g1-mujoco-official`)와 기존 파이프라인(`rollout.py`, `episode_trace.py`, `check_episode.py`, `check_continuous.py`, PPO94의 `run_mujoco.py` · `render_replay.py`)을 재사용·일반화해 여러 G1 계단 RL ONNX 정책(`ppo50`, `gpu0_best`, `gpu1_latest` 등)을 동일 물리 조건으로 비교 평가합니다. (로컬 작업 복사본 경로: `~/g1-local-eval/`)

## 1. 공통 고정 평가 조건

- **시뮬레이터 / 물리**: MuJoCo 3.2.3, 물리·PD 500 Hz (`dt = 0.002 s`), 정책 추론 50 Hz (Deterministic ONNX mean, CPU 1-thread), 기하 스테레오 깊이 30 Hz
- **로봇 모델**: `/opt/unitree_mujoco/unitree_robots/g1/g1_29dof.xml` (SHA-256 고정 검증) + 기존 G1 EDU 29관절 위치·속도·토크 한계 검사 유지
- **코스 기본값**: 계단 폭 1.30 m, 기본 진입 거리 0.85 m, 초기 정지 지령 1.0 s, 전진 지령 0.50 m/s, LiDAR·외부 보조·중간 초기화 미사용
- **제한 시간**: 4단 상·하행 12초, 연속 4+4단(8단) 24초

## 2. 평가 매트릭스 (`eval_matrix.json`, 총 37에피소드 · 고정 시드)

| 패널 | 개수 | 구성 |
|---|---:|---|
| **A (실전 타깃)** | 10 | 17×33 cm, 4단 상·하행 × 5진입 (`center`, `y +10cm`, `y -10cm`, `yaw +8°`, `yaw -8°`) |
| **B (GPU 1 지형)** | 9 | `14×30`, `19×29`, `24×28` cm × 상행 4단 · 하행 4단 · 연속 4+4단(8단) |
| **C-1 (미학습 치수)** | 6 | `16×31`, `18×27`, `20×32` cm × 상행 4단 · 하행 4단 |
| **C-2 (17×33 단일 교란)** | 12 | `저마찰 0.5` (`priority=1`), `진입 +15cm (1.00 m)`, `진입 -15cm (0.70 m)`, `yaw +10°`, `yaw -10°`, `30 Hz 깊이 1프레임 지연` × 상·하행 (에피소드당 변수 1개만 변경) |

## 3. 모델 배치 규칙 (`models/`)

각 모델 디렉터리(`models/ppo50`, `models/gpu0_best`, `models/gpu1_latest` 등)에 아래 중 한 형식으로 ONNX 파일을 넣습니다.

1. 평탄 구조: `encoder.onnx` (또는 `0-depth_encoder.onnx`) + `actor.onnx` (선택: `env.yaml`, `export.json`)
2. 배포 구조: `exported/0-depth_encoder.onnx` (또는 `exported/encoder.onnx`) + `exported/actor.onnx` (+ 선택: `params/env.yaml`)

- `params/env.yaml`이 모델 폴더에 없으면 검증된 기본 설정(`/workspace/simulation/vendor/hiking_stair/params/env.yaml`)을 상속합니다.
- 실행 시 각 ONNX 파일의 SHA-256과 입력·출력 텐서 차원(`encoder: [1,8,18,32] -> [1,128]`, `actor: [1,896] -> [1,29]`, `float32`)을 검사하고 `results/<model>/model_info.json`과 `compare_report.csv`에 기록합니다.

## 4. 실행 명령

### 전체 37에피소드 3개 정책 비교 (예시)

```bash
cd evaluation/local_mujoco   # 또는 cd ~/g1-local-eval
python3 run_compare.py \
  --models ppo50=./models/ppo50 gpu0=./models/gpu0_best gpu1=./models/gpu1_latest \
  --render-panel A --render-failures --workers 4
```

(`python`이 conda/시스템 Python으로 연결되어 있어도 동일하게 동작합니다.)

### 기록된 물리 상태로만 나중에 영상 추가 렌더링 (재시뮬레이션 없음)

```bash
cd evaluation/local_mujoco   # 또는 cd ~/g1-local-eval
python3 run_compare.py \
  --models ppo50=./models/ppo50 gpu0=./models/gpu0_best gpu1=./models/gpu1_latest \
  --render-panel A B --render-failures --render-only
```

### 검증 스크립트 실행

```bash
python3 tests/verify_eval.py
```

## 5. 출력 파일 및 7개 공통 물리 지표

- `results/<model>/summary.csv`: 에피소드별 7개 지표 및 진단 정보
- `results/compare_report.csv`: 패널별(`A`, `B`, `C-1`, `C-2`, `ALL`) 모델 통합 비교표
- `results/<model>/episodes/<episode_id>/`: `manifest.json`, `terrain.json`, `result.json`, `checks.json`, `metrics.json`, `physics_steps.npz`, `policy_steps.npz`, `commands.npz`, `depth_frames.npz`, `replay.npz`, `scene.mjb`, (렌더링 시 `replay.mp4`, `preview.jpg`, `video.json`)

| 지표 | 정의 |
|---|---|
| `completion` | 예정 단수(4/4 또는 8/8) 순서 통과 + 도착 평지 정지 조건(몸통 3D 속도 ≤0.1 m/s, `up_z` >0.8, 양발 각각 체중 ≥10%, 정지 지령 0 m/s)을 500 Hz 연속 500틱(1초) 충족 + 하드웨어 한계 위반 0건 (`0`/`1`) |
| `pass_rate` | 순서대로 통과한 단수 / 예정 단수 |
| `edge_violation_rate` | 유효 디딤판 지지발 샘플(체중 ≥10%) 중 4-구 발바닥 풋프린트가 15 mm 마진을 침범한 비율 (지지 샘플 0이면 `NA`) |
| `mean_feet_slide` | 유효 상면 접촉 지지발의 하중 가중 수평 미끄러짐 속도 평균 m/s (접촉 0이면 `NA`) |
| `mean_action_rate` | 연속 정책 행동 차이 제곱합 평균 `mean(sum((a_t - a_{t-1})^2))` (행동 <2개이면 `NA`) |
| `peak_torque_ratio` | 전체 관절·수락 물리 스텝 중 `|적용 토크| / URDF 토크 한계` 최댓값 |
| `termination_reason` | `complete` / `fall` / `course_exit` / `hardware_limit` / `deadline` / `runtime_error` |
