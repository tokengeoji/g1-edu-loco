<!-- Author: Codex (IIC) -->
# PPO 94회차의 MuJoCo 계단 보행 · 2026-12-11

Isaac Lab에서 학습한 학생 정책의 94회차 체크포인트를 동결해 개발 PC의 연구실 MuJoCo에서 새로 세 번 실행했다. 정면 6.5 cm 4단, 디딤면 35 cm, 폭 1.30 m, 접근 거리 85 cm, 중앙 초기 자세를 썼다. 첫 1초의 전진 지령은 0이고 이후 0.50 m/s다. 각 코스의 깊이와 신체 상태를 그 코스에서 매번 새로 측정해 평균 행동을 계산했다. 95회차가 별도로 보관돼 있어 영상과 결과에는 실제 평가한 94회차를 명시했다.

[세 코스 영상 · MP4](PPO94-MuJoCo.mp4) · [시행별 CSV](outcome-audit.csv) · [물리·접촉·종료 근거](outcome-audit.json) · [추론 재검산](action-parity.json)

| 코스 | 단별 교대 지지 | MuJoCo 종료 | 종료 근거 |
|---|---|---|---|
| 상승 | 4/4 | 10.220초, 상단 정지 | 5.860초에 도착 구역에 들어갔다. 기존 50 Hz 판정에서 양발 정지 1.000초. 별도 500 Hz에서 양발 각각 10% 체중, 몸통 3차원 속도 0.10 m/s 이하 등을 함께 만족한 최장 구간은 0.996초. |
| 상단 출발 하강 | 4/4 | 4.308초, 코스 이탈 | 4.306초에 왼발이 코스 밖 바닥을 160.82 N으로 지지했다. 접촉점 y는 0.813 m, 측면 경계는 0.650 m였다. |
| 연속 상승·하강 | 상승 4/4, 하강 0/4 | 5.106초가 마지막 수락 상태 | 4.920초에 상단 지지가 기록되고 4.942초에 몸통이 측면 경계를 넘었다. MuJoCo가 직접 거부한 5.108초 후보의 허리 롤은 +0.52628 rad, 상한은 +0.52000 rad였다. |

단별 지지는 체중 10% 이상을 40 ms 연속 유지하고 하중 가중 접선속도가 0.20 m/s 이하인 교대 지지를 물리 접촉에서 재구성했다. 상승은 기존 MuJoCo 도착 판정을 통과했다. 더 엄격한 도착 하중·속도 조합은 기록 종료까지 1초를 채우지 못했다. 각 코스는 고정 초기 조건 1회이며 일반화 성공률은 미측정이다.

## 모델과 실행

모델은 `g1-stair-ppo-0094.pt`, SHA-256 `d3ff2485a6536d42f3f699e02b16f4abbe5d37eb8231e5ac0fed4e6655637633`이다. 94회차 평균 정책의 encoder·actor를 ONNX로 내보내고 983회(상승 511, 하강 216, 연속 256) 전체의 실제 입력으로 PyTorch 출력을 재계산했다. 29차원 행동의 최대 절대 차이는 0.000001669 이하였다. 형상·제어 설정은 공개 정책에서 계승했다. [내보낸 그래프 해시](model/export.json) · [체크포인트 검증 기록](https://github.com/tokengeoji/g1-edu-loco/blob/50f913a177c15778dbc04f262c5802f26ec1e3f1/docs/experiments/2026-12-10-stair-rl-prep/isaac-reliability/latest-checkpoint.json)

개발 PC의 네트워크 차단 MuJoCo 컨테이너 `jsj-g1-mujoco-official`에서 실행했다. 물리와 PD는 500 Hz, 정책은 50 Hz, 기하학적 스테레오 깊이는 30 Hz다. 수락한 관절·루트 자세만 정확한 장면에 재생해 영상을 만들었다. 영상 오른쪽 위는 그 시점까지 획득한 가장 최근 전처리 깊이다. MuJoCo 3.2.3, ONNX Runtime 1.17.3, Python 3.8.10, 로봇 XML SHA-256 `423e28bd718b19f7a65cda539b6f794ddbb268b4b9bdbd85f4bd982b30729617`를 사용했다. [실제 실행기 리비전](https://github.com/tokengeoji/g1-edu-loco/blob/f09325f574ebb6fc02f27a256b0df30e610c526d/simulation/policy/rollout.py)

개발 PC 원본은 `~/Downloads/g1-mujoco-ppo94/episodes/{up,down,continuous}/`에 있다. 각 폴더에는 실제 센서 노출, 896차원 Actor 입력, 행동, 관절·토크, 물리·접촉 및 종료 원인, 수락 자세와 장면이 들어 있다. [원본 파일별 크기·SHA-256](evidence-files.json)

## 재현 명령

빈 작업 디렉터리에 이 폴더의 Python 스크립트들과 `model/`만 복사한다. `episodes/`는 실행기가 새로 만든다. 아래 명령의 작업 위치는 그 작업 디렉터리다. `PYTHONPATH`에는 위 리비전의 프로젝트 루트를 지정한다.

**개발 PC 모델 변환 환경**에서 PyTorch 2.5.1과 프로젝트의 ONNX 의존성을 사용한다. `CHECKPOINT`는 위 해시의 파일 경로다.

```bash
python export_policy.py "$CHECKPOINT"
```

**개발 PC MuJoCo 컨테이너 내부**에서 방금 생성한 `model/`과 `run_mujoco.py`를 같은 위치에 둔다. 원 실험의 MJCF는 `/opt/unitree_mujoco/unitree_robots/g1/g1_29dof.xml`, 검증된 기본 설정 묶음은 `/workspace/simulation/vendor/hiking_stair`다. 두 경로는 각각 `--xml`, `--config`로 지정할 수 있다.

```bash
python run_mujoco.py up --output episodes/up
python run_mujoco.py down --output episodes/down
python run_mujoco.py continuous --output episodes/continuous
```

**개발 PC 검산·영상 환경**에서 새 원본들을 같은 실험 폴더의 `episodes/`에 놓고 실행한다. 접촉 검산에는 해당 저장소 경로인 `G1_SIM_REPO`를 사용한다. 영상에는 MuJoCo 3.2.3, EGL, Pillow·Noto Sans CJK, H.264 지원 FFmpeg를 썼다.

```bash
python verify_actions.py "$CHECKPOINT"
python inspect_runs.py .
python render_replay.py up down continuous --gallery
```
