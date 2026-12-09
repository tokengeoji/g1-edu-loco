<!-- Author: Codex (IIC) -->
# 12월 7일 기존 실행과 원자료 대조

12월 9일 개발 PC에서 18개 조건의 원본 `result.json`을 Git의 CSV와 run ID로 연결했다. 조건(단수·높이·디딤 깊이·접근 거리·지령), 결과·시각·최대 전진 거리, 발별 첫 단 접촉, 위반 관절·초과량, 명령 제한 횟수, 촬영·재사용 횟수가 18개 모두 일치했다. 이 절의 횟수는 **기존 LAB 기록**이다. [조건별 CSV](../2026-12-07-stair-policy/trials.csv) · [원자료별 SHA-256](historical-sha256.txt)

| Git 시점 | 관측 조건·판정 | 계단 결과 |
|---|---|---|
| [44573d0](https://github.com/tokengeoji/g1-edu-loco/blob/44573d0c276bc4f5956458044bfe8189b7b03bae/docs/experiments/2026-12-07-stair-policy/trials.csv) | 18계단 + 1경사. 당시 매 물리 스텝의 하드웨어 한도 검사가 없었다. | 5 cm 5.82 s, 7.5 cm 4.50 s 상단. |
| [bbf1129](https://github.com/tokengeoji/g1-edu-loco/blob/bbf1129f8f19d283f571ddf32a3765b96efba299/docs/experiments/2026-12-07-stair-policy/trials.csv) | 18계단 + 1경사. 관절 한도 검사. 당시 정책·촬영 50 Hz. | 5 cm 5.80 s 상단. 17개 계단 중단. |
| [3e53cf2](https://github.com/tokengeoji/g1-edu-loco/blob/3e53cf2796dcd73aa031044710997ae5d6b54626/docs/experiments/2026-12-07-stair-policy/trials.csv) | M0의 기준. 기하학적 스테레오의 가림·VGA 시야·범위·양자화, 30 Hz 촬영과 50 Hz 추론. 폭 1.30 m, 4단, going 0.35 m. | 5 cm 5.10 s 상단. 17개 중단. 입력과 물리 검사 조건이 다른 예전 실행은 M0의 분모에서 제외했다. |

### M0 원자료의 범위

동일 접근 거리 0.85 m, 지령 0.50 m/s에서 7.5·10·12 cm의 거부 후보는 각각 3.010·2.982·2.978 s에 허리 pitch 각도를 0.007190·0.006182·0.002866 rad 초과했다. 15 cm의 후보는 2.946 s에 왼쪽 무릎의 속도 한계를 0.014191 rad/s 초과했다. 마지막 허용 시각은 각각 2 ms 전이었다. 17개 중단 전체에서 허리 pitch 위치 9회, 왼쪽 고관절 roll 위치 5회, 왼쪽 발목 roll 위치 1회, 왼쪽 무릎 속도 2회였다. 15 cm 전체 14개 중 윗면 접촉이 기록된 조건은 0.85 m, 0.45 m/s 한 건(3.08 s 왼발)이었다. 최고 전진 거리는 몸통 x로 계산한다. [원본 판정과 궤적 기록 코드](../../../simulation/policy/rollout.py)

기존 18개 폴더에는 각각 궤적 CSV, 결과 JSON, 상태 manifest·샘플, 접근·마지막 깊이 이력의 PNG·NPZ가 있다. 총 1,859장을 촬영했고, 새 노출을 기다리는 동안 1,237번은 직전 촬영본을 다시 사용했다. 저장된 궤적은 열 이름 행을 제외하고 총 3,092행, 상태 표본은 총 643행이다. 기존 NPZ에는 8장 전처리 이력과 마지막 원시 영상만 담겼다. 매 추론의 전체 입력·행동, 모든 시점의 원시 깊이, 거부된 상태 29축 벡터·접촉력은 복원할 수 없다. 위치·토크 제한 횟수의 단위는 각각 관절×정책 주기 및 관절×물리 스텝이다. [저장 데이터 설명](../../sim/stair-data.md)

5 cm에서는 255개 입력에 대해 저자의 ONNX 로더와 연구실 raw action 29개의 최대 절대 오차가 0이었다(허용치 1e−5). 저자 로더가 낸 행동이 동일 장면을 구동했다. 테스트가 직접 대조한 대상은 행동, 상단 도달 시각, 최종 몸통 위치와 첫 접촉이다. 매 시점의 encoder 특징 비교는 여기서 측정하지 않았다. [저자 로더 재생 기록](../2026-12-07-paper-original/onnx-check.json) · [대조 코드](../../../simulation/policy/upstream/check_paper_onnx.py)

별도 640×480 카메라 캡처에서 시각 94.330 s에 307,200픽셀 중 287,556픽셀이 유효했다. 수평면 추정 z는 0.150021·0.299984·0.450033·0.600034 m였고, 0.55~0.70 m 구간의 추가 면 조각도 나왔다. 전체 9개 면의 단높이·디딤 깊이·폭은 경계 미확인으로 null이었고 연속 계단열은 0개였다. 이 측정의 광학 변환값과 시각은 정책용 카메라와 별도로 저장됐다. [면별 측정 JSON](../2026-12-07-stair-policy/camera-measurement.json) · [전방 캡처](../2026-12-07-stair-policy/camera-sample/frame.json)

### 저자 InstinctMJ의 기존 기록

실제 PT와 GPU 실행을 사용한 두 재생 모두 4×10 격자의 (0, 0) `perlin_rough`에서 시작했다. 첫 5 ms 적분 전 실측 관절속도 0 rad/s, 왼쪽 무릎 q = 0.66900003 rad, 적용 직전 지연 목표 0 rad, 변화량 −0.66900003 rad였다. `20 rad/s × 0.020 s = 0.400 rad`인 연구실 명령 변화량 한도보다 0.26900003 rad 컸다. 두 번 모두 수락한 물리 스텝은 0이며 계단 성능은 평가할 수 없다. `play-cRwt1UJK`(인자 파싱 SystemExit 2), `play-k8vKs7xx`(컨테이너 UID 조회 실패)의 추가 로컬 기록도 원자료 색인에 보존했다. 이 두 시도는 환경 시작 실패로 구분한다. [영상 설정 실행](../2026-12-07-paper-original/native-play.json) · [헤드리스 실행](../2026-12-07-paper-original/native-headless.json)

연구실 실행기는 raw 목표에 적용한 각도·변화율 제한과 PD 토크 제한을 집계한다. 각 물리 후보의 q/dq/구동 토크를 검사하고 위반 시 `mjSTATE_INTEGRATION` 체크포인트를 복구한다. 원본 Play의 연구실 관측기는 저자 PD에 들어갈 요청과 지연 목표를 별도로 검사한다. 첫 목표 변화량의 기준은 시작 시 관절각이다. 거부한 목표는 적분하지 않는다. 기존 `landing_feet`는 상단 지오메트리 접촉을 20 ms마다 관측하며 윗면 법선·접촉력을 별도로 요구하지 않는다. 상단 양발의 최근 접촉과 몸통 높이·자세·범위 조건을 적용한 기존 성공과, 접촉력·미끄러짐·정지 지지를 확인한 시험의 결과를 구분해야 한다. [LAB 안전 검사](../../../simulation/mujoco/g1_hardware.py) · [원본 관측기](../../../simulation/policy/upstream/audit_play.py)

### 개발 PC에서 확인한 실행 환경

| 용도 | 12월 9일에 읽은 값 | 원자료 |
|---|---|---|
| LAB MuJoCo | `jsj-g1-mujoco-official`, linux/amd64, network none, 이미지 ID `sha256:cb4decd603231f252a0c325b4408cd879fc264bfe007125a4a3398763daf6511`; Python 3.8.10, MuJoCo 3.2.3, NumPy 1.24.4, ORT 1.17.3 | 로컬 `~/g1-edu-loco-sim/runs/stair-policy/20261207-sensor-limited-stairs/<run_id>/` |
| 저자 PT | `g1-jsj:instinctmj-6edbc19`, linux/amd64, 이미지 ID `sha256:c7416b212fa7ce74a398aade888eb05c97a640a33cde16b8bc7771333a5a1819`; Python 3.11.18, MuJoCo/MuJoCo Warp 3.11.0, Warp 1.14.0, PyTorch 2.10.0, mjlab 1.6.0, instinct-rl 1.0.2 | 동일 runs 루트의 `instinctmj-author/assets/parkour`, `instinctmj-author/output/play-*/joints.json` |
| 저자 원본 소스 | InstinctMJ `6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb`, mjlab `0fb8a681136be94ffc636a3dd423cabb97d91f10` | 동일 runs 루트의 `instinctmj-author/source`, `instinctlab-original/onnxer.py` |

**Ubuntu 시뮬레이션 개발 PC**에서 아래 명령으로 기존 원자료 153개 파일을 확인할 수 있다. `report`에는 이 Git 문서가 있는 디렉터리의 절대 경로를 넣는다.

```bash
report="$HOME/g1-hiking-verification/docs/experiments/2026-12-09-hiking-reproduction"
(cd "$HOME/g1-edu-loco-sim/runs" && sha256sum -c "$report/historical-sha256.txt")
docker inspect --format '{{.Config.Image}} {{.Image}} {{.HostConfig.NetworkMode}}' jsj-g1-mujoco-official
docker exec jsj-g1-mujoco-official python3 -c 'import sys,mujoco,numpy,onnxruntime; print(sys.version,mujoco.__version__,numpy.__version__,onnxruntime.__version__)'
docker run --rm --network none --entrypoint python g1-jsj:instinctmj-6edbc19 -c 'import sys,importlib.metadata as m; print(sys.version, [m.version(p) for p in ("mujoco","mujoco-warp","warp-lang","torch","mjlab","instinct-rl")])'
```

11월 23일 실기체 전방 RGB 수신과 FSM 802 로그, 12월 3일 별도 Unitree 시뮬레이션 텔레옵·발 접촉·학습 설치 확인, 12월 7일 실기체 FSM 501 기록은 다른 제어기·센서 경로의 관측이다. 이 기록은 공개 Hiking으로 계단을 오른 횟수에 포함되지 않는다. [전방 RGB](../2026-11-23-front-rgb/README.md) · [실제 관절 로그](../2026-11-23-teleop/README.md) · [별도 시뮬레이션 텔레옵](../2026-12-03-mujoco-teleop) · [학습 설치 기록](../locomotion-notes.md) · [501·802 기록](../../teleop-802-501-comparison.md)
