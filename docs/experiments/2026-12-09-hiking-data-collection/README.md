<!-- Author: Codex (IIC) -->
# G1-EDU 계단 검증 데이터 · 전체 수집본

2026년 12월 9~10일 KST에 연구실 MuJoCo의 고유 실행 167회 전체를 원본과 대조했다. 성공 35회(상단 도달 34회, 별도 상단 정지 판정 1회), 한계 초과 종료 132회, 무효 0회다. 42개의 M3 행은 M0를 참조한다. 이번에 이 궤적들의 카메라 관측 739장과 28,964회 추론의 CPU 재생 시각을 추가했다. 저자 PT 환경에는 독립된 센서·추론·물리 기록을 추가했다. [전체 원자료 ZIP 열기 및 SHA-256 확인](dataset.md) · [기존 조건별 결과](../2026-12-09-hiking-reproduction/conditions.csv) · [원본 실험 보고서](../2026-12-09-hiking-reproduction/README.md)

## 실행 하나를 따라 읽기

ZIP 안의 `matrix-1209/<stage>/<run_id>/`에서 시작한다. 시각은 초 단위 SIM 시간이며, 이름이 같은 실행 안에서 ID로 연결한다. 예를 들어 `M0/M0-stairs15-v050-r1`의 마지막 거부 후보에서 시작해 해당 추론의 Action과 여덟 장의 노출 원본까지 역추적할 수 있다. [80개 필드의 dtype·shape·표본 수](lab-fields.csv) · [실행별 수집량과 무결성](lab-episodes.csv) · [저장 형식과 읽기 예제](../2026-12-09-hiking-reproduction/recording.md)

| 수집 대상 | LAB 데이터 파일·연결 키 | 확인 범위 |
|---|---|---|
| 환경, 계단, 모델, 초기 자세, 제어 한도 | manifest.json, terrain.json, commands.npz | 167회별 모델과 코드 SHA, 계단 치수·위치·마찰, 초기 qpos·qvel, 카메라·관절 설정. 공통 광학행렬 및 판정 구성은 별도 산출. [구성값과 출처](lab-derived-config.json) |
| 원본 깊이, 결측, 전처리, 노출 시각·자세 | depth_frames.npz의 frame_id, exposure_s | 실제 정책용 64×36 깊이 17,419장. 32×18 전처리 결과, 유효 픽셀 28,477,072개, 결측 11,656,304개 |
| 깊이 이력·인코더, 신체 원관측·정규화·이력, Actor 입력·출력 | policy_steps.npz의 inference_id, time_s와 여덟 frame_id | 28,964회. 시점별 96 → 이력 768, 깊이 8장 → 특징 128, Actor 입력 896 → Action 29. 재사용 프레임의 원래 시각 보존 |
| 제한 전후 목표·PD·토크 | commands.npz의 inference_id, physics_steps.npz의 inference_id·physics_step | 목표각 매핑, 각도 및 변화율 제한 단계, Kp/Kd, 요청·적용·실현 토크. 토크 명령이 잘린 관절×스텝 15건 |
| 관절·몸통·발, 접촉과 실패 직전 | physics_steps.npz, contacts.csv, rejected_step.json, trajectory.csv, result.json | 물리 후보 288,926개, 수락 288,794개, 거부 132개. 접촉점 1,402,534행 및 연속 접촉구간 3,725개. 거부 후보의 134개 축 위반은 위치 109개, 각속도 25개. 수락 궤적과 최종 복원을 검산 |
| 저자 InstinctMJ 원본·계단·reset 진단 | native-collection-1210/<case>/와 native-1209/ | 원본 광선·처리·이력, PT encoder와 actor 실호출, 목표·토크, 후보 전후와 실행된 물리 스텝. [저자 데이터와 사례별 종료 표](native/README.md) |

LAB 원자료 3,019개 파일(1,172,727,749바이트)의 크기와 SHA-256을 사전 색인과 대조했다. 로그 on/off의 성공·거부 회귀, 0스텝·복원 검증, 12월 7일 비교용 원본도 전체 묶음에 들어 있다. [검증 방법과 결과](lab-audit.md) · [감사 집계](lab-audit.json) · [기록 동등성](../2026-12-09-hiking-reproduction/recording-parity.json) · [공개 모델과 코드 버전](../2026-12-09-hiking-reproduction/model-audit.md)

전체 ZIP의 `trace-index-1210/inferences.csv.gz`는 28,964개 추론을 한 줄씩 담는다. 실행 ID·추론 시각으로 여덟 노출 ID와 촬영 시각, 위치·변화율이 제한된 관절 수, 물리 후보와 접촉 배열의 행 범위, 거부 행을 동시에 찾을 수 있다. 범위의 시작은 포함하고 끝은 제외한다. 같은 폴더의 `history/<run_id>.npz`에는 원본 시각과 초기 채움 규칙으로 복원한 매 추론의 **37칸 깊이 이력**(원본 프레임 ID·촬영 시각), 선택한 8칸, 신체 이력 8시점의 추론 ID·시각이 있다. 28,964회 모두 실제 encoder의 8장 ID와 Actor의 768개 신체 이력 값으로 복원을 검산했다. [색인 생성기](index_inferences.py)

## 저자 PT에서 물리 적분이 시작됐는가

계측을 마친 3개 진단에서 카메라 갱신은 각각 3·3·4회, 정책 호출은 1·1·2회였다. 초기 채움·지연으로 각 진단에서 정책이 실제 선택한 고유 영상은 1장씩이었다. 원본 초기화와 지정 계단은 첫 지연 목표의 왼쪽 무릎 변화 −0.669 rad가 허용 ±0.400 rad를 넘어 0스텝에서 끝났다. 초기 목표만 현재 자세로 채운 대조군은 4스텝(20 ms) 뒤 왼쪽 발목 roll 요청 +0.285144 rad가 상한 +0.2618 rad를 넘었다. 그때까지 세 진단에서 솔버가 기록한 발 접촉은 0건이다. 기록기의 GPU 시각 읽기 오류로 끝난 초기 3건은 별도 INVALID로 보존했다. 계단 보행 재현은 BLOCKED다. [진단별 센서·행동·토크·종료 결과](native/trials.csv) · [첫 거부 시점의 실제 배열](native/stairs-first-rejection.npz)

## 독립 640×480 RGB·깊이

기존 궤적에 기록된 29축과 몸통의 자세를 복원해 독립 VGA 가상 스테레오 센서로 RGB와 광축 깊이를 촬영했다. 매 실행마다 초기·접근·첫 하중 수직면 접촉·마지막 수락 자세를 보존했다(각 167장). 실제 하중이 실린 첫 디딤면 윗면 접촉은 71개 실행에서 관찰되어 총 739장이다. 96회에서는 해당 사건이 종료 전 발생하지 않았다. 처음 접촉한 스텝의 적분 시작 자세를 골랐고, 첫 수직면의 하중 접촉 296점에서 발을 향하는 월드 법선이 모두 −X임을 확인했다. 원본 정책은 30 Hz 정책용 깊이를 사용했다. 독립 VGA 촬영에는 새 물리 스텝이 없다. [실행·사건별 프레임과 시각](front-coverage.csv) · [촬영 코드](collect_front.py)

ZIP의 `front-collection-1209/<run_id>/<frame>/`에 rgb.png, depth_m.npy, frame.json(광학행렬·월드 자세·시각), surfaces.json, height_map.npz(실측·설계값·관측 마스크)가 있다. 전체 유효 깊이 픽셀은 207,654,607개였다. 739장 중 696장에서 설계 디딤영역의 높이 지도를 한 셀 이상 관측했다. 2,731개 단·프레임 쌍 중 면 높이 2,462개, 단높이 22개, 폭 167개, 앞 모서리 32개가 설계값과 비교 가능했다. 측정기가 출력한 디딤 깊이 3개는 모두 마지막 단의 상부 평탄면에 해당했다. 독립적인 뒤쪽 경계가 있는 1,992개 단·프레임 쌍 중 디딤 깊이를 비교할 수 있었던 건수는 0이다. 원자료에는 관측되지 않은 값을 비워 두었다. [단별 추정·오차](front-treads.csv)

과거 깊이 전용 VGA 6장과 같은 자세·시각의 새 RGB-D 6장을 대조했다. 초기 2장은 깊이 파일까지 동일했다. 나머지 4장에서는 양쪽 모두 유효한 픽셀 중 79~836개가 약 1 mm 달랐다. 그중 15 cm 접근 프레임은 유효 마스크도 1픽셀 달랐다. 두 버전을 모두 보관했다. 이 차이의 원인과 실물 카메라의 오차 분포는 미확인이다. [프레임별 차이](front-timing-summary.json) · [기존 6장 기록](../2026-12-09-hiking-reproduction/front-depth.md)

## CPU에서 재생한 추론 시간

167회 전체 입력을 저장 순서로 개별 추론했다. 28,964회 모두 128차원 특징, 896차원 Actor 입력, 29차원 출력이 기존 배열과 원소별로 일치했다. Intel Core i9-14900K, ONNX Runtime 1.17.3 CPU, 세션당 intra/inter 각 1스레드에서 워밍업 없이 측정했다. encoder 시작부터 actor 반환까지 중앙값 0.114 ms, p95 0.133 ms, 최대 0.893 ms였다. 20 ms를 넘긴 호출은 0회다. 이 구간에는 깊이 캡처·전처리, 제어 통신, 물리 적분 시간이 포함되지 않는다. PC2의 종단 지연은 UNKNOWN이다. [분위수·실행 구성](front-timing-summary.json) · [재생 코드](collect_timing.py)

ZIP 안의 `timing-collection-1209/<run_id>.npz`는 원 추론의 SIM 시각·ID와 새 재생의 encoder 시작/끝, actor 시작/끝 네 개의 단조 시계 나노초를 함께 담는다. 벽시계 UTC 기준 기록은 timing.json에 구별해 두었다.

## 재현 방법

개발 PC의 SIM 환경에서 사용한 입력은 12월 9일 행렬이며 모델 경로와 컨테이너 버전은 기존 실행 기록에 있다. VGA는 기존 연구실 렌더 컨테이너의 /tmp/hiking-front-1209에서, CPU 추론은 별도의 네트워크 차단 LAB 컨테이너 /tmp/hiking에서 실행했다. 둘의 이미지 ID는 sha256:cb4decd603231f252a0c325b4408cd879fc264bfe007125a4a3398763daf6511이다. 아래 예에서는 재현 PC의 저장소 루트에 ZIP의 각 입력 디렉터리를 runs/ 아래로 풀고, 출력에는 새 경로를 사용한다. [실행 당시 명령·이미지·컨테이너 내부 코드 SHA-256](provenance.json) · [환경 준비](../2026-12-09-hiking-reproduction/recording.md) · [원자료 색인과 검사 방법](dataset.md) · [저자 환경 실행 명령](native/README.md)

**렌더 가능한 SIM 컨테이너 내부**에서 VGA를, **LAB 모델이 설치된 SIM 컨테이너 내부**에서 CPU 재생을 실행한다.

```bash
d=docs/experiments/2026-12-09-hiking-data-collection
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python "$d/collect_front.py" runs/matrix-1209 runs/new-vga --workers 4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python "$d/collect_timing.py" runs/matrix-1209 runs/new-timing
```

**개발 PC**에서 원본 ZIP을 푼 뒤 NumPy·Pillow가 있는 Python으로 전체 VGA·시각·형상 결과표를 다시 계산한다.

```bash
d=docs/experiments/2026-12-09-hiking-data-collection
python3 "$d/verify_front_timing.py" runs new-front-and-timing-audit
python3 "$d/index_inferences.py" runs/matrix-1209 new-trace-index
```

기존 현장 기록에는 D435i 프레임 수신과 평지 텔레옵 관측이 있다. 확인한 자료에서는 연구실 발바닥–계단 재료쌍의 마찰, 설치 자세의 오차, 알려진 실제 계단과 동기화한 깊이 오차 분포를 산출할 수 없었다. 이 세 시험은 BLOCKED다. 실물 열·전류·전압 및 병렬 링크 결합 한계도 미확인으로 유지한다. [기존 실물 자료별 확인 결과](field-evidence.md) · [후속 학습 설계](../2026-12-09-hiking-reproduction/training-design.md)
