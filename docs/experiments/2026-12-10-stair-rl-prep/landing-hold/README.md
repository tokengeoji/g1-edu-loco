<!-- Author: Codex (IIC) -->
# 고정 Stair 정책의 계단 도착 후 정지 대조

기존 계단 상승 207회 중 43회는 도착 즉시 끝났고 1회만 1초 정지를 측정했다. 같은 정책이 도착 후 얼마나 자주 멈추는지 확인하기 위해, 5.0·5.5·6.0 cm의 기존 좌우 출발 위치 10개씩을 그대로 재현했다. 정지 지령은 실험기가 기존 상단 도착을 검출한 직후 다음 제어 주기부터 주었다. 공개 정책이 영상에서 스스로 상단을 식별할 수 있는지는 이 시험의 측정 대상에서 제외했다. [이전 보상 재생](../reward/README.md) · [실행별 짝 비교](trials.csv)

| 단높이 | 시행 | 상단 도착 | 도착 후 1초 정지 | 도착 전 관절 한도 종료 | 도착 후 관절 한도 종료 | 도착 후 과제 시간 초과(전체 12초) | 무효 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5.0 cm | 10 | 9 | 7 | 1 | 0 | 2 | 0 |
| 5.5 cm | 10 | 7 | 7 | 3 | 0 | 0 | 0 |
| 6.0 cm | 10 | 2 | 0 | 8 | 2 | 0 | 0 |

기존 상단 도착을 충족한 18회 중 14회가 속도 지령 0에서 1초 연속 정지를 충족했다. 수직 자세·몸통의 상단 영역·높이 조건을 유지하면서, 20 ms마다 양발 상단 접촉과 몸통 수평 속도 ≤ 0.10 m/s를 검사했다. 독립된 30개의 지형 분포 표본으로 해석하면 안 된다. 세 조건은 동일한 좌우 위치 시드 1000~1009, 4단, 디딤면 0.35 m, 폭 1.30 m, 접근 0.85 m, 상승 지령 0.50 m/s를 공유한다. [조건 집계](conditions.csv) · [판정 코드](../../../../simulation/policy/rollout.py)

- 5.0 cm에서 시드 1004·1006은 각각 4.76·4.74 s에 상단 도착 후 12 s 제한 시간까지 정지 조건을 달성하지 못했다. 종료 시 몸통 x는 각각 3.624·3.856 m로 상단 평탄면 끝 3.25 m를 지났다. 두 실행 모두 29축 하드웨어 검사 범위 내에서 종료되었다.
- 6.0 cm에서 시드 1000·1004가 각각 4.32 s에 도착한 뒤 왼쪽 발목 pitch 각도 하한을 넘은 후보를 6.990·6.682 s에 거부했다. 첫 위반량은 각각 0.00840·0.00861 rad였다. 정지 중 발목에 걸린 외력의 단일 원인은 이 대조에서 식별되지 않았다.
- 30회 모두 실행별 검증을 통과했다. 각 실행과 기존 대조군에서 첫 도착 또는 첫 거부까지의 노출·신체 이력·행동·목표·토크·관절 운동·접촉 등을 확인했다. NPZ의 76개 수치·설정 필드와 궤적 CSV가 같은 접두 구간에서 일치했다. 검사한 물리 후보는 64,370개, 접촉점은 298,397개다. 신규 30회는 기존 207회와 분리한 정지 대조군이다. [분석 코드](compare.py) · [시드별 종료와 최초 위반 시각](trials.csv)

## 원자료와 재현

2026-12-10에 개발 PC의 기존 네트워크 차단 컨테이너에서 MuJoCo 3.2.3 CPU, ONNX Runtime 1.17.3을 사용했다. 실행기의 소스 커밋은 fa6ead312385fdff79f52fb56406321aef8ac6f5이다. 모든 실행에서 모델·환경 SHA-256과 소스 체크섬을 대조했다. 원본 계획은 ZIP 안의 `landing-hold-1210/plan.json`에, 모든 실행·검증 명령과 출력은 같은 트리의 `hold/_records/`에 있다. 원자료는 개발 PC의 `runs/landing-hold-1210/`, 검증한 ZIP은 `runs/landing-hold-1210.zip`이다. 526개 구성 파일과 ZIP SHA-256을 확인했다. [코드·모델·환경의 해시](provenance.json) · [ZIP 영수증](bundle.json) · [구성 파일과 SHA-256](bundle-files.csv.gz)

**SIM 컨테이너 내부**에서 해당 소스 트리와 아래 경로에 설치한 원본 가중치를 사용한다. 출력 경로는 새 경로를 지정한다.

```bash
cd /tmp/hiking/rlprep-source-1210
python docs/experiments/2026-12-10-stair-rl-prep/landing-hold/run.py \
  --output /tmp/hiking/runs/landing-hold-repeat \
  --checkpoint /tmp/hiking/simulation/vendor/hiking_stair --workers 8
```

**개발 PC 저장소 루트**에서 저장된 원본 30회를 대조한다. `runs/matrix-1209/M1`과 `runs/height-prep-1210/height`에는 기존 짝 시험 원자료가 필요하다. 비교용 출력 디렉터리는 빈 경로로 만든다.

```bash
study=docs/experiments/2026-12-10-stair-rl-prep/landing-hold
python3 docs/experiments/2026-12-09-hiking-data-collection/bundle.py verify \
  runs/landing-hold-1210.zip --receipt "$study/bundle.json"
mkdir /tmp/landing-hold-paired-report
python3 "$study/compare.py" --runs runs --output /tmp/landing-hold-paired-report
```
