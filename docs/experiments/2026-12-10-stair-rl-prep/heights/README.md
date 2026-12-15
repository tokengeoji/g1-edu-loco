<!-- Author: Codex (IIC) -->
# 5.0~7.5 cm 단높이와 첫발 이후 지지 전환

2026-12-10 KST, 고정한 공개 Stair ONNX로 5.5·6.0·6.5·7.0 cm 각 10회, 총 40회의 연구실 MuJoCo 정면 상승 시험을 실행했다. **첫 윗면 지지는 40/40, 상단 도달은 9/40, 관절 제한 정지는 31/40, 무효는 0회**였다. 6.5·7.0 cm에서는 모두 왼발이 1단을 디딘 후 다음 높은 디딤면에 하중을 싣기 전에 정지했다. 폭 1.30 m, 디딤 길이 .35 m, 4단, 접근 .85 m, 지령 .50 m/s를 고정했고 시드 1000~1009의 시작 y를 높이 간 대응시켰다. [사전등록](protocol.md) · [종료 시각·접촉·위반 관절 전체 60행](trials.csv)

| 단높이 | 첫 윗면 하중 | 4단째 윗면 하중 | 상단 도달 | 첫 윗면 전 / 후 실패 | 구분 |
|---:|---:|---:|---:|---:|---|
| 5.0 cm | 10/10 | 9/10 | 9/10 | 0 / 1 | 기존 M1 참조 |
| 5.5 cm | 10/10 | 8/10 | 7/10 | 0 / 3 | 신규 |
| 6.0 cm | 10/10 | 4/10 | 2/10 | 0 / 8 | 신규 |
| 6.5 cm | 10/10 | 0/10 | 0/10 | 0 / 10 | 신규 |
| 7.0 cm | 10/10 | 0/10 | 0/10 | 0 / 10 | 신규 |
| 7.5 cm | 6/10 | 0/10 | 0/10 | 4 / 6 | 기존 M1 참조 |

하중 접촉은 수락된 스텝에서 발과 디딤면이 닿고 해당 접촉의 법선력이 양수인 최초 시점이다. 한쪽 발이 4단에 닿아도 몸통과 양발이 상단 도달 판정을 충족하기까지 추가 동작이 필요하다. 별도 상단 정지 시험을 이 행렬에 포함하지 않았다. 6.5 cm에서 상단 도달 0/10의 조건별 95% Wilson 구간은 0~27.75%다. 시드별로는 1001이 5.0 cm에서 실패하고 5.5 cm에서 성공했고, 1004는 5.5 cm에서 실패하고 6.0 cm에서 성공했다. 표본에서 보인 전환은 해당 좌우 출발 위치 분포와 계단 구성에 한정한다. [높이별 집계와 구간](conditions.csv) · [인접 높이의 시드별 대응 50쌍](paired.csv)

## 어떤 제한에 걸렸나

- **5.5 cm**의 세 실패는 오른 발목 pitch 2회와 오른 발목 roll 1회의 각도 하한 초과였다. 실패 때 최고 하중 디딤면은 3단 또는 4단이었다.
- **6.0 cm** 실패 8회 모두 오른 발목 pitch 각도 하한을 넘었다. 첫 윗면 지지에서 마지막 수락 자세까지 중앙값 0.801 s, 범위 0.788~1.246 s였다.
- **6.5 cm**는 왼 발목 pitch 하한 9회, 오른 발목 pitch 하한 1회였다. 첫 윗면 지지 이후 마지막 수락까지 중앙값 0.307 s, 범위 0.180~0.378 s였다.
- **7.0 cm**는 왼 발목 pitch 하한 10회였다. 첫 윗면 지지에서 마지막 수락까지 중앙값 0.161 s, 범위 0.152~0.214 s였다.

신규 실패 31건의 마지막 추론에서 위반 축 목표의 위치·변화율 제한이 작동한 건수는 각각 0건이었다. 마지막 2 ms 후보에서는 해당 축의 시작 각속도가 음수, 요청·적용 토크가 같은 양수였고, 실제 관절은 음의 방향으로 움직여 각도 하한을 넘었다. 이 값들은 발목이 하한에 도달하기 전부터 속도·자세 여유와 접촉 하중을 함께 기록할 필요를 보여준다. 근본 원인 중 외부 접촉과 전신 관성의 기여율은 이 시험에서 식별되지 않았다. [거부 시점의 명령·각도·속도·토크](violations.csv)

**학습 설계에 반영할 관측.** 6.0 cm까지는 4단째의 지지와 실제 상단 도달을 구분하고, 6.5~7.0 cm에서는 첫 하중 지지 후 반대발의 다음 높은 단 지지까지를 별도로 채점할 수 있다. 단별 양의 하중 접촉, 이후 같은 단에서의 반복 접촉, 발목 하한까지 남은 각도·각속도, 지지 전환 시간을 진단한다. 이 항목을 커리큘럼과 보상으로 채택할지와 새 정책의 성능은 후속 실험 대상이다.

## 원자료와 실행 재현

중간 높이 40회에서 실제 정책 깊이 노출 4,110회, 정책 추론 6,835회, 물리 후보 68,189개(거부 31개), 솔버 접촉점 332,476행을 보존했다. 각 실행의 manifest.json과 terrain.json, depth_frames.npz, policy_steps.npz, commands.npz, physics_steps.npz, contacts.csv 및 결과·종료 상태를 기존 스키마로 검사했다. 성공 및 실패 원자료는 개발 PC의 `/home/jsj/g1-hiking-verification/runs/height-prep-1210/height/`에 있다. 같은 시드의 5.0·7.5 cm 원 데이터는 기존 `runs/matrix-1209/M1/`에 있다. [기존 원자료 ZIP 안내](../../2026-12-09-hiking-data-collection/dataset.md) · [원자료 필드 단위](../../2026-12-09-hiking-reproduction/recording.md)

추가로 5.0·7.5 cm 시드 1000을 각 한 번 재실행했다. 두 실행 모두 같은 결과·종료 시각, 깊이~물리의 92개 NPZ 배열 필드 각각의 동일 값, 궤적 CSV 바이트, 서로 다른 실행 ID를 제외한 모든 접촉 CSV 필드가 기존 M1과 일치했다. 첫 자동 비교는 접촉 CSV의 실행 ID도 동일해야 한다고 처리해 중단됐다. 이미 종료된 두 실행을 보존하고 양쪽 ID를 검증한 뒤 나머지 필드를 대조해 40회를 진행했다. 데이터의 `bridge/bridge-*`와 `bridge-parity.json`에서 확인할 수 있다. 2회 재현은 시행 수·성공률과 따로 집계했다.

**개발 PC SIM 컨테이너 내부.** 네트워크가 차단된 연구실 이미지에서 실행 코드는 fa6ead312385fdff79f52fb56406321aef8ac6f5의 simulation·src를 사용했다. 아래는 이번 연구 폴더를 그 코드 트리의 같은 위치에 두었을 때의 재현 명령이다. SIM 컨테이너의 기존 배포 가중치 디렉터리와 M1 원자료를 경로로 전달한다. 기본 실행은 같은 출력 경로가 이미 있으면 중단한다. [실행기](run_heights.py) · [실제 코드·모델·환경 SHA-256](provenance.json)

```bash
cd /tmp/hiking/rlprep-source-1210
study=docs/experiments/2026-12-10-stair-rl-prep/heights
python "$study/run_heights.py" --output /tmp/hiking/runs/new-height-prep \
  --endpoint-m1 /tmp/hiking/runs/matrix-1209/M1 \
  --checkpoint /tmp/hiking/simulation/vendor/hiking_stair --workers 6
```

**개발 PC.** 수집한 전체 ZIP은 `/home/jsj/g1-hiking-verification/runs/height-prep-1210-archive/height-trace-20261210.zip`이다. 파일 755개(압축 크기 286,960,623바이트)의 크기·SHA-256을 전수 검증했다. ZIP SHA-256은 `75c118f509b6b26b5ba791cccc7073536374d83acdae1a11b3c0e3ed624677a2`이다. 데이터셋 구조와 전체 원본 경로는 색인에 있다. [ZIP 영수증](bundle.json) · [파일별 체크섬](bundle-files.csv.gz) · [분석 코드](analyze.py)

```bash
study=docs/experiments/2026-12-10-stair-rl-prep/heights
python3 docs/experiments/2026-12-09-hiking-data-collection/bundle.py verify \
  runs/height-prep-1210-archive/height-trace-20261210.zip --receipt "$study/bundle.json"
python3 "$study/analyze.py" runs/height-prep-1210 runs/matrix-1209/M1 new-height-analysis
```
