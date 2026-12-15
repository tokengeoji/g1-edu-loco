<!-- Author: Codex (IIC) -->
# 학습 전 Gaussian 탐색 크기와 발목 제한

연구실 MuJoCo의 5 cm × 4단에서 동결한 Stair ONNX의 매 행동에 독립 Gaussian 탐색을 적용했다. **10개 출발 위치에서 상단 도달은 σ=0.05에서 9회, σ=0.15에서 4회**였다. σ=0.15의 실패 6회는 모두 디딤면 윗면에 하중이 실린 뒤 발생한 발목 각도 초과였다. 0.05를 첫 Isaac 무학습 진단 후보로 삼고, 같은 시드·안전 지표로 Isaac의 관측과 접촉 조건에서 다시 확인할 근거다. 각 σ마다 출발 위치당 혁신 시드가 하나이고 지형은 한 조건이라 다른 계단의 성공 확률·최적 탐색 크기는 미확인이다. [조건별 원수치](conditions.csv) · [실행별 결과·시각·최초 거부 관절](trials.csv)

## 시험 설계와 판정

PROPOSED. 실행 전에 두 표준편차, 29축 독립 정규분포, 시드, 분석 지표와 결정적 대조 검사를 등록했다. 등록 파일 SHA-256은 e99f72103a9046fe7b26cb2d9c47d650b7749c2965c56a024818dff539fefa0f다. M1의 초기 좌우 위치 시드 1000~1009와 기존 σ=0 궤적 10회를 참조했다. 0.05/0.15에는 새 혁신 시드 33000~33009를 같은 순서로 대응했다. 높이 0.05 m, 너비 1.30 m, going 0.35 m, 접근 0.85 m, 정면 지령 0.50 m/s, 2 ms 물리·20 ms 추론·30 Hz 카메라와 기존 관절 제한을 유지했다. σ는 raw action의 무차원 표준편차다. [사전등록 시각과 조건·코드·모델 SHA](plan.json) · [수집 코드](run.py)

초기 정지 지령 1초를 포함한 모든 추론에서 29개 표준정규 난수 ε를 뽑고, 현재 자기 상태에서 나온 mean + σ ε를 이전 raw action으로 다음 신체 이력에 넣었다. 각 관절 목표는 기존 각도·변화율·PD·토크 제한기를 거쳤다. σ=0의 새 대조 1회와 기존 시드 1000의 깊이·정책·명령·물리 파일을 먼저 비교했다. ID 제외 76개 배열, 종료·마지막 시각·한계 기록이 모두 일치해 20개 탐색 실행을 진행했다. update 0회, 무효 0회다. σ=0 표의 분모는 기존 M1의 10회다. [결정적 대조 검사](bridge.json) · [검산 코드](analyze.py)

| σ | 상단 도달 | 제한 종료 | 위치 목표 clip | 변화율 clip | 토크 clip |
|---:|---:|---:|---:|---:|---:|
| 0 | 9/10 | 1 | 941 / 69,832 (1.348%) | 86 / 69,832 (0.123%) | 0 / 698,059 |
| 0.05 | 9/10 | 1 | 961 / 70,876 (1.356%) | 122 / 70,876 (0.172%) | 14 / 708,644 |
| 0.15 | 4/10 | 6 | 1,019 / 68,353 (1.491%) | 129 / 68,353 (0.189%) | 55 / 682,892 |

위치·변화율 빈도는 29 × 실제 추론 횟수, 토크 빈도는 29 × 실제 물리 후보 수를 분모로 사용했다. 전체 스텝을 합산하므로 긴 실행의 기여가 크다. 토크 clip은 명령에서 요청/적용 값이 달라진 관절·스텝 횟수다. 거부 원인은 허용 구간을 넘은 적분 후 관절각이다. σ=0.05에서 시드 1001은 실패→성공, 1007은 성공→오른 발목 pitch 제한 종료였다. σ=0.15는 원래 성공한 9개 중 5개가 실패로 바뀌고 기존 실패 1개도 종료됐다. 총 6건은 왼 발목 pitch 2, 오른 발목 roll 3, 오른 발목 pitch 1이었다. [시드별 짝 대조와 검산](checks.json)

## PPO에 연결할 수치

새 궤적에서 추론별 mean, ε, sampled_raw, σ, raw action의 29차원 합산 old_log_prob_raw를 저장했다. inference_id, time_s로 본래 정책·명령·접촉과 대응한다. 기록된 ε와 시드에서 다시 뽑은 ε가 전부 일치했다. 두 σ에서 겹치는 총 2,245틱의 표준정규 벡터는 같았고, 각 궤적은 그때의 신체·깊이 관측으로 mean을 다시 계산했다. 미변경 Actor로 로그의 입력을 재생했을 때 원래 mean과의 최대 절대차는 5.96×10⁻⁷, 같은 raw action의 확률비와 1 사이 최대차는 3.36×10⁻⁵였다(수집 ORT 1.17.3, 재검산 ORT 1.23.2). 향후 PPO에서도 표본의 로그 확률은 제한 이전 raw action에 대응시킨다. 이 기록은 계측·보상 설계에 보존하며 실제 PPO buffer는 Isaac에서 실행할 당시 정책으로 생성한다. [전수 검산](checks.json)

## 재현과 파일

**네트워크 차단 LAB SIM 컨테이너 내부**. 기존 이미지 sha256:cb4decd603231f252a0c325b4408cd879fc264bfe007125a4a3398763daf6511의 /tmp/hiking에서 실행했다. 먼저 현재 저장소의 exploration/과 preflight/ 코드를 같은 상대 경로에 준비한다. [기존 시뮬레이터·데이터 준비](../../2026-12-09-hiking-reproduction/recording.md)

```bash
cd /tmp/hiking
d=docs/experiments/2026-12-10-stair-rl-prep/exploration
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python "$d/run.py" runs/matrix-1209 runs/new-exploration \
  --xml /opt/unitree_mujoco/unitree_robots/g1/g1_29dof.xml --workers 4
```

**개발 PC**, 원본 실행 시 컨테이너 출력 runs/stair-exploration-1210을 같은 이름으로 복사한 뒤 저장소 루트에서 실행했다.

```bash
d=docs/experiments/2026-12-10-stair-rl-prep/exploration
py=/home/jsj/miniconda3/envs/g1-rpl-matched-mujoco/bin/python
"$py" -s "$d/analyze.py" runs/stair-exploration-1210 runs/matrix-1209 /tmp/g1-stair-source-check /tmp/exploration-verified
```

개발 PC의 runs/stair-exploration-1210.zip에 21개 새 실행의 전체 추론/광학/물리 원자료·실패 후보, 계획, 실행 상태를 보존했다. 모든 구성 파일 346개의 SHA-256을 원본에 대조했다. 파일 경로는 ZIP 내 상대 경로를 따른다. [ZIP 경로와 SHA-256](raw-archive.json) · [파일별 색인](raw-files.csv.gz)
