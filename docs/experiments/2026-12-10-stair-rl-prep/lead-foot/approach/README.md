<!-- Author: Codex (IIC) -->
# 5 cm 계단에 처음 하중을 실은 발과 접근 거리

아래 표는 기존 일괄 광선 카메라의 기록이다. 가까운 물체의 가림을 교정해 같은 14개 조건을 다시 비교한 결과, 하강은 각 거리의 첫 디딤발과 7/7 완주가 같았다. 상승은 0.55 m에서 첫 디딤발이 왼발에서 오른발로 바뀌었고, 0.55·0.65 m 두 조건 모두 상단 정지까지 도달했다. 새 카메라에서도 첫 단에 왼발·오른발이 모두 나왔다. [교정 전후 조건별 자료](../../../2026-12-10-stair-descent/optics-comparison/extension-pairs.csv)

시드 1000, 4단, 0.50 m/s에서 첫 모서리까지의 초기 거리만 0.55~1.15 m로 바꿨다. 하강 7회 모두 지정 하단면에서 정지했다. **첫 낮은 디딤면은 4회 왼발, 3회 오른발로 지지**했다. 0.85 m에서 오른발로 내려간 동일한 정책이 1.05 m에서 왼발로 내려갔다. 모서리를 만나기 전 최초 무접촉 발과 처음 5 cm 이상 전진한 발은 상승·하강 14회 전체에서 각각 왼발과 오른발이었다. [사전등록](plan.json) · [시간·발·관절별 결과](trials.csv)

| 접근 거리 | 상승 첫 단 윗면 | 상승 종료 | 하강 첫 단 윗면 | 하강 종료 |
|---:|---|---|---|---|
| 0.55 m | 왼발 | 오른발목 pitch 제한 | 왼발 | 정지 완료 |
| 0.65 m | 오른발 | 오른발목 pitch 제한 | 왼발 | 정지 완료 |
| 0.75 m | 오른발 | 오른발목 pitch 제한 | 오른발 | 정지 완료 |
| 0.85 m | 왼발 | 정지 완료 | 오른발 | 정지 완료 |
| 0.95 m | 왼발 | 정지 완료 | 오른발 | 정지 완료 |
| 1.05 m | 왼발 | 정지 완료 | 왼발 | 정지 완료 |
| 1.15 m | 오른발 | 오른발목 pitch 제한 | 왼발 | 정지 완료 |

윗면에 처음 양의 접촉 하중을 전달한 발과 모델 체중 10% 이상을 처음 40 ms 연속 지지한 발이 14회 모두 일치했다. 보행 출발 시 두 발의 수직 하중을 확인한 뒤 한쪽 발이 40 ms 지면에서 떨어져 있는 사건과, 20 ms 이상 지면에서 떨어진 뒤 다음 접촉까지 발목 링크가 전진축으로 5 cm 이상 이동한 사건을 각각 분석했다. 모서리 통과 시각은 실제 발 충돌 구의 앞점으로 판정했다. 상승 0.85 m에서는 오른발이 먼저 모서리의 전방 좌표를 지났지만 첫 윗면 하중은 왼발이었다. 각 거리·방향당 1회인 개발용 대조다. 접근 거리는 깊이 영상과 접촉 때의 걸음 위상을 함께 바꾸므로 둘의 개별 인과효과는 미확인이다. 0.85·1.05 m는 기존 M5와 거리 값이 겹친다. M5는 9 cm, 시드 2000~2002의 별도 조건이다. [이벤트 분석 코드](../analyze.py) · [5 cm 대조 분석](compare.py)

## 실행과 검산

사전등록한 행렬에서 14회 모두 원래 공개 ONNX, MuJoCo 3.2.3, ORT 1.17.3, 커밋 d780f750703718fd7f133812bf0cddb47ae23197과 기존 500 Hz 보호 한계를 사용했다. 연구실 전용 CPU 컨테이너 jsj-hiking-20261209-lab의 이미지 SHA-256은 cb4decd603231f252a0c325b4408cd879fc264bfe007125a4a3398763daf6511이다. 네트워크 none·마운트 0·비특권 설정에서 실행했다. run.py가 매 실행 직후 check_episode.py를 수행했다. 중앙의 0.85 m 재실행은 이전 상승과 하강의 각 기준선과 76개 NPZ 필드, 궤적 CSV, 종료 시각이 일치했다. 원자료 245개와 전체 ZIP의 SHA-256을 다시 확인했다. [기준선 대조 기록](nominal-parity.json) · [기록 파일 목록](bundle-files.csv.gz) · [ZIP 검증 영수증](bundle.json)

개발 PC의 원자료는 runs/first-foot-approach-1210/ 및 runs/first-foot-approach-1210.zip에 있다. 각 방향의 _records 디렉터리에 실행과 검산 명령이 있다. 보존한 사전등록표로 같은 시험을 재현하는 **SIM 컨테이너 내부** 명령이다.

```bash
cd /tmp/hiking/lead-source-1210
d=docs/experiments/2026-12-10-stair-rl-prep/lead-foot/approach
python "$d/run.py" --checkpoint /tmp/hiking/simulation/vendor/hiking_stair \
  --output /tmp/hiking/runs/first-foot-approach-repeat
```

**개발 PC 저장소 루트**에서 원자료와 기존 기준선으로 CSV와 대조 결과를 다시 계산한다.

```bash
d=docs/experiments/2026-12-10-stair-rl-prep/lead-foot/approach
out=$(mktemp -d)
python3 -s "$d/compare.py" runs "$out"
cmp "$d/trials.csv" "$out/trials.csv"
python3 -s docs/experiments/2026-12-09-hiking-data-collection/bundle.py verify \
  runs/first-foot-approach-1210.zip --receipt "$d/bundle.json"
```
