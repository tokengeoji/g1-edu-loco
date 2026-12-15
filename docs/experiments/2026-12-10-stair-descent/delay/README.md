<!-- Author: Codex (IIC) -->
# 하강에서 깊이 이력을 한 제어 주기 늦춘 대조

기존 5·15 cm 시드 각각 10개에서 정책이 선택하는 깊이 이력을 1 정책 tick(20 ms) 늦추고 20회를 추가 실행했다. 물리·균형·시작 상태, 가중치, 촬영 일정, 속도 지령과 순서 판정은 같았다. 이 값은 시간 민감도 시험의 설계값이다. 실물 D435i 지연 분포는 미측정이다. [20개 실행의 짝 대조](paired.csv)

| 단높이 | 기본 → 지연 후 4단 완주·정지 | 위반 변화 |
|---|---|---|
| 5 cm | 10/10 → 9/10 | 시드 1006은 순서 지지 3단 이후 오른발목 roll 각도 한계. 기본은 7.080초 정지, 지연 시에는 3.666초가 마지막 수락 시각 |
| 15 cm | 0/10 → 0/10 | 기본·지연 모두 10회에서 오른발목 pitch 각도 한계 |

20개 쌍 모두 최초 추론 2회는 같은 노출과 행동을 썼다. 정책 시각 0.040초의 세 번째 추론에서는 기본 이력에 0.034초 노출, 지연 이력에 0.000초 노출이 가장 최근 영상으로 들어갔으며 행동도 처음 달라졌다. 이 시각의 34 ms 차이는 실제 촬영 시각 간 차이다. 20 ms 정책 tick 단위로 어느 노출을 선택할지 바꾼 결과다. 한 시드의 성공→실패 변화만으로 실제 센서 지연의 보행 실패율을 추정하기 어렵다.

20회 모두 기록 검사를 통과했다. 실제 소스 해시·개별 명령·원자료 폴더를 보존했고, 통제군 90회와 별도 묶음 `runs/stair-descent-delay-1210.zip`의 354개 파일을 검증했다. [출처](provenance.json) · [ZIP 영수증](bundle.json) · [파일별 체크섬](bundle-files.csv.gz)

**개발 PC의 SIM 컨테이너 내부**

```bash
cd /tmp/hiking/descent-source-1210
d=docs/experiments/2026-12-10-stair-descent
python "$d/delay.py" run /tmp/hiking/runs/stair-descent-1210 \
  /tmp/hiking/runs/stair-descent-delay-repeat \
  --checkpoint /tmp/hiking/simulation/vendor/hiking_stair --workers 8
```

**개발 PC 저장소 루트**

```bash
d=docs/experiments/2026-12-10-stair-descent
python3 "$d/delay.py" compare runs/stair-descent-1210 runs/stair-descent-delay-1210 /tmp/descent-delay-pairs.csv
cmp /tmp/descent-delay-pairs.csv "$d/delay/paired.csv"
python3 docs/experiments/2026-12-09-hiking-data-collection/bundle.py verify \
  runs/stair-descent-delay-1210.zip --receipt "$d/delay/bundle.json"
```
