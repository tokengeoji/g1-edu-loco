<!-- Author: Codex (IIC) -->
# 정면 하강 시험 조건과 재현

공개 Stair ONNX의 하강 능력을 기존 4단 상승과 같은 단높이·출발 시드에서 측정했다. 정면 전진 지령은 0.50 m/s, 초기 접근 0.85 m, 폭 1.30 m, 디딤 깊이 0.35 m다. 5·5.5·6·6.5·7·7.5·10·12·15 cm에서 시드 1000~1009의 기존 M1 초기 좌우 위치를 짝지었다. 각 높이에서 10회, 총 90회다. 시드는 초기 y에만 사용한다. 이 수치로 임의의 기체·속도·계단의 모집단 성공률을 추정하기는 어렵다. [실행 전 시각·초기값·전체 행렬](plan.json)

기체는 상부 수평면에서 시작해 4개 낮은 면을 +x 방향으로 지난다. 설계 z는 상부 4h, 각 디딤면 3h·2h·h·0, 도착면 0 m다. 마지막 단과 도착면은 같은 높이에서 이어진다. 한 구간의 역할과 접촉 위치를 구분하기 위해 도착면을 길이 1 m의 독립 충돌 형상으로 만들고 주변 바닥을 2 cm 낮췄다. 도착면 밖의 바닥까지 넘어가 양의 발 하중이 생기면 코스 이탈이다. 계단 높이와 접촉 면 ID는 평가용으로 기록한다. [지형 생성](../../../simulation/mujoco/terrain_scene.py) · [정책이 실제로 받은 관측](../../../docs/sim/stair-data.md)

초기 1초의 정지 지령 뒤 전진시키며, 도착 요건을 충족하면 0 지령을 준다. 12초 안에 도착면에서 양발 접촉과 몸통 수평 속도 ≤0.10 m/s를 50 Hz에서 연속 1초 확인한다. 이와 별도로 2 ms마다 윗면 정상 하중이 체중의 10% 이상인 상태가 40 ms 연속 유지된 발을 해당 단의 지지로 기록한다. 이전 단에서 반대발 지지가 먼저 성립해야 다음 단이 순서에 포함된다. 지정면 정지와 네 단의 순서 있는 교대 지지가 모두 확인된 `landing_stabilized`를 완주로 집계한다. 도착면에 멈췄어도 순서를 충족하지 않은 실행은 `incomplete_descent`이다. 10%·40 ms는 실험용 지지 정의다. [단별 판정 구현](../../../simulation/policy/descent.py) · [기존 지지 정의의 민감도](../2026-12-10-stair-rl-prep/contacts/support-window/README.md)

## 원래 정책·물리 검사와 대조

- 연구실 전용 CPU 컨테이너 `jsj-hiking-20261209-lab`(네트워크 none, 호스트 마운트 0, 비특권)에서 MuJoCo 3.2.3, ONNX Runtime 1.17.3으로 계산했다. 기존 30 Hz 스테레오 깊이 모형, 50 Hz 추론과 500 Hz 관절 보호 규칙을 사용했다. 2 ms 후보가 한계를 넘으면 후보와 거부 직전 값을 보존하고 직전 수락 상태에서 종료한다. [수행 코드·모델·이미지 해시](provenance.json) · [관절 제한](../../sim/hardware-limits.md)
- 이전 5 cm 상승 정지 시드 1000을 새 코드에서 재실행했다. 기존 4개 NPZ의 76개 데이터 필드와 궤적 CSV가 일치했고, 양쪽 모두 7.280초에 정지했다. 하강 시드 1000에서는 5 cm와 15 cm를 각각 두 번 독립 실행했다. 두 쌍 모두 같은 76개 필드와 궤적 CSV가 일치했다. 5 cm는 7.200초에 정지했고, 15 cm는 2.498초의 마지막 수락 상태에서 관절 한도로 종료됐다. 이 5회는 본시험 90회의 분모에서 제외했다.
- 90회 각각 `check_episode.py`에서 실제 입력·행동·PD 요청과 적용·후보 채택·거부 복원을 검사했다. 전체 12,293개 노출, 20,448회 추론, 204,188개 물리 후보 중 204,134개를 수락했다. 54개 거부 후보는 각 해당 실행의 마지막 1개였다. [검사 코드](../../../simulation/policy/check_episode.py)
- 50 Hz 정지를 통과한 29회 모두 마지막 1초의 500개 수락 구간에서 양발이 지정 하단 도착면에 양의 하중을 실었다. 같은 창에서 몸통 수평 속도까지 매 2 ms ≤0.10 m/s인 실행은 2회였다. 나머지 27회에서 속도 초과는 창의 처음 2~18 ms에만 있었고, 정지가 끝날 때까지는 연속 982~998 ms 동안 속도와 하중 요건을 함께 만족했다. 29회 중 최대 속도는 0.10552 m/s였다. 첫 50 Hz 표본이 직전의 20 ms를 한 번에 적립하는 기존 공식과 500 Hz 추가 진단을 각각 보고한다. [90개 판정](checks/landing-load.csv) · [상승과 동일한 재생 코드](../2026-12-10-stair-rl-prep/landing-load/check.py)

## 데이터 위치 및 명령

개발 PC의 원자료는 `runs/stair-descent-1210/`, ZIP은 `runs/stair-descent-1210.zip`이다. 1,672개 파일과 ZIP의 SHA-256을 재검산했다. 각 `descent/down-h<밀리미터>-s<시드>/` 폴더에 입력·접촉·물리 궤적과 결과가 있다. `descent/_records/`는 실행별 정확한 명령과 검사 로그, `control-parity.json`은 세 쌍의 대조 결과다. `code.zip`에는 실제 사용한 Python 소스, `code.json`에는 파일별 SHA-256이 있다. 새로운 변경사항을 포함한 실행 소스는 기준 Git 리비전과 소스 해시를 함께 사용해 식별한다. [ZIP 영수증](bundle.json) · [파일별 체크섬](bundle-files.csv.gz) · [실행기](run.py)

**개발 PC의 SIM 컨테이너 내부**에서 저장된 소스와 기존 M1 파생 상승 정지 기록을 준비하고, 고정된 시험표를 사용한다. 아래 출력 경로는 새 경로를 지정한다.

```bash
cd /tmp/hiking/descent-source-1210
d=docs/experiments/2026-12-10-stair-descent
python "$d/run.py" --output /tmp/hiking/runs/stair-descent-repeat \
  --checkpoint /tmp/hiking/simulation/vendor/hiking_stair \
  --ascent-reference /tmp/hiking/runs/landing-hold-1210/hold/hold-h050-s1000 --workers 8
```

**개발 PC 저장소 루트**에서 ZIP과 모든 원자료를 검증한다.

```bash
d=docs/experiments/2026-12-10-stair-descent
python3 docs/experiments/2026-12-09-hiking-data-collection/bundle.py verify \
  runs/stair-descent-1210.zip --receipt "$d/bundle.json"
python3 docs/experiments/2026-12-10-stair-rl-prep/landing-load/check.py \
  runs/stair-descent-1210/descent/down-h*-s* > /tmp/descent-final-load.csv
cmp /tmp/descent-final-load.csv "$d/checks/landing-load.csv"
```
