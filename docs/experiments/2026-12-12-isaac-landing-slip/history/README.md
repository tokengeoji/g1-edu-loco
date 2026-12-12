<!-- Author: Codex (IIC) -->
# 5 cm 상승·디딤 깊이 26 cm에서 하중 미끄럼을 다시 측정한 결과

공개 Stair 가중치에서 추가 학습한 실행의 확률적 학습 주행 1~265를 확인했다. 이 조건에서 기존 종료 사유는 발 측면 충돌 168회, 지지 발 미끄럼 94회, 시간 한도 3회였다. 265회 모두 유효한 첫 단 지지를 기록하기 전에 종료했다. 학습 주행 번호 (n)은 PPO 업데이트 (n-1)의 가중치를 사용했다. 고정 모델의 반복 평가 결과는 별도로 비교해야 한다.

## 동일한 원시 기록에서 재현한 판정

94개 주행에서 양발을 매 2 ms 재계산했다. 기존 판정과 동일한 첫 실패 틱·발·연속 미끄럼 거리를 모두 재현했다. 기존 코드는 현재 접촉 하중과 접촉점을 직전 틱의 발 속도·각속도에 연결했다. 두 대안은 같은 현재 접촉점에서 ① 현재 틱이 끝난 발 자세·속도와 ② 발에 고정된 동일 물질점의 두 자세 간 변위로 접선 속도를 구한다.

| 같은 기록에서 허용치를 넘은 방법 | 주행 수 | 해당 발의 첫 하중이 첫 단 윗면 | 해당 발의 첫 하중이 접근 평면 |
|---|---:|---:|---:|
| 두 방법 모두 | 54 | 48 | 6 |
| 두 방법 모두 허용치 이내 | 32 | 22 | 10 |
| 자세 변위만 초과 | 7 | 6 | 1 |
| 현재 틱 속도만 초과 | 1 | 0 | 1 |

각 방법에서 지지 하중, 속도 바닥값, 연속 거리·시간, 1초 이동창 기준을 그대로 적용했다. 하중은 체중의 10%, 속도 바닥값은 0.06 m/s이며 연속 9 mm, 연속 20 ms, 이동창 초과거리 13 mm 중 하나를 넘으면 실패다. 32건은 기존 종료 시점까지 두 대안 모두 한계를 넘지 않았다. 이후의 네 단 지지와 1초 양발 정지는 원본이 종료되어 관측할 수 없다. 과거 종료 직전 구간의 9 mm만 비교하면 두 방법 모두 초과한 주행은 52회다. 이 단순 비교에는 연속 시간과 이동창에 해당하는 실패가 빠진다.

## 발이 하중을 받기 전에 충분히 감속했는가

두 방법이 모두 미끄럼을 확인한 54회에서 최초 위반 발도 일치했다. 42회는 오른발, 12회는 왼발이었다. 해당 발이 체중의 10% 이상을 처음 지지하기 2 ms 전, 앞으로 움직이는 접선 속도의 중앙값은 1.72 m/s였다. 해당 틱이 끝난 직후에도 54회 모두 0.06 m/s를 넘어 앞으로 움직였다. 이때 중앙값은 1.55 m/s였고 해당 발과 반대 발의 수직 하중 중앙값은 각각 174 N과 295 N이었다. 그로부터 2 ms 뒤 54/54회, 4 ms 뒤 기록이 남은 53/53회에서 전방 속도가 여전히 0.06 m/s를 넘었다. 46/54회는 하중 기준 도달 전 40 ms 동안 해당 발에서 지형 접촉이 한 번도 기록되지 않았다.

54회에서 발이 전방으로 이동하면서 하중을 받았고, 48회는 첫 단 윗면에서 그 현상이 일어났다. 현재 기록의 PhysX 채널은 접촉점·법선·법선력 크기·표면 간격을 저장했다. 수평 마찰력이나 구동기가 의도적으로 미는 힘의 방향은 이 자료로 확정할 수 없다.

## 예시 주행 265

PPO 264에서 샘플한 주행 265는 첫 단에 닿기 전에 접근 평면 위의 왼발 때문에 멈췄다. 841~845틱의 10 ms 동안 기존 계산은 9.088 mm, 현재 틱 속도는 6.087 mm, 자세 변위는 5.803 mm였다. 현재 틱 접선 속도는 1.147 → 0.988 → 0.837 → 0.070 → 0.001 m/s로 떨어졌다. 두 대안 모두 이 접촉에서 미끄럼 종료 조건을 만족하지 않았다. 개별 접촉 하중, 속도와 판정은 [주행 265 기록](rollout-0265.json)에 담았다.

## 원본과 재현

- [원본 매니페스트](replay-map.json)에 94개 주행의 체크포인트, 원시 NPZ, 영수증, 바이트 수, SHA-256, 슬롯, 시드와 CPU·CUDA RNG 상태 해시가 있다. 원본 75환경 배치 구조·행동 샘플·명령·초기 상태도 원본에서 식별할 수 있다.
- 로컬 선별 물리 기록 `contact-prefixes.npz`은 각 원본에서 26 cm·5 cm 상승 슬롯의 종료까지 모든 물리 틱을 담는다. 양발의 초기 및 후속 자세·속도, 모든 접촉점의 틱·발 또는 신체 링크 번호·지형 번호·법선력·위치·법선·간격, 지형 이름과 원래 기록된 발별 하중·속도 가중합을 포함한다. 학습용 영상과 다른 74개 환경은 원본 매니페스트를 통해 추적한다.
- [전체 265회 종료 및 단 지지](inventory.json), [집계](audit-summary.json), 로컬의 94개 사례별 접촉 타임라인과 출발 상태 `cases.jsonl.gz`, [배포 파일 검증 목록](manifest.json)에 측정값과 파일 식별값이 있다.

원시 바이너리 두 파일은 학습 컨테이너의 `/workspace/runs/isaac-g1-official-stair-ft-v1/slip-contact-study/`에 보존했다. 파일별 바이트 수와 SHA-256은 [매니페스트의 raw_local 항목](manifest.json)에 있다.

**Isaac 학습 컨테이너 내부, 저장소 루트**에서 다음 명령을 실행하면 보존된 선별 물리 기록만으로 94개 기존 종료와 정렬된 두 방법의 분류를 독립적으로 재계산할 수 있다. 결과는 `both=54, neither=32, displacement_only=7, post_only=1`이다.

```bash
study=docs/experiments/2026-12-12-isaac-landing-slip/history
raw=/workspace/runs/isaac-g1-official-stair-ft-v1/slip-contact-study
PYTHONPATH=. /isaac-sim/python.sh "$study/portable_replay.py" "$study/replay-map.json" "$raw/contact-prefixes.npz"
```

**Isaac 학습 컨테이너 내부, 원본 체크포인트와 원시 추적 파일이 있는 경우** 다음 명령으로 별도 출력 디렉터리에 전체 분석을 다시 생성할 수 있다. SHA-256과 원래 검출기의 첫 위반을 검증한다. 첫 번째 명령은 원래 75개 환경의 추적을 읽으며 CPU에서 실행된다.

```bash
study=docs/experiments/2026-12-12-isaac-landing-slip/history
run=/workspace/runs/isaac-g1-official-stair-ft-v1
out=$(mktemp -d)
PYTHONPATH=. /isaac-sim/python.sh "$study/rescore.py" --run "$run" --output "$out"
PYTHONPATH=. /isaac-sim/python.sh "$study/summarize_contact.py" --study "$out"
PYTHONPATH=. /isaac-sim/python.sh "$study/portable_replay.py" "$out/replay-map.json" "$out/contact-prefixes.npz" --pack
```

## 기존 종료 상태 복원

물질점 이동 기준으로 기존 종료까지 살아남은 33건의 하중·순차 지지·종료 판정·명령 감독기를 원시 기록으로 복원했다. 기존 판정은 33/33건에서 원래 틱과 발로 다시 종료했고, 물질점 기준은 33/33건 모두 같은 시각까지 주행을 허용했다. 두 검출기 각각 39,705개 물리 틱을 확인했다. 3,983번의 지령과 754번의 깊이 노출을 재생했고, 복원된 지령과 원래 지령의 최대 성분 차이는 3.73×10⁻⁸이었다. 이 상태에서 실제로 다음 물리 시각까지 진행하는 별도 실험이 필요하다.

나머지 61건은 동일한 물질점 기준을 전체 코스 검사기에 적용해 수정 후 첫 종료 틱까지 75,747개 틱을 재생했다. 두 구현의 첫 미끄럼 시점과 발은 61/61건 모두 일치했다. 첫 단 안정 지지·네 단 순차 지지·안전 완주는 각각 0/61이었다. 실행별 원시 경로와 해시는 [복원 결과 요약](guard-restore-summary.json)에 기록했다.

**Isaac 학습 컨테이너 내부, 원본 추적이 있는 저장소 루트**에서 다음 명령으로 두 집단의 코스 검사기·명령 감독기 상태를 재생한다.

```bash
raw=/workspace/runs/isaac-g1-official-stair-ft-v1/slip-contact-study
out=$(mktemp -d)
G1_STAIR_COMMAND_PROTOCOL=operator-clock-v1 PYTHONPATH=. /isaac-sim/python.sh -m simulation.isaaclab.stair_slip_branch_state "$raw" --output "$out/admitted"
G1_STAIR_COMMAND_PROTOCOL=operator-clock-v1 PYTHONPATH=. /isaac-sim/python.sh -m simulation.isaaclab.stair_slip_branch_state "$raw" --positive --output "$out/positive"
```
