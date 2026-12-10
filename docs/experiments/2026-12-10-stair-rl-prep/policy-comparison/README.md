<!-- Author: Codex (IIC) -->
# G1 계단 정책 후보 선정, PPO 갱신과 SIM export

현재 내보낼 수 있는 결정적 계단 정책은 수치 검증을 끝낸 저자 공개 Stair 기준선이다. 평균 정책 그래프를 다시 내보내 기존 센서의 601개 실행과 교정 센서의 382개 실행에서 저장한 **226,093개 추론**을 재생했다. 원본의 기록된 29개 행동과의 최대 절대차는 9.537×10⁻⁷, 축별 변환 후 최대 목표각 차이는 5.222×10⁻⁷ rad였다. 단일 그래프 SHA-256은 `e93db63427ad6e2708904c477df9e867893e22a5da5cd01f1f290c81b59e17a5`다. 이 횟수는 대조·재실행을 포함한 추론 검산 표본 수다. 공개 기준선, 새 단일 정책, 두 특화 정책과 전환기의 비교 성적은 후속 학습·평가에서 결정한다. [내보내기 영수증](export-receipt.json) · [실행별 오차](export-replay.csv) · [모델 사용법](export-card.md)

## 어떤 후보를 비교할 것인가

| 후보 | 정책이 실제로 받는 입력 | 평가할 점 |
|---|---|---|
| 공개 Stair | D435i 깊이 이력과 신체 이력, 진행·정지 속도 지령 | 고정 가중치. 같은 코스와 초기 상태에서 측정한 기준선 |
| 공동 정책 | 같은 입력으로 행동 29개를 내는 Actor 하나 | 같은 표현으로 양방향을 익혔을 때의 방향별 손실·이득, 연속 코스 완주 |
| 상승·하강 특화 정책 + 전환기 | 각 Actor는 같은 입력과 출력 순서를 사용. 전환기는 실제로 얻을 수 있는 깊이·신체 이력·속도 지령으로 선택 | 특화의 이득, 전환 실수, 행동 불연속, 전환을 포함한 전체 성능과 계산 시간 |

후속 학습 제안이다. 세 코스(상승·하강·상승→평탄면→하강)와 여러 높이를 처음부터 포함한다. 독립 상승/하강 슬롯을 확보해 상승 실패가 하강 표본 수를 결정하지 않게 한다. 특화 후보의 첫 진단에서는 시험기가 실제 방향에 맞는 정책을 선택했을 때의 성능도 표시한다. 최종 선발 대상인 특화 후보는 **자체 전환기를 포함해** 중간 reset 없이 끝까지 구동한다. 코스 ID·정답 단높이·미래 접촉은 배포 Actor와 전환기 입력에서 제외한다. 학습 때의 라우팅 지도용 지형 정보는 Critic·보상·전환기 정답으로만 격리한다. [관측·코스 설계](../bidirectional-pilot.md) · [첫발별 관측 결과](../lead-foot/README.md)

전환기는 전환 전후에 같은 센서 시계와 몸체 이력, 직전 **실행한** raw action, PD 지연 목표를 유지한다. 두 Actor 중 대기 중인 쪽도 이 실제 이력으로 호출할 수 있게 한다. 초기 제안은 세 번 연속 방향 판정이 안정될 때 바꾸고, 경계에서 판정이 흔들릴 때 현재 정책을 유지하는 것이다. 3회는 50 Hz에서 약 60 ms에 해당하는 설계값이다. 오선택·전환 지연·반복 전환·미전환과 동시점의 축별 목표각 차, 제한 적용 비율, 발 미끄럼, 무릎·발목 여유를 기록한다. 같은 전환·목표 제한 경로를 학습과 평가 양쪽에 적용한다. 방향 정답을 주는 진단에서만 우세하면 특화 쌍을 선발할 근거가 부족하다.

## 행동이 바뀌는 경로

1. **수집.** 20 ms마다 Actor가 신체 이력 768개와 깊이 인코더 특징 128개로 29개 평균 `μ`를 낸다. 처음에는 평균 Actor와 새 가치함수·축별 탐색 분산을 학습하고 인코더는 고정하는 비교안을 쓴다. 공개 가중치에서 초기화할 때는 개별 이용 조건을 확인한다. 독립 초기화 후보는 별도로 표시한다. 초기 `σ=0.05`는 기존 5 cm 상승에서 시험한 제안값이다. 같은 조건에서 0.05는 9/10, 0.15는 4/10이 상단에 도달했다. 하강에서의 최적 탐색 폭은 미측정이다. [탐색 대조](../exploration/README.md)
2. **명령 적용.** 현재 정책에서 샘플링한 `a = μ + σ ⊙ ε`와 29축 로그확률의 합을 저장한다. 각 축은 `q_target = sign × (q_default + scale × a)`로 매핑한다. 20 ms 목표각·변화율 제한 후 2 ms마다 `Kp(q_target−q)−Kd·dq`와 속도 방향별 토크 한계를 적용한다. 실제 관절각·속도·토크 한계를 넘는 후보는 폐기한다. 직전 raw 행동, 적용 목표, 요청·적용 토크와 수락/폐기 플래그를 따로 보존한다. 연구실 스키마가 보존한 관절 순서는 export 번들의 이름 배열로 고정했다. [MuJoCo 제어 코드](../../../../simulation/policy/rollout.py) · [무결성 검사](../../2026-12-10-stair-descent/data-integrity/README.md)
3. **Actor 갱신.** 같은 배치에서 `ρ = exp(log π_new(a|s) − log π_old(a|s))`를 계산해 PPO-Clip 목적 `mean(min(ρ A, clip(ρ,0.8,1.2) A))`를 최대화한다. 같은 상태에서 기대보다 나은 행동은 더 높은 확률을 얻을 수 있다. 예전에 출력한 관절각을 사후 수정해 학습 표본을 만드는 방식은 사용하지 않는다. Actor 평균·log σ, Critic과 허용한 인코더 파라미터만 최적화한다. Controller 게인·관절 제한은 이 갱신의 대상 밖이다. 각 전문가가 선택된 스텝에서는 해당 전문가의 행동 로그확률을 사용한다. 결정적 전환기를 잠근 파일럿과 지도학습으로 전환기를 바꾸는 실험을 분리해, 같은 rollout 안에서 수집 정책이 바뀌지 않게 한다. 전환 결정까지 확률적으로 함께 학습할 경우에는 경로 선택 로그확률을 포함한 별도 비교가 필요하다. [PPO-Clip 목적함수](https://spinningup.openai.com/en/latest/algorithms/ppo.html)
4. **가치와 종료.** 제안 보상의 12초 유한 과제는 `γ=1`, GAE `λ=0.95`를 첫 비교로 둔다. 남은 시간을 Critic에 제공한다. `δₜ = rₜ + γ · V(next) − V(sₜ)`에서 성공·실패·과제 기한 종료는 `V(next)=0`이다. 비종료 배치 절단은 마지막 유효 관측에서 bootstrap한다. 병렬 환경 reset을 넘어 advantage가 전달되지 않게 한다. 정책이 유발한 guard의 마지막 raw 행동은 실패 보상을 받는다. 첫 수집 전 형식 오류, 초기화 오류는 INVALID로 따로 집계한다. 낮은 단과 높은 단 사이에 12초가 같은 난도를 뜻하지 않으므로, 연속 코스 시간 예산은 두 구간과 평탄면을 기준으로 별도 고정한다. [보상 설정 및 재생](reward/README.md)

**행동 로그 검산.** 이미 실행한 5 cm 탐색 대조 20회의 실제 Gaussian 표본 4,801개에서 샘플과 이전 행동, 평균을 다시 계산했다. 평균 정책을 그대로 두고 재계산한 확률비의 최대 `|ρ−1|`은 2.14×10⁻¹⁴ 이하였다. 목표 위치 또는 변화율 제한이 한 축이라도 작동한 시점은 1,602개였다. 적용 각도를 역변환해 원래 행동으로 잘못 취급하면 로그확률이 최대 229.63 달라졌다. 새 가중치를 생성하지 않고도 어떤 값을 PPO 버퍼에 넣어야 하는지 기록에서 검증했다. [20회 실행별 검산](action-audit.csv) · [검산 코드](action_audit.py)

교정한 센서로 실제 수집한 340개 정지 과제에도 같은 보상 계수를 적용했다. 184개 완주와 156개 실패를 별도로 집계했고, 동일한 시드에서 센서 교정으로 결과가 양방향으로 바뀐 사례를 함께 보존했다. [교정 센서 보상 재생](reward/scalar-optics/README.md)

## 보상 변경과 모델 선정

보상식·가중치는 한 학습 실행 동안 버전과 해시로 고정한다. 실패 영상을 보고 특정 Action을 수동으로 정답으로 넣지 않는다. 변경 후보는 기존 수락 상태와 거부 직전 명령에서 우선 재생해 단별 진척, 단 건너뛰기, 발 끌기, 가만히 있기, 도착면 이탈을 구분하는지 확인한다. 실제 기록과 진단용 가상 사례를 분리한다. 각도 여유와 지지발 속도 비용, 하중·충격 비용은 연속적인 학습 신호이고 2 ms 하드 한계는 항상 같은 기준을 쓴다. 새 보상에서 이후 PPO 정책 성능이 실제로 좋아지는지는 동일 초기 가중치·동일 시드·동일 예산에서 한 항 또는 가중치만 바꿔 확인한다. [수식·실제 시점별 결과](reward/README.md)

- **예산.** 학습 시드 31001~31003을 후보별로 공유하고 총 환경 전이 수를 맞춘다. 예를 들어 한 후보에 시드당 1,228,800전이를 배정하면 특화 후보는 양 전문 정책·전환 미세조정의 합이 같은 예산을 사용한다. 전환기 라벨·추가 샘플과 GPU 시간도 공개한다. Actor에 대한 잠정 설정은 Adam 3×10⁻⁴, 배치당 5 epoch, 4 minibatch, target KL 0.01, gradient norm 상한 1이다. KL·PPO clip 비율·entropy·가치 설명분산·관절별 `σ`·물리적 목표 클리핑 비율을 방향과 전환 구간별로 기록한다. 평균 추적 지표와 보상 항이 개선돼도 구현 오류·무효 전이가 있으면 학습곡선을 성능 결과로 채택하지 않는다.
- **선택.** 같은 개발 시드·코스·높이·접근 조건을 모두 사용한다. 후보별·학습 시드별로 상승, 하강, 연속 코스의 엄격한 완주율을 각각 구한다. 코스 안에서는 평가 조건을 동일 비중으로 평균하고, 세 코스 중 가장 낮은 완주율을 1차 선발 기준으로 둔다. 동률이면 한계 종료·낙상·코스 이탈 빈도와 추론 시간, 전환 복잡도를 순서대로 비교한다. 모든 후보에 동일하게 수락된 물리 상태의 한계 위반 0건과 필수 로그 무결성을 요구한다. 2 ms에서 거부한 후보는 지우지 않고 실패로 센다. 처음부터 좌우 발을 정답으로 지정하지 않고 실제 좌·우 선행과 첫 단 미도달을 별도 집계한다.
- **불확실성.** 학습 시드별 수치를 보존하고 같은 출발 시드를 두 정책에서 짝지어 완주가 바뀐 횟수와 차이를 제시한다. 신뢰구간을 만들 때 동일 시드의 여러 조건은 묶어서 재표집한다. 근소한 차이의 구간이 0을 포함하면 우열 미확정으로 남긴다. 개발 자료에서 구조·체크포인트·전환기를 고른 다음 봉인 시드 42000~42029와 사전 고정한 미사용 조건을 한 번 연다. 거기서 후보를 다시 고르지 않는다. 선발한 결정적 정책 또는 전문가 두 개와 전환기 전체를 export해 같은 시계·스케일·한계로 MuJoCo 폐루프에서 검증한다. [평가 조건 초안](../reward/pilot.json)

## 내보내기 재현

**개발 PC 저장소 루트**, 기존 연구용 Python 환경에서 실행한 명령이다. 원본 Stair 파일 3개와 첫 실험의 `runs/` 원자료가 필요하다. 출력 경로는 새로 생성한다. 실제 보관 경로는 `runs/stair-policy-export-1210/release/g1-stair-mujoco-baseline.zip`이고 SHA-256은 [영수증](export-receipt.json)에 있다. GitHub에는 재생 코드와 증거 수치가 있다.

```bash
p=docs/experiments/2026-12-10-stair-rl-prep
out=$(mktemp -d)
py=/home/jsj/miniconda3/envs/g1-rpl-matched-mujoco/bin/python
model=/tmp/g1-stair-source-check
export OPENBLAS_NUM_THREADS=1
"$py" -s "$p/preflight/export_check.py" "$model" runs/matrix-1209 "$out/graphs"
"$py" -s "$p/policy-comparison/export_baseline.py" --model "$model" --graphs "$out/graphs" \
  --cohort up_original runs/matrix-1209 167 --cohort up_heights runs/height-prep-1210/height 40 \
  --cohort up_stop runs/landing-hold-1210/hold 30 --cohort down_heights runs/stair-descent-1210/descent 90 \
  --cohort down_delay runs/stair-descent-delay-1210/delay 20 --cohort down_expanded runs/stair-descent-expanded-1210/expanded 240 \
  --cohort up_approach runs/first-foot-approach-1210/ascent 7 --cohort down_approach runs/first-foot-approach-1210/descent 7 \
  --cohort corrected_down_heights runs/stair-optics-scalar-1210/down 90 --cohort corrected_down_60 runs/stair-optics-scalar-1210/down60 10 \
  --cohort corrected_up_arrival runs/stair-optics-scalar-1210/up 30 --cohort corrected_up_stop runs/stair-optics-scalar-1210/uphold 10 \
  --cohort corrected_down_factors runs/stair-optics-ext-1210/expanded 230 --cohort corrected_approach_up runs/stair-optics-ext-1210/phaseup 6 \
  --cohort corrected_approach_down runs/stair-optics-ext-1210/phasedown 6 --out "$out/validated"
"$py" -s "$p/policy-comparison/action_audit.py" runs/stair-exploration-1210 "$out/graphs/stair_mean.onnx" "$out/action-audit.csv"
```
