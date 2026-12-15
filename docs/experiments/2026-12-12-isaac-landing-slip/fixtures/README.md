<!-- Author: Codex (IIC) -->
# 발바닥 표식으로 확인한 9mm 미끄럼 기준

Isaac Sim 5.1의 별도 PhysX 장면에서 정지된 디딤면 위 강체를 2ms마다 측정했다. 평평한 발바닥에는 네 귀퉁이 표식을, 원형 접촉체에는 원주 방향 영구 표식 1,440개를 두었다. 한 구간의 시작과 끝에 같은 표식의 수평 이동량을 비교했다. 구르는 접촉체에서는 다음 구간에 다른 표식이 지면에 올 수 있다. 35N 이상 지지하는 구간에 기존 속도 0.06m/s, 연속 20ms, 연속 9mm, 1초 초과 거리 13mm 기준을 동일하게 적용했다. 아래 숫자는 좌우 대칭 방향을 포함한 시행 수다.

| 실험 | 표식상 실패 / 전체 | 기존 직전 속도 FP / FN | 충돌 후 속도 FP / FN | 같은 접촉 물질점 변위 FP / FN |
|---|---:|---:|---:|---:|
| 정지·수직 착지·제동 착지·구름·6/8/10/12mm 슬라이드·느린 장거리 슬라이드 | 6 / 18 | 0 / 0 | 0 / 0 | 0 / 0 |
| 13cm 높이 자유 착지. 초기 수평 속도 1.350~2.400m/s, 0.025m/s 간격 | 52 / 86 | 2 / 0 | 0 / 0 | 0 / 0 |
| 13cm 높이 1.25m/s 착지 직후 하중을 받으며 8ms 수평 이동. 지령 속도 0.750~1.050m/s | 27 / 50 | 11 / 0 | 0 / 27 | 0 / 0 |
| 전체 | 85 / 154 | 13 / 0 | 0 / 27 | 0 / 0 |

FP는 표식이 허용치 안인데 검출기가 실패 처리한 시행 수이고, FN은 표식이 초과했는데 통과 처리한 시행 수다. 분모는 각각 표식상 정상 69회와 실패 85회다. 자유 착지의 오검출 두 건은 연속 시간 초과였다. 착지 직후 이동 실험에서 기존 값 9.100mm인 양의 방향 사례의 표식과 물질점 변위는 모두 8.402mm였다. 표식 이동량이 9.802mm인 사례에서는 물질점 변위가 9.802mm, 충돌 후 속도 적분은 7.603mm였다. 세 실험에서 물질점과 표식의 연속 거리 최댓값 차이는 0.00126mm 이하였다. 구름 시험에서는 물체 중심이 139.57mm 이동했으나 지지 중 표식이 지면을 따라 이동한 누적량은 0.0323mm였다.

## 실제 G1 기존 궤적

5cm 상승·26cm 디딤면의 기존 미끄럼 종료 94건에서 발마다 고정된 Unitree USD 충돌 형상을 사용했다. 발에는 상자 1개와 반경 5mm 구형 접촉부 5개가 있다. 상자 8개 꼭짓점과 각 구체에 고정된 3,072개 표식 중, 해당 디딤면 위에 있고 가장 낮은 표식과 높이 차가 1mm 이내인 각 형상의 최저 표식을 추적했다. 하중·접촉 대상·발 자세는 원본 500Hz 기록에서 읽었다. 표식 위치는 USD 형상과 발 자세에서 구했다.

기존 종료 구간 365틱의 9mm 경계에서 모든 후보 표식의 누적 거리 범위가 9mm를 넘은 시행이 56건, 모두 이내인 시행이 34건, 경계 양쪽에 걸친 시행이 4건이었다. 구분 가능한 90건에서 접촉 물질점 변위는 56건을 모두 검출하고 34건을 통과시켰다. 직전 속도는 34건 중 28건을 과다 검출했다. 충돌 후 속도는 56건 중 5건을 놓쳤고 34건 중 1건을 과다 검출했다. 이 비교는 해당 94건에서 **기존 연속 구간의 거리 기준**만 평가한다. 종료 뒤의 주행 결과와 실제 로봇의 접촉 오차는 별도 검증 대상이다.

- 265번째 주행의 왼발 표식 이동은 5.8035~5.8149mm, 같은 접촉 물질점은 5.8033mm, 직전 속도 적분은 9.0881mm였다.
- 259번째 주행의 오른발 표식은 9.06159mm, 같은 접촉 물질점은 9.06156mm, 충돌 후 속도 적분은 8.62498mm였다.

## 재현

Isaac GPU 컨테이너의 저장소 루트에서 아래 명령을 실행한다. 각 출력 디렉터리는 새로운 디렉터리를 사용한다. 물리 케이스별 측정값은 [CSV](physical-fixture-metrics.csv), 세 실험의 원시 파일 경로·SHA-256·크기와 오차는 [요약](summary.json), 94개 G1 구간별 표식 범위와 원본 식별자는 [G1 표식 결과](g1-marker-check.json)에 있다.

```bash
export PYTHONPATH="$PWD"
out=/workspace/runs/g1-slip-fixture-repeat
/isaac-sim/python.sh -m simulation.isaaclab.stair_slip_physical_fixture --out "$out/base"
/isaac-sim/python.sh -m simulation.isaaclab.stair_slip_physical_fixture --touchdown-sweep --out "$out/touchdown"
/isaac-sim/python.sh -m simulation.isaaclab.stair_slip_physical_fixture --touchdown-stroke-sweep --out "$out/stroke"
```

아래 명령은 같은 Isaac 컨테이너의 원본 주행·94개 추출 자료·핀 고정된 Unitree USD를 사용해 표식 결과를 다시 계산한다.

```bash
study=/workspace/runs/isaac-g1-official-stair-ft-v1/slip-contact-study
scripts=docs/experiments/2026-12-12-isaac-landing-slip/fixtures
/isaac-sim/python.sh "$scripts/export_sole_geometry.py" --out "$study"
OPENBLAS_NUM_THREADS=1 /isaac-sim/python.sh "$scripts/score_sole_markers.py" "$study"
```
