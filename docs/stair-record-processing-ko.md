<!-- Author: Codex (IIC) -->
# 저장한 깊이 기록으로 계단 치수 구하기

촬영 위치 한 곳에서 기체를 고정하고 저장한 `RUN_ID` 하나를 처리한다. 아래 명령은 모두 **G1 운영 컨테이너의 같은 Bash 셸**에서 실행한다. 원본 깊이 기록, 그 자세에서 실측한 기준점, 줄자로 잰 단별 치수를 준비한다. [깊이 기록 명령](operator-features-ko.md#record-depth)

## 1. 저장된 기록 확인

**G1 컨테이너 내부 · 새 셸이면 기록 이름을 다시 입력**

```bash
read -rp '처리할 기록 이름(RUN_ID): ' RUN_ID
DIR="/workspace/runs/$RUN_ID"
g1 camera replay --run "$RUN_ID"
```

`frame_count`는 읽은 프레임 수이고 `invalid_depth_fraction`은 전체 픽셀 중 깊이가 빠진 비율이다. 값이 1이면 이 기록에서 치수를 계산할 수 없다. 1보다 작아도 계단에 해당하는 부분이 보이는지는 다음 단계의 깊이 이미지로 확인한다.

## 2. 이 촬영 위치의 보정 만들기

현장 바닥을 원점 높이 `z=0`으로 잡고 `x`는 계단 진행 방향, `y`는 왼쪽, `z`는 위로 정한다. 아래 단계는 이 좌표계에서 실측한 점들을 사용한다. 같은 광학 프레임과 같은 위치·자세에서 만든 보정 파일이 이미 있으면 `CAL`에 그 절대경로를 지정하고 3단계로 간다.

**G1 컨테이너 내부 · 첫 깊이 프레임을 원래 크기의 PNG로 열 수 있게 저장**

```bash
g1 stairs calibrate --run "$RUN_ID"
```

출력된 `pixels-번호.png`를 원래 크기로 열어 현장에서 실측한 각 기준점의 열 `u`와 행 `v`를 읽는다. 왼쪽 위 픽셀은 (0, 0)이다. 정면 사진은 같은 지점을 식별할 때 참고하고, 픽셀 좌표는 **깊이 PNG**에서 읽는다. 기준점에는 서로 일직선에 놓이지 않은 `fit` 점 3개 이상, 검증용으로 따로 실측한 `check` 점 1개 이상이 필요하다. 현장에서 대응점을 확보하지 못했다면 줄자로 잰 치수와 깊이 기록을 보관하고, 같은 촬영 자세의 실측 보정을 확보한 뒤 계산한다. [PNG 열기와 기준점 선택 예시](stair-analysis.md#calibrate)

**G1 컨테이너 내부 · 기준점 입력**

```bash
read -rp 'PNG 생성 시 출력된 frame_number: ' FRAME
PAIRS="$DIR/points-$FRAME.csv"
( set -C; { echo 'use,u,v,x_m,y_m,z_m'; cat; } > "$PAIRS" )
```

명령이 입력을 기다리면 점마다 `fit,u,v,x_m,y_m,z_m` 또는 `check,u,v,x_m,y_m,z_m` 한 줄을 입력한다. `u,v`는 정수 픽셀, `x_m,y_m,z_m`는 줄자 등으로 측정한 현장 좌표(미터)로 바꾼다. 마지막 줄에서 Enter를 누르고 빈 줄에서 Ctrl+D로 마친다. 이미 파일이 있으면 기존 CSV를 열어 내용을 확인한다.

**G1 컨테이너 내부 · 바닥 높이를 0 m로 실측한 좌표계의 보정 생성**

```bash
CAL="$DIR/measured-calibration.json"
g1 stairs calibrate --run "$RUN_ID" --frame-number "$FRAME" \
  --points "$PAIRS" --ground-z-m 0 --output "$CAL"
```

`check_points`의 `error_m`는 별도로 남겨 둔 점의 실측 위치와 변환 후 위치 사이 거리다. 이 오차가 구분하려는 단차에 비해 크면 픽셀과 현장 좌표를 다시 맞추고 새 출력 파일명으로 보정한다.

## 3. 치수 계산과 결과 확인

**G1 컨테이너 내부 · 첫 프레임 측정 후 표와 평면도 보기**

```bash
g1 stairs measure --run "$RUN_ID" --calibration "$CAL"
g1 stairs view --run "$RUN_ID" --map
```

기본값은 첫 프레임이다. 정지한 기록 전체를 조사하려면 **최초 계산 시** 첫 명령에 `--all-frames`를 추가한다. 이미 `geometry/`가 있으면 두 번째 명령으로 저장 결과를 다시 연다. 사용한 보정과 계산 설정은 `$DIR/geometry/manifest.json`, 프레임별 치수는 `$DIR/geometry/stairs.jsonl`에 있다.

| 무엇을 확인하나 | 읽는 방법 |
| --- | --- |
| 단높이 | 표의 **단높이**(cm)를 같은 단의 실측 수직 높이와 비교한다. JSON의 `riser_height_m`는 미터다. |
| 앞 모서리 사이 수평거리 | 연속 계단이 검출되면 `stair_flights`의 `median_going_m`을 현장에서 잰 앞 모서리 간 수평거리의 중앙값과 비교한다. `tread_depth_m`은 한 디딤면의 앞뒤 깊이다. |
| 미확인 치수 | 표의 `--`, JSON의 `null`은 경계를 확인하지 못한 치수다. 해당 단은 미확인으로 표시하고 다른 위치의 기록이나 현장 실측으로 보완한다. |

시뮬레이터에 옮길 때는 단 번호별 실측 높이와 앞 모서리 간격, 단수, 유효 폭, 계단참 길이를 먼저 입력 자료로 정리한다. 추정값을 함께 쓸 때는 `RUN_ID`, `frame_number`, 실측값·추정값·절대오차를 같은 단끼리 남긴다. 시뮬레이션에서도 현장과 같은 위치·방향·카메라 높이에서 첫 단 모서리가 어디까지 보이는지 원본 깊이 영상과 비교한다. [치수 정의·판독·재처리 상세 안내](stair-analysis.md)
