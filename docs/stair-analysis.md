<!-- Author: Codex (IIC) -->
# 헤드 D435i로 계단 치수 측정하기

`g1 stairs measure`는 정지한 G1-EDU에서 기록한 깊이 영상으로 각 수평면의 높이, 단차, 디딤면 깊이와 폭을 미터 단위로 추정한다. `g1 stairs assess`는 같은 깊이 프레임에서 발을 놓을 수 있는 후보와 입력한 도달 조건을 검사한다. 두 명령 모두 저장된 파일만 읽어 계산한다.

<a id="data"></a>

## 계단을 바라볼 때 수집할 데이터

머리 D435i의 깊이 수신은 실기체에서 확인했다. PC2에서는 11월 30일 640×480 `16UC1` 프레임 82장을 4초간 받았고, 12월 1일에는 Unitree 전방 RGB와 D435i 깊이를 모두 받았다. 계단 측정 단계에서는 기체를 정지시키고 같은 단에 대해 **저장한 원본 깊이에서 추정한 치수와 줄자로 잰 치수**를 대조한다. [날짜별 카메라 현장 기록](camera-check.md#field)

| 수집할 것 | 현재 실기체 기록기에서 얻는 곳 | 확인할 내용 |
| --- | --- | --- |
| 원본 깊이 | `depth/frames/000000.npy`부터 프레임별 2차원 `uint16` 배열 | 픽셀값은 카메라 광축 방향의 깊이를 나타낸다. `깊이(m) = 픽셀값 × depth_scale_m`. 0은 결측이다. |
| 내부 파라미터와 단위 | `depth/manifest.json`의 `intrinsics`, `depth_scale_m`, `frame_id` | 해상도, 초점거리, 주점과 왜곡 정보로 각 픽셀을 광학 좌표의 3차원 점으로 복원한다. USB 경로는 연결한 장치에서 단위를 읽는다. ROS 경로는 발행기의 단위와 정류된 깊이의 CameraInfo를 확인한다. |
| 촬영 시각·순서 | `depth/frames.jsonl` | USB는 장치 프레임 번호·시각과 시계 종류, PC2 수신 시각을 남긴다. ROS는 헤더 시각, 수신 시각, 기록기가 붙인 순번을 남긴다. 서로 다른 시계의 시각을 그대로 빼지 않는다. |
| 촬영 자세와 기준 바닥 | 해당 자세에서 만든 보정 JSON | 광학 좌표의 점을 바닥 기준 좌표로 바꿔야 수직 높이를 구할 수 있다. 실기체에서 이 변환은 별도 실측한다. 보정 파일을 지정한 경우에만 깊이 기록에 함께 복사된다. |
| 독립 실측값 | 실험자가 별도 기록 | 같은 단에 번호를 붙여 **단높이, 디딤판 앞뒤 깊이, 좌우 폭**을 줄자로 잰다. 촬영 방향·자세, 실제로 보인 모서리, 가림 여부와 프레임 번호를 연결한다. RGB 참고 사진을 찍는다면 같은 단이 식별되게 남긴다. |

계단 모서리가 가려졌다면 전체 프레임의 유효 픽셀 비율이 높아도 단높이를 확정할 수 없다. 같은 위치에서 첫 단 앞의 바닥과 첫째·둘째 디딤면을 함께 확인한다. 위치나 카메라 자세가 바뀌면 해당 자세의 보정값을 사용한다.

<a id="live"></a>

## 1. 입력 품질과 비교 조건

`frame_count`, `invalid_depth_fraction`, `min_depth_m`, `max_depth_m`로 유효 깊이가 들어왔는지 확인한다. `invalid_depth_fraction=1`이면 모든 픽셀이 결측이다. 이후 단계에서 쓰는 `source_frame`은 이 manifest의 `frame_id`다.

단높이는 인접한 두 면을 바닥 기준으로 변환한 뒤 수직 높이 차이로 계산한다. 보행 중에는 프레임별 기체 자세와 카메라 장착 변환, 시각 동기화가 필요하다.

MuJoCo의 관측용 RGB와 광축 깊이, 촬영 자세와 내부 보정값을 대응시킨다. 정책용 전처리 영상은 별도 이력이다. 장면 설계 치수는 `result.json`의 `course`에 있다. [MuJoCo 데이터](sim/stair-data.md) · [실기 데이터](real/stair-data.md)

## 2. 실측한 깊이 광학 좌표 → 중력 좌표 변환 준비하기

측정기는 `p_중력 = rotation × p_광학 + translation_m`을 적용한다. 깊이 광학 좌표는 오른쪽·아래·전방 순서다. 현장 좌표는 **x가 계단 진행 방향, y가 왼쪽, z가 위**가 되도록 잡는다. 단이 x축과 비스듬하면 x·y 방향으로 구한 폭과 깊이가 실제 디딤면의 폭·깊이와 달라진다. [RealSense 투영과 좌표 규약](https://dev.realsenseai.com/docs/projection-in-realsense-sdk-2-0/)

1. 기준 바닥에 원점과 계단 진행 방향을 표시하고 수평·수직을 실측한다. 바닥을 `z=0`으로 정의했다면 `ground_z_m`은 `0`이다. 영상에 보이는 기준점들의 현장 좌표를 미터로 측정한다. 서로 한 직선에 놓이지 않게 분산하고 가능하면 높이와 거리도 다르게 한다.
2. 같은 고정 자세에서 기준점의 **깊이 영상** 픽셀과 유효 깊이를 대응시킨다. 같은 프로필의 `intrinsics` 및 `depth_scale_m`로 공식 SDK `rs2_deproject_pixel_to_point`를 적용하면 각 기준점의 광학 좌표가 나온다. 깊이값 `0`, 가려진 점, 모서리에서 전경·배경 깊이가 섞이는 점은 제외한다.
3. 대응점 3개 이상으로 두 점군 사이의 강체변환을 구한다. 예를 들어 두 점군의 중심을 뺀 뒤 SVD로 회전 `R`을 적합하고 `det(R)=+1`을 확인한다. 이동은 `t = 현장 좌표 중심 − R × 광학 좌표 중심`이다. 독립적인 기준점과 바닥을 남겨서 변환 방향, 바닥의 높이·기울기, 줄자로 잰 단차·폭과의 오차를 확인한다. 실험에 필요한 정밀도를 충족한 자세에서만 이 보정을 재사용한다.
4. [보정 JSON 형식](../config/calibration.example.json)의 `source_frame`, `frame_id`, `rotation`, `translation_m`, `ground_z_m`에 얻은 값을 넣는다. `translation_m`은 현장 좌표에서의 광학 중심 위치다. 예제의 카메라 높이·회전은 서식 설명용이다. `ground_z_m`을 모르면 필드를 생략할 수 있으며 첫 단의 바닥 기준 높이도 미확정으로 남는다.

<a id="calibrate"></a>

### 한 프레임의 실측 대응점으로 보정 파일 만들기

기준점 CSV의 열은 `use,u,v,x_m,y_m,z_m`다. 원본 깊이 영상의 오른쪽이 열 u의 증가 방향이고 아래가 행 v의 증가 방향이다. 같은 프레임에서 일직선상에 있지 않은 적합점(`fit`) 3개 이상과 독립 검증점(`check`) 1개 이상을 사용한다. 영상 표시용 PNG와 원본 Z16의 프레임 번호가 일치해야 한다.

`fit_rmse_m`은 적합에 사용한 점들의 위치 오차를 제곱해 평균을 구한 뒤 제곱근을 취한 값이다(미터). `check_points`에서는 적합에 쓰지 않은 각 점의 예측 좌표 `estimated_m`, 실측 좌표 `surveyed_m`, 두 점 사이 거리 `error_m`를 직접 비교한다. 허용 오차를 넘거나 기준 바닥과 진행 방향이 일치하지 않으면 대응점과 카메라 자세를 확인한다.

## 3. 치수 계산과 판독

프레임별 결과는 `geometry/stairs.jsonl`, 사용한 보정과 옵션은 `geometry/manifest.json`에 저장한다. 평면도는 진행 방향이 위쪽이다.

| 출력 | 읽는 법 |
| --- | --- |
| `status`, `ground_observed`, `treads` | `surfaces_observed`는 하나 이상의 수평면 후보를 찾았다는 뜻이다. 바닥만 보여도 이 상태가 나오며 `treads`는 빈 배열일 수 있다. 책상 등 다른 수평면도 후보에 포함될 수 있다. `no_horizontal_surfaces`는 후보가 없다는 뜻이다. |
| `z_m`, `height_above_reference_ground_m` | 각각 면 높이의 중앙값과 입력한 기준 바닥 높이와의 차이다. 기준 바닥 높이를 입력해도 실제 바닥 관측 여부는 `ground_observed`로 따로 확인한다. |
| `riser_height_m`, `signed_height_change_m`, `riser_status` | `riser_height_m`은 추정 단차의 절댓값이다. 부호 있는 변화량은 진행 방향으로 다음 면이 높아지면 양수다. 첫 면 바로 앞에서 바닥을 관측하면 `estimated_from_ground`, 인접한 두 면의 경계 근거가 있으면 `estimated_common_boundary`, 근거가 부족하면 `boundary_unconfirmed`와 `null`이 나온다. |
| `tread_depth_m`, `width_m`, `edges` | 앞·뒤 두 경계를 추정한 경우에만 깊이, 좌·우 두 경계를 추정한 경우에만 폭이 나온다. 예를 들어 `width_m: null`은 폭 미확정이다. `edges`는 방향별 `observed_transition` 또는 `unconfirmed`, 위치와 근거 샘플 수를 남긴다. |
| `observed_tread_depth_span_m`, `observed_width_span_m`, `observed_cells` | 관측된 점들의 x·y 범위와 관측된 격자 좌표다. 격자는 원점 `(0,0)`에서 시작하며 셀 `(i,j)`의 중심은 `((i+0.5)×grid_m, (j+0.5)×grid_m)`이다. 두 끝 사이에 결측 구멍이 있을 수 있다. |
| `dimension_status`, `height_mad_m`, `horizontal_sample_count` | 깊이와 폭이 모두 나왔으면 `edge_estimates`, 한 축이라도 미확정이면 `partial_boundaries`다. 높이의 중앙절대편차와 수평 샘플 수는 관측 품질을 살피는 값이다. 미터 단위 MAD는 측정 정확도나 보행 성공 확률을 나타내지는 않는다. |

기본값은 격자 변 `--grid-m 0.025`(2.5 cm), 높이 묶음 허용차 `--height-tolerance-m 0.018`(1.8 cm), 연결 성분 최소 표본 `--min-samples 45`다. 구현은 행·열 이웃의 기울기 기준 12°와 높이 허용분을 적용하고, 같은 높이대에서 연결되고 5개 이상의 격자를 차지하는 면을 추출한다. 각 끝의 경계 위치에는 적어도 5개의 전이 근거와 모서리 방향으로 분포한 관측이 필요하다. 이 값들은 영상 분석용이며 G1의 허용 단차·최대 경사 사양과 별개다. 한쪽 끝이 가려지면 자세와 시야를 바꾼 별도 정지 기록으로 확인한다. [측정 구현](../src/g1stairs/geometry/surfaces.py) · [합성 계단·가림·결측 회귀시험](../src/g1stairs/geometry/test_geometry.py)

현장 정확도를 확인할 때는 같은 단의 높이·깊이·폭을 줄자로 따로 재고, 프레임 번호와 함께 각 축의 추정값·실측값·절대오차를 기록한다. 경계 부족으로 나온 `null`은 치수 오차 평균에서 빼고, 전체 단 중 몇 단에서 측정할 수 있었는지 함께 기록한다. 현재 이 저장소에는 연구실 G1에서 실측값과 대조한 계단 오차 기록이 없다.

## 연속 계단과 단 경계 간격 판독

Pérez-Yus 등의 연구는 수평면 후보를 연결하고 연속 단 경계 사이의 수평 거리를 측정한다. 이 프로젝트는 보정한 계단 진행축에서 높이가 다른 두 면의 경계 근거와 경계 주변의 공통 관측 셀을 확인한다. 높이가 한 방향으로 변하는 면 세 개 이상이 갈림길 없이 연결되면 `stair_flights`에 면 번호, 오르막·내리막 방향, 연결 근거를 기록한다. 앞 단 또는 다음 단에 경계 근거가 있어야 하며 가려진 중간 단은 건너뛰지 않는다. 프로젝트에서 이 방법을 격자와 중앙값으로 구현했다. [CVIU 논문 §4](https://webdiis.unizar.es/~glopez/papers/Perez-YusCVIU2017.pdf) · [저자들의 면 연결 코드](https://github.com/aperezyus/stairs_detection/blob/0a8a6272a9916444a4bda19c167f5a912f42c65f/src/stair/current_scene_stair.cpp#L107-L190) · [저자들의 치수 계산 코드](https://github.com/aperezyus/stairs_detection/blob/0a8a6272a9916444a4bda19c167f5a912f42c65f/src/stair/stair_classes.cpp#L300-L365)

`median_riser_height_m`은 연결된 단차의 중앙값이다. `median_going_m`은 연속으로 관측한 단 경계 사이의 수평 간격의 중앙값이다. 디딤면의 물리적 앞뒤 깊이는 그 면의 `tread_depth_m`에서 확인한다. 돌출된 코나 가려진 모서리가 있으면 두 값의 의미가 달라진다. 각 중앙값에는 사용한 표본 수와 중앙절대편차가 함께 나온다. 수평면 하나만 관측하면 해당 면의 정보는 남고 `stair_flights`는 비어 있다.

## 저장된 면에서 한 발의 지지와 도달 검사

Griffin 등은 후보 발바닥과 관측한 평면의 겹침을 이용해 휴머노이드의 발 디딤 후보를 평가했다. 이 프로젝트는 측정한 발 외곽을 감싸는 직사각형을 사용한다. 발의 방향, 가장자리 여유, 위치·방향 오차를 적용한 뒤 직사각형이 걸치는 **모든 격자**가 그 수평면에서 관측됐는지 검사한다. 가려진 내부 구멍을 메우지 않는다. 후보 좌표는 발바닥 외접 직사각형의 중심이다. 실제 로봇에 적용할 때는 해당 발과 장착물의 외곽, 보정 오차와 착지 오차를 직접 확인한다. [IEEE Humanoids 논문](https://arxiv.org/abs/1907.08673) · [IHMC 저자들의 발바닥·평면 교차 코드](https://github.com/ihmcrobotics/ihmc-open-robotics-software/blob/4ffac8d49f68425ff89324b2e7402a0e5c9b8d91/ihmc-footstep-planning/src/main/java/us/ihmc/footstepPlanning/graphSearch/footstepSnapping/FootstepNodeSnappingTools.java#L28-L48) · [Unitree G1 공식 모델](https://github.com/unitreerobotics/unitree_ros/tree/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/g1_description)

기본은 첫 측정 프레임에서 관측 셀 중심들을 검사한다. 특정 프레임은 `--frame-number N`, 원하는 발 중심은 `--candidate-xy X Y`로 지정한다. 좌표는 측정 때의 중력 좌표계, 발 방향은 +x에서 +y 쪽으로 잰 각도다. 결과는 JSON으로 표준 출력에 나온다. 도달까지 검사할 경우 같은 프레임에서 구한 지지발 중심·방향 `--stance-pose X Y Z YAW_DEG`와 `--max-rise-m`, `--max-drop-m`, `--max-horizontal-reach-m`, `--max-yaw-change-deg`, `--height-uncertainty-m`을 함께 지정한다. 도달 한계에는 현재 구성과 보행 제어기에서 검증한 값을 쓴다.

| 결과 | 의미 |
| --- | --- |
| `support_observed` | 입력한 발 전체와 여유가 관측 격자에 들어간다. |
| `support_and_reach_within_envelope` | 해당 후보에서 지지와 입력한 거리·승강·회전 조건을 모두 통과했다. |
| `outside_measured_envelope`, `outside_reach_envelope` | 입력한 발 또는 후보가 관측된 경계나 지정한 도달 한계를 벗어났다. |
| `unknown` | 측정 근거나 후보 영역의 관측이 부족하다. |

`flight_membership`은 후보 면이 관측한 연속 계단에 속하는지 표시한다. 먼 쪽 경계가 보이지 않아도 발 주변 한 셀 너비까지 연속으로 관측되면 그 내부에서 지지를 평가한다. 격자보다 작은 구멍, 재질의 강도와 마찰을 깊이값만으로 확인할 수는 없다.

단차 15 cm, 경계 간격 35 cm인 합성 4단 계단을 기록 파일에서 재생했을 때 중앙값은 각각 14.99 cm와 34.98 cm였다. 완전히 결측인 깊이 프레임에서는 계단과 지지 후보가 모두 0개였다. 실계단 치수 정확도는 독립 실측과 대조해야 한다.

`robot_climbability`는 `unknown`이다. 한 발의 후보 판정은 입력한 프레임·자세·격자 해상도에서 유효하다. G1의 실제 연속 등반에는 스윙 중 발끝·정강이 충돌, 역기구학, 지지 전환과 균형 및 고수준 제어기의 수행 가능성을 추가로 검증해야 한다.
