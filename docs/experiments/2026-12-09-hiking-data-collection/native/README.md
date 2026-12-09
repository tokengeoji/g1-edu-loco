<!-- Author: Codex (IIC) -->
# InstinctMJ 공개 PT 원본 신호 수집

2026-12-10 KST 개발 PC의 네트워크 차단 Docker에서 `model_57000.pt`로 세 조건을 재생했다. 원본 Play 초기화, 이름을 지정한 정면 상승 타일, 같은 타일에서 reset 위치 목표만 현재 관절각으로 채우는 조건이다. 마지막 두 조건은 seed 42다. 타일 단면과 첫 지령은 각 실행의 `diagnostic.json`에 있다. 환경, 지형 선택과 초기화 방법, 가중치 출처는 이전 실험과 같다. [이전 실행과 설정](../../2026-12-09-hiking-reproduction/native/README.md) · [모델 SHA와 아키텍처](../../2026-12-09-hiking-reproduction/model-audit.md)

## 결과

조건마다 유효 재생 1회와 무효 시도 1회를 보존했다. 세 유효 재생은 모두 물리 한계로 종료했다. 최초 시도 3건은 시뮬레이션 설정 중 GPU 카메라 시각 텐서를 NumPy로 직접 읽은 계측 오류로 정책을 0회 호출했다. `invalid-camera-*` 폴더에 traceback과 종료 보고서가 있다. `source/invalid-camera-to-retry.diff`에는 재시도 때의 코드 차이가 있다. [6건 결과 CSV](trials.csv) · [전체 원자료 보관 형식](../dataset.md)

| 조건 | 카메라 갱신 / 정책이 사용한 고유 영상 | 추론 / 수락한 물리 스텝 | 종료 원인 |
|---|---:|---:|---|
| 원본 Play, `perlin_rough` | 3 / 1 | 1 / 0 | t=0에서 왼쪽 무릎의 지연 목표 변화 −0.669000 rad, 허용 ±0.400 rad |
| 지정 상승 계단, seed 42 | 3 / 1 | 1 / 0 | 같은 왼쪽 무릎. 해당 축 action −0.984365 → 요청 0.323821 rad → reset 큐 항의 목표 0 rad. 실제 관절은 0.669000 rad였고 그 후보로 계산된 PD 토크는 −66.296850 N·m |
| 같은 계단, reset 목표 초기화 | 4 / 1 | 2 / 4 | t=0.020 s 왼쪽 발목 roll action 0.650157 → 요청 0.285144 rad가 +0.261800 rad 상한 초과. 그 시점 실제 각도 0.019255 rad, 각속도 2.218786 rad/s. 왼발 링크 높이 −2.378 mm, 오른발 +1.004 mm 변동. 접촉 0건 |

세 조건 모두 t=0의 센서 갱신 3행 중 마지막 행 2를 실제 정책이 사용했다. 8개 depth 슬롯 전부 이 한 행으로 채워졌다. reset 초기화 조건에서는 t=0.020 s에 새 카메라 영상(행 3)을 기록했으나, 같은 시각 정책의 선택 슬롯은 0, 5, …, 35였고 여기에는 여전히 행 2가 들어 있었다. 그 결과 두 번째 정책 호출에서도 같은 영상이 입력됐다.

seed 42의 이전 재생과 전체 공통 신호를 비교했다. reset 목표 초기화 조건은 4스텝의 관절·토크·링크 자세·행동까지 배열값이 일치했다. 원래 reset의 계단 조건에서 입력·초기 상태·종료 관절·종료 시각이 일치했고 action 최대 절대차는 4.77×10⁻⁷, 요청 목표는 2.38×10⁻⁷ rad, 지연 목표는 7.45×10⁻⁸ rad였다. 무작위 seed의 원본 Play에 대해서는 동일 초기상태 반복 대조를 할 수 없다.

지정 계단의 첫 거부 표본은 Git에서 바로 읽을 수 있다. 원본 광선·마스크·깊이, 전처리 영상, 선택된 촬영 ID, 5,376차원 실제 정책 관측, encoder 입력과 128개 특징, 896개 actor 입력과 29개 출력, 요청·지연 목표, 토크, 관절 순서와 거부 이벤트를 담았다. `np.load(path, allow_pickle=False)`로 연다. [첫 거부 표본 NPZ, 30,540바이트](stairs-first-rejection.npz) · [생성·대조 코드](verify.py)

## 파일과 시간 정렬

전체 자료의 식별자는 묶음 안의 상대 디렉터리 경로다. 유효한 세 재생에서는 그 디렉터리의 마지막 이름이 episode ID다. `trace.npz`와 `native-signals.npz`에도 같은 ID가 들어 있다. 모든 시각은 저자 MJWarp 환경의 시뮬레이션 초 단위다. actor와 관절 목표가 발생했어도 해당 후보를 적분하기 전에 검사기가 종료할 수 있다.

| 단계 | 파일과 필드 | 자료의 의미 |
|---|---|---|
| 환경·한계·종료 | `diagnostic.json`, `joints.json` | 로드 시 검산한 파일별 SHA-256, 인자, 관절 순서, reset 전후 목표와 위치, 지령과 목표, 실제 지형 단면, 제한 파일 해시·검사 시각·관절·한계·위반 값 |
| 카메라 | `native-signals.npz`의 `capture_time_s`, `camera_frame`, `camera_K`, `camera_world_xyz_m`, `camera_world_quat_wxyz` | 각 실제 갱신의 시간과 내부·외부 파라미터. setup/reset에 같은 시각이 여러 번 나올 수 있어 0부터 증가하는 **배열 행 번호**로 촬영을 식별 |
| Depth 원본·전처리 | `ray_distance_m`, `invalid_rays`, `raw_depth_m`, `processed_depth` | 광선별 거리와 음수 미검출 마스크, 카메라가 방출한 36×64 축방향 미터 영상(저자 최대거리 처리 포함), 저자 파이프라인을 통과한 18×32 영상 |
| Depth 이력 | `sensor_history`, `sensor_history_capture_ids`, `policy_term_capture_ids`, `policy_term_selected_slots`, `policy_term_delay_frames`, `policy_term_depth_image` | 갱신 시점의 37장 버퍼, 각 버퍼 칸의 실제 촬영 행, 추론 시 선택된 8개 촬영 행과 슬롯·지연·픽셀. 초기 패딩은 같은 촬영 행을 참조 |
| 신체 관측 | `policy_term_base_ang_vel/projected_gravity/velocity_commands/joint_pos/joint_vel/actions`, `policy_term_time_s`; `trace.npz/policy_observation` | 관측 관리자의 처리 직전 항별 값과 평가 시각. 공개 PT에 주어진 5,376개 값의 앞 768개가 항별 8프레임 이력이고 뒤 4,608개가 깊이 이력 |
| 신경망 | `encoder_input`, `depth_embedding`, `actor_input`, `actor_output`; `trace.npz/policy_time_s, raw_action` | 동일 시각 실제 PT 모듈의 정규화된 encoder 입력, CNN 출력 128개, MoE 입력 896개, 출력 29개와 재생 루프가 받은 행동 |
| Action 변환 | `native-signals.npz/scaled_target_before_clip_rad, scaled_target_after_clip_rad, encoder_bias_rad` | 활성 native action term이 행동에 scale과 offset을 적용한 값, clip 단계 뒤의 값, 관절 encoder bias. 마지막 두 벡터의 차가 robot 위치 요청이다. `native-signals.json/action_target_names`가 action 축 순서다 |
| 관절 명령·토크 | `trace.npz/request_rad, delayed_rad, delayed_source_physics_step, pre_q_rad, pre_dq_rad_s`; `native-signals.npz/requested_pd_torque_nm, native_capped_pd_torque_nm, delayed_velocity_rad_s, target_velocity_rad_s, target_feedforward_nm` | 모든 후보의 요청과 지연 큐가 선택한 목표, 수락 검사 전 관절 상태, 실제 게인·속도·활성 위치로 계산한 PD 토크와 모델 자체 힘 한도 적용값. 안전 검사기는 위반 목표를 폐기한다 |
| 적분·링크 | `before/after_time_s, qpos, qvel, actuator_force_nm, world_angular_linear_velocity`(각 이름에 `before_` 또는 `after_` 접두어); `trace.npz`의 `before/after_link_xyz_m, link_quat_wxyz` | Warp 상태·실제 관절 구동력, 몸통·왼발·오른발 순 세계 좌표 자세와 각속도/선속도. 수락·적분한 경우에만 after 행이 생긴다 |
| 접촉 | `before/after_foot_contact`, 같은 접두어의 `contact_sample, contact_geom_ids, contact_gap_m, contact_position_m, contact_frame, contact_wrench_contact_frame` | 접촉이 속한 전/후 상태의 행 번호, geom 쌍, 간극, 세계 위치, 접촉 좌표계, 그 좌표계의 힘·모멘트. 발 링크의 geom이 현재 솔버 접촉 목록에 있으면 해당 발이 true다. 상태의 적분 직후 접촉은 그 스텝의 마지막 충돌 평가에서 온다 |
| 좌표 규약 | `native-signals.json`, `joints.json`, `diagnostic.json` | raw action·신체 관측은 PT 원래 축 순서. `qpos/qvel`은 원본 모델 자유관절 포함 순서. 29축 토크·관절 검사 벡터는 `joints.json/joint_names`와 연구실 허리 부호를 사용 |

`capture_time_s`는 raycaster가 데이터를 갱신하여 이력에 쓴 시각이다. 환경 구성 중 첫 접근과 reset 직후의 동시각 갱신도 들어 있다. 37개 버퍼 슬롯과 정책의 8개 depth 입력에서 같은 capture ID가 반복되면 동일한 한 장이다. [원본 갱신 경로](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/src/instinct_mj/sensors/noisy_camera/noisy_grouped_raycaster_camera.py) · [지연 프레임 선택 코드](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/src/instinct_mj/envs/mdp/observations/exteroception.py)

시뮬레이터가 제공하는 광선 거리와 카메라 출력만 수집했다. 실제 D435i 영상·USB 지연·모터 전류·열·전압 값은 이 환경에서 관측할 수 없다. 첫 위반 이후나 실험 종료 이후의 카메라·발 디딤·토크는 생성되지 않았다.

## 재현

기존 네트워크 차단 SIM 이미지 `g1-jsj:instinctmj-6edbc19` (sha256:c7416b212fa7ce74a398aade888eb05c97a640a33cde16b8bc7771333a5a1819)에 이 저장소 코드를 `/workspace`, 기존 해시 검증된 PT/YAML/동작 자산을 `/data`에 둔다. Python 3.11.18, InstinctMJ 0.1.0, MJLab 1.6.0, instinct_rl 1.0.2, MuJoCo/MuJoCo-Warp 3.11.0, torch 2.10.0, Warp 1.14.0, NumPy 2.4.2를 사용했다. 생성 명령과 새 `--full-trace` 계측기는 저장소에 있다. [실험 진입점](../../../../simulation/policy/upstream/diagnose_start.py) · [센서·PT·솔버 계측 코드](../../../../simulation/policy/upstream/native_trace.py)

```bash
cd /workspace
for trial in author stairs stairs-reset-target
do
  python -u simulation/policy/upstream/diagnose_start.py --case "$trial" \
    --output "/output/collection-1210b/$trial" --full-trace
done
```

guard 종료 코드는 3이다. 각 실행은 새 출력 폴더를 요구한다. 보관 묶음에서 복원한 실행 경로로 다음을 실행하면 동일한 표를 다시 만들 수 있다.

```bash
python3 docs/experiments/2026-12-09-hiking-data-collection/native/verify.py \
  runs/native-collection-1210 --baseline runs/native-1209 --csv /tmp/verified-native.csv \
  --sample /tmp/stairs-first-rejection.npz
```
