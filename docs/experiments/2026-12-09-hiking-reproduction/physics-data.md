<!-- Author: Codex (IIC) -->
# 물리 스텝과 발 접촉 데이터 읽기

`physics_steps.npz`의 행은 0부터 시작하는 `physics_step`이다. `episode_id`는 실행 디렉터리 이름이며 `inference_id`는 그 후보를 만든 정책 호출의 ID다. 시간의 단위는 시뮬레이션 초다. `accepted=false`인 마지막 행은 실제 다음 상태로 채택되지 않았다. 궤적 분석에는 `accepted` 마스크를 적용하고, 최초 초과를 볼 때에만 거부된 행을 조회한다. [기록 구현](../../../simulation/policy/physics_trace.py)

| 필드 | 시점·단위 |
|---|---|
| `time_pre_s`, `time_post_s` | 적분 전과 그 후보의 적분 직후 시각 |
| `q_pre_rad`, `dq_pre_rad_s`, `q_post_rad`, `dq_post_rad_s` | 29축, 각 열의 `joint_names` 순서와 Unitree MJCF 부호 |
| `torque_requested_nm`, `torque_applied_nm`, `torque_actual_nm` | 적분 전 PD 요청, 제한 후 모터 제어 입력, 이 적분에서 계산한 `qfrc_actuator`의 관절 토크. 토크는 접촉력과 별도 |
| `position_margin_rad`, `velocity_margin_rad_s`, `torque_margin_nm` | 각 축에서 가까운 각도 한계까지 거리, 속도·토크 상한에서 절댓값을 뺀 값. 음수이면 해당 후보가 초과 |
| `body_xyz_m`, `body_quat_wxyz`, `body_twist_world` | 적분 후 몸통·왼발 링크·오른발 링크. 월드에서의 링크 원점 위치·방향 및 각속도 xyz(rad/s), 링크 원점 선속도 xyz(m/s). 별도 MjData에 후보의 qpos·qvel을 복사해 운동학만 계산 |
| `foot_clearance_m` | 적분 후 각 발 네 충돌 구의 중심 xy 바로 밑 설계 지형 표면에서 구 최하단까지의 수직 거리 중 최소. 음수는 이 수직 기준면과 겹침을 뜻한다. 모서리까지의 3차원 최단 거리·전체 발바닥 면적은 이 값으로 알 수 없다. |
| `foot_contact`, `foot_loaded_top` | 적분을 계산한 시점의 침투 또는 접촉(distance ≤ 0) 여부, 위 방향 법선 z ≥ 0.95이고 정상력이 양수인 발-지형 접촉 여부. 순서는 좌·우 |
| `contact_step`, `contact_id` | 전체 MuJoCo 접촉점별 부모 스텝과 해당 스텝 내부의 순번. 접촉점 행의 시각은 부모 스텝 `time_pre_s`다. 같은 순번이 다음 스텝의 같은 점을 보장하지 않는다. |
| `contact_geom`, `contact_foot`, `contact_terrain_geom`, `contact_top` | MuJoCo geom ID 쌍. 이름표는 `geom_names`이며 무명 geom은 빈 문자열이다. 발은 0 좌측, 1 우측, −1 해당 없음. 지형 geom은 발-지형 조합에만 기록하며 이외 −1. top은 지형에서 발을 향하는 법선 기준 |
| `contact_pos_m`, `contact_frame_world`, `contact_dist_m`, `contact_wrench_local` | 솔버가 사용한 접촉 위치, 각 행이 normal/tangent1/tangent2인 월드 기저, 부호 있는 접촉 거리, 같은 접촉좌표계의 MuJoCo `mj_contactForce` 6개(힘 N 3개, 모멘트 N·m 3개). frame의 원시 법선은 첫 geom에서 둘째를 향한다. |
| `contact_slip_speed_m_s` | 그 접촉 위치에서 발 강체의 월드 속도에서 법선 성분을 뺀 크기. 정지 지형에 대한 미끄러짐 속도 proxy이며, 발-지형 쌍 이외는 NaN. |

`contacts.csv`의 한 행은 수락한 스텝에서 같은 발·지형 geom·면(top / side_or_edge)이 연속해서 접촉한 구간이다. 종료 시각은 마지막 접촉을 계산한 스텝의 오른쪽 경계로 표기한다. 수치 적분의 시간 해상도는 2 ms다. `duration_s`와 `loaded_top_duration_s`를 함께 읽으면 짧은 윗면 스침과 하중을 받은 윗면 접촉을 구분할 수 있다. `peak_sum_normal_force_n`는 같은 스텝에서 해당 쌍의 양의 정상력을 합친 값의 최댓값이다. 정상력 합의 시간 적분, 최대 동시 접촉점 수, 접촉점별 최대 접선 속도 및 하중이 있을 때 그 속도를 적분한 경로 길이도 제공한다. 하중이 얼마나 오래 걸렸는지와 네 구 중 실제 접촉점 수를 보고하며, 발바닥 지지 면적은 UNKNOWN이다. 스침·착지의 판정 시간을 임의로 정하지 않는다.

`rejected_step.json`은 폐기된 후보가 있을 때 생성한다. 모든 초과 축의 실제 값, 상하한, 양의 초과량, 정책·물리 스텝 번호와 수락·거부 시각을 담는다. NaN/Inf인 값은 JSON에서 null로 표시하며 원시 NPZ에 해당 float를 보존한다. 명령 제한 전후 목표는 같은 `inference_id`의 명령 기록을 읽는다.

### 기록 확인에서 읽은 접촉 예

A2의 5 cm 실행에서 오른발의 하중 있는 상단 접촉 구간은 4.468~4.888 s와 4.894~4.898 s였다. 왼발은 4.842~5.100 s에 접촉했다. 두 발의 윗면 정상력이 동시에 양수인 샘플은 25개(전체 50 ms)였다. 마지막 적분을 계산한 5.098 s에는 왼발만 하중을 받았고 5.100 s의 오른발 수직 간격 proxy는 +0.058924 m였다. 기존 상단 판정은 최근 0.5 s의 발별 접촉을 본다. 별도의 정지 지령과 지속적인 양발 지지를 확인하려면 상단 안정화 조건의 결과를 읽어야 한다. 15 cm 0.50 m/s의 오른발은 첫 단의 측면/모서리에서 2.770~2.860 s 접촉했다. 이 구간의 최대 정상력 합은 144.07 N이었고, 이후 2.946 s 후보에서 왼쪽 무릎 속도가 한계를 넘었다. 두 사건의 선후 관계는 기록으로 확인되지만, 오른발 충돌 하나를 단독 원인으로 확정할 수는 없다. 샘플 ID는 `runs/a2-parity/05-on`, `runs/a2-parity/15-on`이다. [기록 유무 회귀 결과](recording-parity.json)
