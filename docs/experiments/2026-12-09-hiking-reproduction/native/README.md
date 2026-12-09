<!-- Author: Codex (IIC) -->
# 저자 InstinctMJ 재생과 시작 목표 진단

저자 `Instinct-Parkour-Target-Amp-G1-Play-v0`에 재생용 `model_57000.pt`를 로드했다. 연구실 Stair ONNX와 별도 배포된 체크포인트다. 개발 PC의 NVIDIA GeForce RTX 3080 12 GiB(드라이버 595.99.02)에서 네트워크를 끈 전용 컨테이너를 사용했다. [모델 식별](../model-audit.md) · [이전 원본 재생·이미지 버전](../baseline-evidence.md)

12월 9일 원본 Play 재실행(`author-repeat`)에서 첫 지령은 [vx, vy, yaw rate] = [0, 0, −1]이었다. 첫 요청에서 오른쪽 고관절 pitch가 −0.31200001 → −1.05615473 rad로 변해, 변화량 −0.74415472 rad가 ±0.640 rad 한도에 먼저 걸렸다. 이와 동시에 왼쪽 무릎은 q=0.66900003 rad, 요청 0.29014012 rad, 지연 목표 0 rad, 속도 0 rad/s였다. 29개 지연 목표 중 15개가 reset 시점, 14개가 첫 정책 요청에서 왔다. 저자의 0번 지형·무작위 시작 조건에서는 12월 7일과 최초 위반 관절이 달라질 수 있다. 두 경우 모두 5 ms 적분 전 명령 검사에서 중단됐다. [기존 무릎 기록](../../2026-12-07-paper-original/native-headless.json) · [새 PT 실행 요약](trials.csv)

### 진단 조건

1. `author`는 저자의 원본 Play 지형·초기화·명령 추출을 사용한다. 관측기는 첫 위반을 보고하면 물리 적분을 중단한다. 12월 7일 실행과 12월 9일 재생의 결과를 비교한다.
2. `stairs`는 같은 4×10 지형의 이름 있는 `pyramid_stairs_inv` 타일, 난도 행 0에서 출발한다. 이 지형은 **중앙 평탄면이 가장 낮아**, 중앙에서 월드 +X 방향 패치로 이동하면 계단을 오른다. 첫 reset 때만 지형 배정과 xy·yaw 출발 오프셋을 고정하고 환경 seed 42를 사용한다. 지형과 관절·구동 한계는 저자 지형 및 기존 연구실 관측기 설정을 사용한다. 수직 광선으로 확인한 실제 컴파일 지형 표면의 5 cm 간격 단면을 저장한다. 패치 위치·단면은 검증에만 쓴다. 저자 환경 자체는 목표점으로부터 바디 속도 지령을 계산한다. [배포 지형과 패치 설정](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/src/instinct_mj/tasks/parkour/config/parkour_env_cfg.py) · [저자 지령 변환](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/src/instinct_mj/tasks/parkour/mdp/commands/pose_velocity_command.py)
3. `stairs-reset-target`에서는 같은 지형·초기조건에서 reset 직후의 관절 위치를 **최초 위치 목표**에도 복사한다. 공개 원본은 reset에서 목표 전체를 0으로 지운 다음 `scene.write_data_to_sim`으로 지연 버퍼에 첫 명령을 쓴다. 명령을 지연시키는 이 버퍼는 첫 표본을 이력에 채워 넣는다. 연구실 패치는 원본 `_reset_idx` 다음, 최초 지연 버퍼 쓰기 직전에만 `set_joint_position_target(q_reset)`을 한 번 호출한다. 첫 정책 행동·초기 관절 위치·물리 속도·게인·지연 길이·한도 검사는 그대로 사용한다. 매 적분 전 외력 입력도 확인한다. 이 조건의 상태는 초기화 진단용이다. [Entity.reset](https://github.com/mujocolab/mjlab/blob/0fb8a681136be94ffc636a3dd423cabb97d91f10/src/mjlab/entity/entity.py) · [reset과 물리 루프](https://github.com/mujocolab/mjlab/blob/0fb8a681136be94ffc636a3dd423cabb97d91f10/src/mjlab/envs/manager_based_rl_env.py) · [버퍼 초기화](https://github.com/mujocolab/mjlab/blob/0fb8a681136be94ffc636a3dd423cabb97d91f10/src/mjlab/utils/buffers/circular_buffer.py)

첫 진단 시도 `invalid-author-args`는 PT를 읽은 후 관측기에서 저자 헤드리스 루프의 키워드 전용 인수 `num_steps`를 위치 인수로 전달해 종료했다. 이를 바로잡고 기존 폴더를 보존한 채 새 ID로 다시 실행했다. 첫 시도에서 계산한 정책 행동과 수락 스텝은 모두 0이다. 이를 원본의 무릎 제한 실패 횟수에 넣지 않았다.

### 같은 계단에서 초기 위치 목표를 바꾼 결과

두 계단 실행 모두 행 0, 열 5에서 목표 패치까지 +X로 3.7 m다. 컴파일된 hfield의 75개 높이 표본은 일치했다. 중앙 표면 −0.30250 m에서 끝 0.00000 m까지 총 0.30250 m 상승했다. 초기 지령은 [0.545642, 0, 0], 첫 정책 입력 5,376개·행동 29개·요청각 29개와 시작 q/dq는 두 실행 간 최대 절대차 0이었다. 초기화로 바꾼 지연 목표의 최대 차이는 0.66900003 rad였다. [원시 관측·프레임·목표·상태](raw.tar.gz) · [실행별 결과](trials.csv)

| 시작 처리 | 처음 확인한 원인과 시각 | 실제 운동 |
|---|---|---|
| 저자의 원래 reset (`stairs`) | t=0. 왼쪽 무릎 action −0.984365 → 요청 0.323821 rad. 큐에서 선택된 값은 reset 시각의 0 rad. 시작 q 0.669000 rad 대비 −0.669000 rad가 ±0.400 rad를 초과했다. 초기 dq 0 rad/s, forward 계산의 구동 토크 −66.297 N·m. 12축에서 초기 지연 명령을 선택했다. | 적분 0회. 발·몸통 보행 변위 0. |
| reset 목표만 초기 q로 설정 (`stairs-reset-target`) | 적분 4회 후 t=0.020 s의 두 번째 행동에서 왼쪽 발목 roll action 0.650157 → 요청 +0.285144 rad. 상한 +0.261800 rad보다 0.023344 rad 컸다. 이때 실제 q +0.019255 rad, dq +2.218786 rad/s, 최근 구동 토크 +1.801199 N·m. 큐에 남은 2번 물리 스텝의 목표는 +0.223705 rad였다. | 20 ms간 몸통 Δx +0.000120 m, 좌·우 발 링크 Δz −0.002378/+0.001004 m. 다섯째 후보의 위반 요청을 적분하지 않았다. |

이 짝지은 결과에서는 최초 지연 목표를 현재 자세로 초기화해 무릎의 시작 불연속을 제거했는데도 다음 행동의 발목 요청이 한도를 벗어났다. 두 사건 모두 적분 전의 **명령 위반**이며, 계단에서 발이 걸려 넘어진 경우로 집계할 수 없다. 초기 무릎의 생성 경로와 발목 목표 위반은 데이터로 확인됐지만, 발목 행동을 바꾸는 데 어느 관측 특성이 결정적이었는지는 미확인이다. 원본 환경의 실제 계단 성능 평가는 **BLOCKED**다.

### 재현

**Ubuntu 시뮬레이션 개발 PC**, 저장소 루트에서 실행한다. `data`에는 5개의 저자 배포 파일이 있는 경로를 지정한다. 다음 절차는 컨테이너를 새 이름으로 만들고 산출물을 컨테이너 쓰기 레이어와 개발 PC 모두에 남긴다. 시험마다 `--output`은 존재하지 않는 경로여야 한다. 모델·raw input·결과 포맷과 실제 제한 검사는 [별도 SIM 진단 코드](../../../../simulation/policy/upstream/diagnose_start.py) 및 [기존 안전 관측기](../../../../simulation/policy/upstream/audit_play.py)에 있다.

```bash
data="$HOME/g1-edu-loco-sim/runs/instinctmj-author/assets/parkour"
native=jsj-hiking-native-replay-$(date +%s)
docker create --name "$native" --network none --device nvidia.com/gpu=all \
    --env MUJOCO_GL=egl --env USER=sim --env TORCHINDUCTOR_CACHE_DIR=/tmp/instinct-home/.cache/torchinductor \
    --entrypoint sleep g1-jsj:instinctmj-6edbc19 infinity
docker start "$native"
docker exec "$native" mkdir -p /workspace/simulation /workspace/docs/experiments/2026-12-07-paper-original /output /data
docker cp simulation/mujoco "$native:/workspace/simulation/"
docker cp simulation/policy "$native:/workspace/simulation/"
docker cp docs/experiments/2026-12-07-paper-original/edu29-limits.json "$native:/workspace/docs/experiments/2026-12-07-paper-original/"
docker cp "$data/." "$native:/data/"
docker exec -e PYTHONPATH=/workspace "$native" python -m unittest simulation.policy.upstream.test_audit_play
for trial in author stairs stairs-reset-target; do
    code=0
    docker exec "$native" python -u /workspace/simulation/policy/upstream/diagnose_start.py --case "$trial" --output "/output/$trial" || code=$?
    if [ "$code" -ne 0 ] && [ "$code" -ne 3 ]; then break; fi
done
mkdir -p "runs/$native"
docker cp "$native:/output/." "runs/$native/"
docker stop "$native"
```

`joints.json`의 `result`가 `stopped_at_joint_limit`일 때 종료 코드는 3이다. `trace.npz`의 `policy_observation`과 `raw_action`은 저자 신경망의 실제 입출력이다. `diagnostic.json`의 `obs_segments` 순서/크기와 `native_joint_names`를 사용해 분할한다. `pre_q_rad`, `pre_dq_rad_s`, `pre_qfrc_actuator_nm`, `request_rad`, `delayed_rad`는 `joints.json`의 `joint_names` 순서로 기록하고 허리 세 축 부호를 연구실 모델 방향에 맞췄다. `delayed_source_physics_step`의 −1은 reset 때 쓴 최초 목표, 0 이상은 해당 물리 스텝의 요청을 가리킨다. `candidate_start_s`만 있고 `post_time_s`가 없으면 명령 단계에서 종료해 5 ms 적분 결과가 존재하지 않는다. 이력 입력은 저자 센서의 전처리 결과이며, 이 진단은 네이티브 센서 매 노출의 원시 이미지를 별도로 저장하지 않는다. 연구실 ONNX의 매 촬영·추론·물리 상태 기록은 별도 표에서 확인할 수 있다. [연구실 기록](../physics-data.md)

저자 환경에서 `raw_action`과 전체 policy observation을 보존한 ZIP 내부 NPZ(확장자 `.npz`)는 pickle 없이 읽을 수 있다. `policy_observation[:, :768]`은 8회 신체 이력, 나머지 4,608개는 8×18×32로 복원할 수 있는 저자 depth 이력이다. 진단 실행에서는 저자 PT의 중간 encoder 출력을 별도 훅으로 수집하지 않았다. 4개 실행(명령 검사 중단 3개, INVALID 1개)의 입력·출력과 실패 stdout 전체는 [압축 원자료](raw.tar.gz)에 있다. 개발 PC에 보관된 원본은 `~/g1-hiking-verification/runs/native-1209/`다. [파일별 SHA-256](sha256.txt) · [서로 다른 큐 행을 대조한 집계 코드](summarize.py)

**시뮬레이션 개발 PC**에서 보관본의 모든 SHA-256과 지연 큐의 출처 인덱스·실제 복원값을 재검사할 수 있다.

```bash
record=docs/experiments/2026-12-09-hiking-reproduction/native
archive_dir=$(mktemp -d)
summary_dir=$(mktemp -d)
tar -xzf "$record/raw.tar.gz" -C "$archive_dir"
(cd "$archive_dir" && sha256sum -c -) < "$record/sha256.txt"
python3 "$record/summarize.py" "$archive_dir" "$summary_dir"
cmp "$summary_dir/trials.csv" "$record/trials.csv"
```
