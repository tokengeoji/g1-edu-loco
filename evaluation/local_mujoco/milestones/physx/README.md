# 로컬 PhysX 교차검사

고정 정책을 시뮬레이션에서만 검사한다. 기준 MuJoCo 결과에 합산하지 않는다. 실제 로봇 인터페이스, 원격 학습기 제어, 실시간 변경 기능은 없다.

- 실행 위치는 G1_EVAL_HOME 하위 milestones다. 로컬에 설치된 Isaac Lab 2.3.0 이미지와 컨테이너 이름을 각각 G1_ISAAC_IMAGE와 G1_ISAAC_CONTAINER로 지정한다. 실행기는 기존 로컬 이미지 ID를 확인한다. 추가 네트워크 연결과 화면 출력은 사용하지 않는다.
- 보관한 실행 자료의 physx/code에는 학습 실행 시점의 simulation 코드가 있다. 로컬의 physx/lib에는 ONNX Runtime, Unitree 자산과 프로젝트의 Stair 설정이 필요하다. 모델 디렉터리, 관절 설정, 고정 초기 조건은 기존 로컬 검증 작업과 같은 구조로 둔다. 실행 파일은 이 폴더에서 physx로 복사한다.
- 로컬에서 한 묶음을 평가하려면 bash physx/headless.sh sample1 gpu1_projected_200 6 1 7000으로 시작한다. 6은 양방향 쌍 수, 1은 시작 번호, 7000은 최대 물리 틱 수다. 시작 좌표가 불일치하면 결과를 거부한다. 동일한 모델을 100쌍 시험하는 명령은 bash physx/finish_panel.sh sample gpu1_projected_200 1 6이다. 기존 결과 경로를 덮어쓰지 않는다.
- python3 -B physx/check_ticks.py physx/sample1은 NPZ 해시와 시계열에서 명령 이력, 지지발, 지지력, 실제 상태, PD, 관절 한계와 접촉을 다시 검사한다. positive separation에서 발생한 양의 힘도 제외하지 않는다. impact.py는 접촉 위치와 무릎 링크의 자세가 기록된 구간에서 가장 가까운 표면을 추정한다.
- 기본 교차검사 자료 구조에서 python3 -B physx/aggregate.py transfer.json으로 표를 재생성한다. 전체 시작점의 중복·결측 검사, ONNX 해시, 하드웨어 설정 검사 후 결과가 작성된다. 처음 12쌍을 100쌍과 중복 합산하지 않는다.
- study.sh는 기존 로컬 검증 작업의 candidate와 audit 실행기를 이용한다. G1_MILESTONE_CODE는 이 폴더의 상위 경로다. added_geometry.py를 로컬 transfer 폴더에 두고 outer, shin, tip, both 중 하나로 원본과 비교한다. 이 코드는 원본 지형·관절·구동기 불변 조건을 검사한다.

단위 검사는 이 폴더에서 python3 -B -m unittest -q test_physx로 실행한다.

## 저장된 관측에서 출력 재검산

로컬 ONNX Runtime 환경에서 python3 -B physx/replay.py physx/proj97을 실행한다. 수신 영상에 저장된 프레임 번호를 대조해 인코더 이력을 복원한다. 이전 행동과 관절각을 검사하고 실제 행동·목표, 재실행한 Actor·보정 출력을 비교한다. SHA-256과 함께 기록된 원본 NPZ, 그래프가 필요하다.

## PhysX 보정 계수 학습

1. PyTorch와 ONNX가 있는 검증 환경에서 python3 -B physx/search_graph.py pilots/gpu1_projected_200 physx/search를 실행한다. export_residual.py는 저장소의 상위 milestones 디렉터리에 둔다. 출력 파일을 새로 만들고 다섯 계수 벡터와 각각 2,048개 입력을 고정 그래프 또는 PyTorch 결과와 비교한다.
2. 7개 후보의 각 두 거리와 두 방향을 14개씩 두 번에 나누어 평가한다. 새 실험은 bash physx/headless.sh fit001 gpu1_projected_200 7 1 7000 fit 50 init으로 시작한다. 내부 fit 모드는 확인용 고정 표본을 읽지 않는다. 전방 지형 반응에 쓰는 10개 계수만 변경한다. 원본 고정 그래프는 학습 중 항상 보존한다.
3. 새 출력 폴더에서 다음 구간을 열 때 마지막 인자에는 직전 폴더 이름을 준다. 첫 갱신이 28개 병렬 시행이었던 기존 실험의 재개는 이전 파일과 소스 해시를 명시적으로 검사한다. 저장한 평균·표준편차·난수 상태를 읽어 다음 후보를 생성하고 원본 갱신 파일의 해시를 이어서 기록한다.
4. python3 -B physx/verify_fit.py physx/search/verified physx/fit001 physx/fit002로 원본 파일과 정렬된 이력을 검사한다. 이 검산은 이전 기록의 표본, 후보 생성, 접촉, 점수, 그래프 출력, 중심과 분산 갱신을 다시 계산한다. 성공률은 이후 고정 표본으로 별도 계산한다.

## 두 엔진에서 같은 후보 비교

기본 정책은 GPU 1 U346이며 입력은 처음 받는 깊이, 현재까지의 관절 상태와 명령, 시간이다. 초기 위치나 단 번호를 정책에 넣지 않는다. 두 시뮬레이터가 같은 후보와 초기 조건을 쓰는지 검산하고 시뮬레이터별 안전 건수를 분리한다.

1. 로컬 작업 폴더는 milestones다. paired/source에는 검증한 MuJoCo의 eng5 실행 파일, raw_eval.py, residual.py, strict.py, verify_ticks.py, support_geometry.py, paired_rollout.py, matrix_50.json, dynamic.onnx, dynamic.json을 둔다. initial.json은 gpu1_projected_200의 residual.json 사본이다. paired 아래에는 gpu1_u346과 after1/hardware.json이 필요하다. paired/output은 시행 자료용으로 둔다.
2. 기존 자료 비교는 각 uNNNNNN 폴더에 request.json의 update, pop, starts를 기존 PhysX 갱신 자료에서 복사한다. MuJoCo의 작업 디렉터리를 paired로 두고 python3 -Bu source/paired_rollout.py 9 {41..50}으로 실행한다. MuJoCo 3.2.3의 기존 의존성과 데이터 볼륨이 필요하다.
3. 새 구간은 기존 50회까지의 physx/fit.py 원본을 보존하고 변경한 fit.py 사본만 paired/fit.py에 둔다. 원본의 SHA-256은 1af591f0c63e1168c85adf3e1b1e09d7fb7ae3e9f8f726e654b0ab5b07d9b915다. 51회부터는 두 물리 엔진의 점수 중 낮은 쪽을 출발점마다 먼저 고른다. 같은 점수식과 같은 보행 기준을 해당 엔진의 이전 버전과 비교한다. 기존 학습 자료의 재개는 50회 파일의 내용과 직전 코드 해시, 51회 이후에는 두 실행 코드 해시까지 모두 일치해야 한다.
4. 51–100회의 빈 작업 폴더를 만들고 로컬 PhysX는 G1_PAIRED=1 bash physx/headless.sh fit051 gpu1_projected_200 7 51 7000 fit 100 fit002로 실행한다. 동일한 시점에 별도의 로컬 MuJoCo에서 python3 -Bu source/paired_rollout.py 9 --wait-input {51..100}을 실행한다. 결과가 없거나 잘못된 경우 계수 갱신을 저장하지 않는다. 학습 중인 별도의 원격 실행에는 접근하지 않는다.
5. 새 체크포인트를 verify_fit.py로 검산하고 검증된 갱신만 physx/search/records에 복사한다. python3 -B physx/verify_pairs.py {51..100}은 모든 물리 틱을 읽고 별도의 행동 재생, 지지 판정, 비용식 검산을 한다. 이어서 python3 -B physx/paired_summary.py 51 100으로 방향별 일치도와 평균 순위 상관을 집계한다.
6. 고정 시험의 100쌍을 모두 확보한 후 python3 -B physx/timing.py physx/checkf50_[0-9]*로 전도 이전 접촉, 관절 한계 초과 및 자세 저하의 순서를 확인한다. 비교용 직립도 0.8은 시간 순서 분석에만 사용한다. 실제 전도 판정은 저장된 물리 엔진의 기준을 따른다.

## 자세와 출발점 비교

- 로컬 자산에서 asset_frames.py의 usd와 xml 명령으로 각 모델의 관절 기준점을 JSON으로 내보낸다. USD에는 Isaac Sim 이미지에 들어 있는 pxr 모듈을 쓴다. compare 명령은 USD 결과와 XML 결과 순으로 입력을 받아 29개 관절과 링크 이름이 같은지 먼저 확인한다.
- 같은 출발점의 고정 상행을 비교하는 명령은 python3 -B physx/compact_ascents.py gpu1_physxfit_50 gpu1_roll_4_0_400과 python3 -B physx/phase_gap.py 순서로 실행한다. 원본 MuJoCo TAR와 PhysX 물리 틱 파일이 필요하다. 각 파일은 업로드한 묶음별 SHA-256에 따라 복원할 수 있다. 작업용 파일에는 물리 틱 상태와 명령이 포함되므로 집계만 공개한다.
- study.sh의 lift는 XML의 초기 몸통 높이만 10 mm 올린다. frames는 초기 몸통 높이를 유지하고 두 허리 및 양쪽 어깨 관절의 수직 오프셋을 바꾼다. 두 조건 모두 기본 장면과 같은 질량, 관성, 충돌체와 관절 한계를 유지한 별도 시험이다.
- frames에서는 torso.py와 toe.py를 실행할 때 같은 기준점을 사용한다. 기본 XML로 재구성하면 몸통 속도와 발 위치에 오차가 생긴다. 세 조건의 검산이 끝나면 python3 -B physx/compare_frames.py gpu1_physxfit_50으로 가중치와 출발점을 대조하고 성공 증감을 집계한다.
- python3 -B physx/fixed_pairs.py checkf50_ gpu1_physxfit_50은 PhysX 검산 기록과 같은 시작점의 MuJoCo 지지·완주 판정에 대해 교집합을 구한다. 각 묶음의 방향별 대표 형상과 모든 센서 연결을 별도로 검사한다. 대표 형상과 개별 시행의 기록 수를 구분한다.

## 근거리 보정만 이어서 학습하는 경우

F101부터는 이전 100회 기록 검산이 선행된다. verify_fit.py로 상태와 난수열을 복원하고, F100 상태 파일을 MuJoCo 실행 디렉터리의 source/anchor.json으로 복사한다. paired_rollout.py가 SHA-256과 후보별 고정 계수를 확인한다. short_parity.py로 F100 그래프의 기준 출력과 비활성 입력에서의 불변성을 확인한다.

같은 결과 경로에 원본을 보존하기 위해 이번 실험에서는 갱신한 fit.py 및 source를 paired/entry에 분리했다. headless.sh의 G1_PAIRED 경로는 G1_PAIRED_ENTRY=1일 때 이 디렉터리를 읽기 전용으로 연결한다. 외부의 paired/output은 기존과 같이 쓰기 가능한 결과 위치로 사용한다. 두 컨테이너를 시작하기 전에 읽기 전용 디렉터리 안에 빈 output 디렉터리를 만든다. MuJoCo에도 같은 입력 디렉터리와 결과 경로를 연결한다. 각 구간 시작 직전에 첫 업데이트의 바로 전 상태와 파일 해시를 검사한다.

각 업데이트의 7개 후보를 같은 상행 2건과 하행 2건에서 비교한다. PhysX와 MuJoCo의 같은 후보·같은 시작점 점수 중 낮은 점수를 반영한다. F100의 중심 계수 중 인덱스 10~19만 변경한다. 새 탐색 폭은 측방 보정의 관절별 초기 단위에 0.18을 곱한 값이다. 0~9번과 20~41번 및 기존 탐색 폭을 보존한다. verify_pairs.py와 paired_summary.py로 일치 여부와 후보 순위를 재계산한다.

## F151 이후 비활성 조건의 순위 계산

F101~150의 점수와 최초 관절 상태를 각각 `python3 -B physx/inactive_scores.py 101 150`, `python3 -B physx/lane_spread.py 101 150`으로 재계산한다. 이 작업에는 양쪽 엔진의 보관된 원본이 필요하다.

이전 구간의 소스를 보존하고 별도 입력 디렉터리 paired/neutral을 만든다. paired/entry와 같은 source와 after1, 빈 output 경로 및 갱신된 fit.py를 둔다. 기존 F100 및 F150 상태 해시를 대조한 후 G1_PAIRED=1 및 G1_PAIRED_ENTRY=2로 headless.sh를 구동한다. MuJoCo에는 동일한 source를 연결한다. 새 상태에는 후보 순서대로 최초 깊이 관측 평균을 각 4개씩 저장한다. verify_fit.py에서 원본 물리 기록의 차선 배정을 역산해 최초 깊이와 학습 목적값을 대조한다.

PhysX에서 같은 출발 조건의 후보 7개가 모두 근거리 보정을 쓰지 않으면 해당 7개 점수의 평균으로 그 조건의 순위를 계산한다. 그다음 양쪽 엔진 중 낮은 점수를 선택한다. 원점수, 안전 판정, 관절 한계와 보상 함수는 유지한다. 대부분의 비활성 조건에서 수치 차이가 있는지는 별도로 원점수를 사용해 확인한다.

## 원본 PPO 갱신의 방향별 기여

로컬에서만 ppo_batch.sh를 실행한다. G1_MILESTONE_CODE는 이 디렉터리의 상위 milestones 절대경로이며 G1_PARENT_JSON에는 해당 실행에서 검증한 parent.json의 로컬 사본을 지정한다. 컨테이너 변수는 위와 동일하다. 공개 모델, 저장된 학습 소스와 닫힌 체크포인트는 읽기 전용으로 전달한다. 자료를 넣는 physx/roll_* 경로는 새로운 이름이어야 한다.

```bash
bash "$G1_MILESTONE_CODE/physx/ppo_batch.sh" roll_u1250a 1250 2 31001
bash "$G1_MILESTONE_CODE/physx/ppo_batch.sh" roll_u1250b 1250 2 31002
bash "$G1_MILESTONE_CODE/physx/ppo_batch.sh" roll_joint1250a 1250 2 31001 roll_u1250a roll_u1250b
python3 -B "$G1_MILESTONE_CODE/physx/ppo_contacts.py" boundary/gpu1_u1250/after1/hardware.json physx/roll_u1250a physx/roll_u1250b
```

첫 두 명령은 기존 관측·보상·자동 초기화를 사용해 레인당 420결정인 두 구간을 각각 수집한다. 세 번째는 구간별로 각각 독립된 부모 상태에서 두 가지 정규화를 대조한다. 두 자료를 마지막 인자로 받으면 앞쪽 구간 수와 시드는 사용하지 않는다. 마지막 검산은 시간 순서와 하중·구동기·보상 검증용이다. 원자료를 복원할 때 시드 순서에 맞춰 a와 b를 구분하고 파일명의 gpu1_ppo_번호_문자_ 접두사를 제거한다. U1200 첫 시드는 원래 깊이 배열을, 나머지는 같은 바이트의 프레임을 한 번씩만 저장한 배열과 복원 인덱스를 사용한다. 두 방식을 모두 지원한다.

### 고정 부모에서 한 번 갱신한 뒤 새 궤적 비교

U1250의 a와 b를 복원한 경우에만 실행한다. 원본 명령과 물성 범위, 관측 잡음 및 다리 비용을 유지한다. 아래에는 한 시드의 예를 적었다.

```bash
G1_PPO_ARM=parent bash "$G1_MILESTONE_CODE/physx/ppo_batch.sh" roll_u1250c 1250 2 31003
G1_PPO_ARM=pooled bash "$G1_MILESTONE_CODE/physx/ppo_batch.sh" roll_u1250d 1250 2 31003
G1_PPO_ARM=by_direction bash "$G1_MILESTONE_CODE/physx/ppo_batch.sh" roll_u1250e 1250 2 31003
```

학습 자료는 a와 b의 원본 파일명 또는 같은 자료를 가리키는 상대 심볼릭 링크로 준비한다. 업로드용 파일을 별도 디렉터리에 두면 해당 파일만 읽기 전용으로 연결한다. 두 번째 시드 31004의 실행 f·g·h에는 각각 by_direction·pooled·parent를 배정한다. i는 31003 parent의 반복이다. 마지막에 python3 -B "$G1_MILESTONE_CODE/physx/ppo_closed.py"로 검산한다. 시험용 가중치는 원격 복구용 체크포인트로 사용하지 않는다.
