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
