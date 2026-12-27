# 로컬 PhysX 교차검사

고정 정책을 시뮬레이션에서만 검사한다. 기준 MuJoCo 결과에 합산하지 않는다. 실제 로봇 인터페이스, 원격 학습기 제어, 실시간 변경 기능은 없다.

- 실행 위치는 G1_EVAL_HOME 하위 milestones다. 로컬에 설치된 Isaac Lab 2.3.0 이미지와 컨테이너 이름을 각각 G1_ISAAC_IMAGE와 G1_ISAAC_CONTAINER로 지정한다. 실행기는 기존 로컬 이미지 ID를 확인한다. 추가 네트워크 연결과 화면 출력은 사용하지 않는다.
- 보관한 실행 자료의 physx/code에는 학습 실행 시점의 simulation 코드가 있다. 로컬의 physx/lib에는 ONNX Runtime, Unitree 자산과 프로젝트의 Stair 설정이 필요하다. 모델 디렉터리, 관절 설정, 고정 초기 조건은 기존 로컬 검증 작업과 같은 구조로 둔다. 실행 파일은 이 폴더에서 physx로 복사한다.
- 로컬에서 한 묶음을 평가하려면 bash physx/headless.sh sample1 gpu1_projected_200 6 1 7000으로 시작한다. 6은 양방향 쌍 수, 1은 시작 번호, 7000은 최대 물리 틱 수다. 시작 좌표가 불일치하면 결과를 거부한다. 동일한 모델을 100쌍 시험하는 명령은 bash physx/finish_panel.sh sample gpu1_projected_200 1 6이다. 기존 결과 경로를 덮어쓰지 않는다.
- python3 -B physx/check_ticks.py physx/sample1은 NPZ 해시와 시계열에서 명령 이력, 지지발, 지지력, 실제 상태, PD, 관절 한계와 접촉을 다시 검사한다. positive separation에서 발생한 양의 힘도 제외하지 않는다. impact.py는 접촉 위치와 무릎 링크의 자세가 기록된 구간에서 가장 가까운 표면을 추정한다.
- 기본 교차검사 자료 구조에서 python3 -B physx/aggregate.py transfer.json으로 표를 재생성한다. 전체 시작점의 중복·결측 검사, ONNX 해시, 하드웨어 설정 검사 후 결과가 작성된다. 처음 12쌍을 100쌍과 중복 합산하지 않는다.
- study.sh는 기존 로컬 검증 작업의 candidate와 audit 실행기를 이용한다. G1_MILESTONE_CODE는 이 폴더의 상위 경로다. added_geometry.py를 로컬 transfer 폴더에 두고 outer, shin, tip, both 중 하나로 원본과 비교한다. 이 코드는 원본 지형·관절·구동기 불변 조건을 검사한다.

단위 검사는 이 폴더에서 python3 -B -m unittest -q test_physx로 실행한다.
