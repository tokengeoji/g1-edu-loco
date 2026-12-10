<!-- Author: Codex (IIC) -->
# 공개 Stair 가중치의 PyTorch 이식과 학습 전 실행 검사

공개 가중치를 읽어 **업데이트 0회**인 PyTorch 정책 평균 모듈을 만들고, 167개 LAB 실행의 모든 입력에서 원래 정책과 비교했다. 이어 이 모듈을 별도 ONNX 파일로 내보내고, 연구실 MuJoCo에서 원본 대조군과 함께 5 cm·15 cm를 재실행했다. 5 cm에서는 같은 시각에 상단에 도달했고, 15 cm에서는 같은 물리 후보를 폐기했다. 이 결과는 후속 Isaac 학습에서 계단 전용 학생의 가중치 초기화·내보내기 회귀 기준으로 사용할 수 있다. 공개 파일의 이용 조건은 별도 확인 대상이다. [PyTorch 모듈](../../../../simulation/policy/training_prep/stair_network.py) · [가중치·모션 출처](../../2026-12-09-hiking-reproduction/model-audit.md)

## 고정 입력 수치 검증

원본 ONNX 두 개의 SHA-256을 확인하고 convolution/linear의 실제 weight와 bias를 이름에 따라 복사했다. 학습 가능한 평균 정책 파라미터는 1,316,289개다. 입력은 768차원 신체 이력과 8×18×32 깊이 이력, 출력은 무제한 29축 평균 행동이다. critic, 탐색 분산, optimizer와 AMP 판별기는 추후 새로 설계한다.

| 경로 | 입력 | 특징 128개 최대 절대차 | Actor 입력 896개 최대 절대차 | Action 29개 최대 절대차 |
|---|---:|---:|---:|---:|
| CPU, 1개씩 | 28,964 | 2.336×10⁻⁶ | 2.336×10⁻⁶ | 3.815×10⁻⁶ |
| CPU, 최대 64개씩 | 28,964 | 2.600×10⁻⁶ | 2.600×10⁻⁶ | 4.292×10⁻⁶ |
| RTX 3080 CUDA, 최대 64개씩 | 28,964 | 2.563×10⁻⁶ | 2.563×10⁻⁶ | 3.815×10⁻⁶ |

세 조건은 같은 28,964개 추론을 반복 사용했다. 각 행은 모든 성분에서 기존 절대 허용오차 10⁻⁵, 상대 허용오차 0 조건을 통과했다. 기준은 저장된 원본 ORT 1.17.3 결과다. 각 실행 첫 추론에서 여덟 깊이 슬롯이 같은 최초 영상을 가리키는지 확인했다. 원래 Action을 관절별 배율·기본각·부호로 변환하고 SDK 순서에 넣은 뒤 이름별로 읽어 각도·20 ms 변화율 제한을 재계산했다. 매핑 전후와 적용 목표의 최대 오차는 0 rad였다. 허리 세 축의 부호는 기존 LAB의 torso-root → pelvis-root 좌표 변환에 속한다. 후속 USD의 관절축 부호와 영점은 별도 실험에서 확인해야 한다. [CPU 단일](cpu-single.json) · [CPU 배치](cpu-batch.json) · [CUDA 배치](cuda-batch.json) · [검사 코드](replay.py)

단일 그래프로 export한 경우 Actor 입력 포트는 body_history와 depth_history 두 개, 출력은 raw_action 하나다. 두 궤적의 모든 reset·진행·종료 입력 403개에서 ORT 1.23.2의 단일/배치 출력 모두 최대 절대차가 5.961×10⁻⁷ 이하였다. 상단 위치·접촉·계단 정답은 내보낸 그래프에 입력 포트가 없다. [그래프 포트·SHA·수치](export.json) · [export 및 검증](export_check.py)

## 실제 MuJoCo 폐루프

각 모델이 매번 자신의 상태로 새 카메라·관절 입력을 받도록 기존 2 ms 물리, 20 ms 정책 주기, 매 후보 하드웨어 검사에서 실행했다. 연구실 실행기에는 같은 PyTorch 모듈에서 분리 export한 encoder와 actor를 넣었다. 파생 두 그래프와 결합 그래프의 SHA는 export.json에 있다. 4개 실행은 구현 검사용 대조군으로 일반화 성공률 분모와 분리한다.

| 조건 | 새 원본 대조 | 파생 ONNX | Action/적용 목표/후보 관절각 최대차 |
|---|---|---|---|
| 5 cm × 4단, 시작 중앙 | 5.100 s 상단, 2,550스텝 수락 | 5.100 s 상단, 2,550스텝 수락 | 각각 0 |
| 15 cm × 4단, 시작 중앙 | 2.946 s 후보 거부, 2.944 s 복원 | 같은 왼쪽 무릎 각속도 20.014191 rad/s, 상한 20.0 | 각각 0 |

새 원본 대조 2회도 기존 M0의 403개 행동·적용 목표와 4,023개 물리 후보의 관절각에서 최대차가 0이다. 실제 실행기는 MuJoCo 3.2.3, ORT 1.17.3 CPU다. [비교 수치](closed-loop.json) · [실행기](closed_loop.py) · [원자료 63개 SHA-256](raw-files.csv) · [개발 PC ZIP 경로·크기·SHA](raw-archive.json)

## Isaac Lab 실행 상태

개발 PC에는 RTX 3080 12 GiB와 별도 Isaac Sim 6.1.0 RC가 있었다. 시스템 Python, Conda base·8개 환경의 import 검색과 로컬 Docker 이미지 태그를 확인했다. 검사에 사용한 Python에서 목표 Isaac Lab 패키지를 열 수 없어 자산 검사는 BLOCKED로 종료했다. A6000 서버 드라이버, GPU 가용량, 대상 컨테이너의 실제 설치와 물리 실행은 미검증이다. [로컬 점검값](local-runtime.json) · [실행 반환 증거](local-isaac-probe.json)

A6000의 후보 구성은 Unitree RL Lab 커밋 4960b847, Isaac Lab v2.3.0, Isaac Sim 5.1.0이다. 고정한 Unitree 29축 velocity 예제는 5칸 관측 이력과 단일 0.25 액션 배율을 사용한다. 계단 실험용 8시점 신체 이력과 관절별 배율을 독립 계단 환경에서 적용한다. [Unitree 고정 리비전](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/README.md) · [Unitree 29축 예제](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py) · [Isaac Lab v2.3.0 호환표](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/README.md)

| A6000에서 이어서 확인할 항목 | 통과 기준 및 수집 증거 |
|---|---|
| 설치·자산 | 1개 G1 자산을 headless로 초기화하고 실제 관절 이름 29개와 몸통·양쪽 발목 roll 링크 이름 및 PhysX 인덱스, 기본값·현재각·실제 제약·게인을 JSON에 저장한다. ASSET_INVENTORIED는 해당 접근 성공만 뜻한다. [자산 점검기](isaac_asset_probe.py) |
| 축·초기화·제어 | Isaac pelvis/torso 축·자세와 허리 부호를 축별 작은 가상 변위로 검증한다. 매 reset에서 지연 버퍼·이전 목표에 초기 관절각을 주고, 원시 행동·목표·게인·토크를 기록한다. 실제 USD 제약이 더 좁은 경우 공통 허용 구간을 적용한다. |
| 센서와 이력 | 30 Hz 노출과 50 Hz 추론 시각을 기록한다. 37칸 버퍼/8칸 선택, 정규화·crop·결측을 확인한다. 같은 기록 텐서를 넣었을 때와, 1개 실제 Isaac 환경에서 생긴 관측을 정책 양쪽에 넣었을 때 위 수치 계약을 각각 확인한다. |
| 매 물리 스텝과 종료 | PhysX 2 ms마다 q/dq/토크·한계 여유·접촉을 기록한다. 첫 초과 시 직전 수락 상태로 종료하고 학습 버퍼의 다음 관측과 bootstrap 처리를 검사한다. reset 직후, 정상 스텝, 폐기 스텝, 시간 제한 케이스를 별도로 검증한다. |
| 무학습 비교 | 5/15 cm에서 같은 지령·초기 상태·계단·보수적 한계로 첫 수직면/윗면 하중, 몸통·발·관절, 종료 시각을 비교한다. 엔진별 궤적 차이와 첫 차이 시각을 보고한다. |

## 재현

**SIM 개발 PC**, 저장소 루트에서 실행했다. 전수 재생에는 12월 9일 보존한 matrix-1209가 필요하다. Python은 사용자 site 패키지 혼입을 막기 위해 -s로 실행했다. 모델은 기존 prepare.py를 통해 세 파일을 SHA로 확인한 로컬 복사본이다. 아래 예시는 새 결과 디렉터리를 생성한다.

```bash
d=docs/experiments/2026-12-10-stair-rl-prep/preflight
py=/home/jsj/miniconda3/envs/g1-rpl-matched-mujoco/bin/python
model=/tmp/g1-stair-source-check
result_dir=$(mktemp -d)
"$py" -s "$d/replay.py" "$model" runs/matrix-1209 --device cpu --batch 1 --output "$result_dir/cpu-single.json"
"$py" -s "$d/replay.py" "$model" runs/matrix-1209 --device cpu --batch 64 --output "$result_dir/cpu-batch.json"
"$py" -s "$d/replay.py" "$model" runs/matrix-1209 --device cuda --batch 64 --output "$result_dir/cuda-batch.json"
"$py" -s "$d/export_check.py" "$model" runs/matrix-1209 "$result_dir/export"
```

**네트워크 차단 LAB MuJoCo 컨테이너 내부**, 원본 MuJoCo 코드·체크포인트와 기존 행렬을 준비하고 위 export 디렉터리를 runs/stair-preflight-split-1210에 복사한 뒤 실행한다. 개발 PC에서는 컨테이너의 출력 디렉터리를 runs/로 복사했다. 원 실험에서 source-commit은 기존 시뮬레이터 커밋이며 새 비교 스크립트 SHA는 각 실행 manifest에 있다.

```bash
cd /tmp/hiking
d=docs/experiments/2026-12-10-stair-rl-prep/preflight
python "$d/closed_loop.py" runs/stair-preflight-split-1210 runs/new-preflight-closedloop runs/matrix-1209 \
  --xml /opt/unitree_mujoco/unitree_robots/g1/g1_29dof.xml --source-commit fa6ead312385fdff79f52fb56406321aef8ac6f5
```

**대상 Isaac SIM 컨테이너 내부**, 저장소 루트에서 해당 Isaac Lab Python으로 실행할 무학습 자산 점검 명령이다. 자산 점검기는 정책이나 물리 스텝을 요청하지 않고 Isaac 초기화 이후의 현재 설정을 읽는다.

```bash
d=docs/experiments/2026-12-10-stair-rl-prep/preflight
python "$d/isaac_asset_probe.py" --headless --device cuda:0 --output /tmp/g1-isaac-asset-preflight.json
```
