<!-- Author: Codex (IIC) -->
# MuJoCo 창에서 G1과 머리 깊이 입력을 보며 정책 실행하기

현재 연구실 개발 PC에서는 기존 MuJoCo 컨테이너에서 `g1 stairs run`으로 실행한다. MuJoCo 3.2.3에서는 깊이가 별도 창에 뜬다. 아래 직접 설치 절차는 MuJoCo 3.3.7 환경에 해당한다. [단일 컨테이너에서 실행하기](../../docs/sim/README.md#stairs) · [수신·추론·저장한 데이터 예시](../../docs/sim/stair-data.md) · [연구실 PC의 계단 보행 결과](../../docs/experiments/2026-12-07-stair-policy/README.md)

별도 Ubuntu 22.04 시뮬레이션 PC에서 [공통 설치](../README.md)를 마친 다음, 그 PC의 그래픽 데스크톱에서 실행한다. 이 프로그램은 논문 저자의 공개 Stair ONNX를 불러와 Unitree의 29관절 G1 모델에 적용한다. 몸통 장착 위치에서 초당 30회 깊이를 측정하고, 정책이 초당 50회 가장 최근 깊이와 기체 상태로 관절 목표를 만든다. 로봇 네트워크나 USB 카메라는 필요 없다. 논문 저자가 직접 배포한 공식 MuJoCo 환경도 별도로 사용할 수 있다. [InstinctMJ 설치·재생](instinctmj-ko.md)

## 1. 모델 준비

**시뮬레이션 PC · 저장소 루트**

```bash
source simulation/.venv/bin/activate
python simulation/policy/prepare.py
```

준비 명령은 저자의 ZIP에서 `parkour_onboard_preview_stair` 모델 파일 두 개와 설정을 받아 SHA-256을 검증하고 `simulation/vendor/hiking_stair`에 설치한다. 자동 다운로드가 막히면 [저자 공개 ZIP](https://drive.google.com/file/d/10tQylYHdKLVDVnmVHrygLB70neHnPdoF/view)을 받은 뒤 `python simulation/policy/prepare.py --archive "$HOME/Downloads/data&model.zip"`을 실행한다.

## 2. 정지한 상태에서 창을 열고 직접 시작

중간 초기화 없는 정면 연속 코스는 `--terrain stairs_up_down`과 `--landing-hold-s 1`로 실행한다. 상단 통과, 양방향 단별 교대 지지, 하단 양발 정지를 따로 기록한다. 실행에 필요한 전체 인자와 원자료는 실험 보고서에 있다. [50회 결과와 재현 명령](../../docs/experiments/2026-12-10-continuous-stairs/README.md)

**시뮬레이션 PC · 계단 장면**

```bash
run="simulation/runs/stairs-$(date +%Y%m%d-%H%M%S)"
python simulation/policy/rollout.py --viewer --show-depth \
  --terrain stairs --steps 4 --step-height 0.05 --step-depth 0.35 \
  --speed 0.5 --seconds 12 --output "$run"
```

창이 뜨면 **PAUSED**와 시뮬레이션 시각 **0.000 s**를 확인한다. G1과 계단을 마우스로 둘러본 뒤 MuJoCo 창을 클릭한다. 단수·단높이·디딤 깊이는 장면을 만들기 위해 입력하는 설계값이다. 거리의 단위는 m다.

| 조작 | 창에서 보이는 동작 |
|---|---|
| 왼쪽 버튼 드래그 / 오른쪽 버튼 드래그 / 휠 | 카메라 회전 / 화면 이동 / 확대·축소 |
| `N` | 정책 입력과 물리를 한 제어 주기(20 ms)만 진행한 뒤 정지한다. 왼쪽 아래에 인코더에 들어간 가장 최근 깊이 영상과 촬영 시각이 표시된다. |
| Space | 연속 실행을 시작하거나 일시정지한다. 처음 1초의 시뮬레이션 시간 동안 목표 속도는 0이며 그 뒤 `--speed`를 적용한다. 일시정지 중에는 시뮬레이션 시각이 멈춘다. |
| `Q` 또는 창 닫기 | 현재 세션을 닫고 터미널에 결과를 출력한다. 시간 제한, 관절 한도 초과, 낙상 또는 상단 도달로 계산이 끝나면 마지막 자세와 판정이 화면에 남는다. `Q`를 눌러 기록 저장을 마친다. |

깊이 영상에서 검정은 0 m, 흰색은 2.5 m의 정규화 상한이다. 32×18 영상을 확대해 보여준다. 시작 전에 `No policy sample yet`가 표시되며 첫 번째 스텝부터 영상이 갱신된다. 화면 왼쪽 위의 `sim`은 물리를 진행한 후의 시각이고 깊이 옆에는 정책이 사용한 마지막 촬영 시각이 표시된다. 마우스로 관찰 시점을 바꿔도 G1 몸통에 고정된 정책용 카메라는 같은 자세를 유지한다.

| 옵션 | 사용법 |
|---|---|
| `--terrain stairs` | `--steps` 단수, `--step-height` 단높이(m), `--step-depth` 한 단의 수평 깊이(m)를 정한다. |
| `--viewer`, `--show-depth` | 첫 옵션은 정지 상태의 시각화 창을 열고, 두 번째는 정책 입력을 창에 겹쳐 표시한다. 두 옵션을 모두 생략하면 창 없이 즉시 계산한다. |
| `--speed`, `--seconds` | 각각 전진 지령(m/s)과 최대 시뮬레이션 시간(s)이다. 화면에서 기다리거나 일시정지한 시간은 제외된다. |
| `--output` | 새 실험 디렉터리를 지정한다. 기존 디렉터리를 지정하면 덮어쓰기를 막기 위해 중단한다. 생략하면 터미널로 결과만 확인한다. |

## 3. 내 실행에서 생성된 기록 확인

위 명령에 사용한 터미널에서 창을 닫고 아래를 실행한다.

```bash
cat "$run/result.json"
head "$run/trajectory.csv"
```

| 결과 또는 파일 | 확인할 내용 |
|---|---|
| `cancelled_before_start` | 스텝을 한 번도 실행하지 않고 창을 닫았다. CSV에는 헤더만 쓰이고 정책 깊이 파일은 생성되지 않는다. |
| `viewer_closed` | 계산을 진행하다 사용자가 종료했다. 종료 전까지의 궤적을 확인한다. |
| `time_limit` | 설정한 시뮬레이션 시간이 끝났다. |
| `fall`, `landing_reached` | 각각 이 프로그램의 낙상, 상단 도달 판정이 충족되었다. `result.json`에는 해당 세션의 시각·버전·장면 규격이 함께 기록된다. |
| `hardware_limit_exceeded` | 2 ms 물리 스텝에서 관절각·각속도·액추에이터 토크 중 한도가 넘어간 상태를 검출해 직전 수락 상태로 되돌렸다. `result.json`의 `hardware_limits`에는 해당 관절·초과량·거부 시각·마지막 수락 시각과 명령 제한 횟수가 있다. |
| `policy_depth_sensor` | 촬영·추론 주파수, 두 눈 시야·거리·해상도·깊이 단위, 촬영 횟수, 같은 촬영본을 다시 사용한 추론 횟수, 마지막 관측 시각과 실물에서 검증할 항목을 기록한다. |
| `hardware_qualified_landing` | `result.json`의 이 값이 참이면 모델 한도 검사와 상단 도달 판정을 모두 통과했다. |
| `trajectory.csv` | 한 제어 주기 동안 수락된 물리 스텝이 있을 때 마지막 수락 시각·몸통 위치·상방축 수직 성분·좌우 발의 상단 접촉, 해당 주기의 속도 지령·깊이 범위, 촬영 시각(`depth_exposure_s`)·추론 당시 지연(`depth_age_at_inference_s`)·원시 유효 픽셀 개수를 한 행에 기록한다. |
| `depth_approach.png/.npz` | 몸통이 코스 시작 20 cm 앞에 도달했을 때 실제 입력한 깊이 8장이다. 해당 위치에 도달한 실행에서 생성된다. |
| `depth_last8.png/.npz` | 마지막으로 실행한 정책 입력 8장이다. NPZ에는 원래의 `float32[8,18,32]` 텐서와 촬영 시각·몸통 위치·속도·상대 시각이 들어 있다. `latest_raw_axial_m`은 마지막으로 사용한 촬영본의 36×64 광축 깊이(m)이고 결측은 NaN이다. PNG의 왼쪽 위는 가장 오래된 관측, 오른쪽 아래는 가장 최근 관측이다. |

실제 보행을 한 후에는 아래와 같이 원본 입력을 열 수 있다. `N` 한 번만 눌렀다면 초기 이력에는 첫 관측이 반복하여 채워진다.

```bash
xdg-open "$run/depth_last8.png"
python - "$run/depth_last8.npz" <<'PYTHON'
import sys
import numpy as np
with np.load(sys.argv[1]) as sample:
    print("encoder frames:", sample["frames"].shape, sample["frames"].dtype)
    print("simulation time:", sample["sim_time_s"], "seconds")
    print("frame ages (s):", -sample["frame_offsets_s"])
PYTHON
```

상단 도달은 몸통이 상단 코스 안쪽에 있고 해당 지형보다 0.5 m 초과로 높으며, 몸통 상방축의 수직 성분이 0.8을 넘고, 최근 0.5초에 좌·우 발이 각각 상단에 접촉한 상태를 0.25초 이상 유지한 경우다. 낙상 판정은 몸통 높이 0.40 m 미만, 상방축의 수직 성분 0.50 미만 또는 유한하지 않은 위치 상태에 적용한다. 각 판정은 이번 실행의 물리 상태로 계산한다. 계단 치수만 먼저 측정하려면 [깊이 카메라 가이드](../mujoco/README.md)를 따른다.

이전 개발 환경에서 한 설치·동작 확인의 조건은 따로 정리했다. [개발 환경 점검 기록](../docs/development-check.md)

## 관측·동작 대응과 차이

| 항목 | 이 실행 프로그램에서 사용한 값과 출처 |
|---|---|
| 관측 순서 | 저자 ONNX 배포 순서대로 몸통 각속도 ×0.25, 몸통 좌표계의 중력 단위벡터, 3축 속도 지령, 기본 자세 대비 29개 관절각, 관절 각속도 ×0.05, 직전 원시 행동 29개. 각 항목별로 8개 시점을 오래된 순으로 이어 총 768개다. |
| 깊이 처리 | 저자의 89.51°×58.29° 격자(64×36)에서 양쪽 눈이 모두 볼 수 있는 0.30~3.00 m 광축 깊이를 mm 단위로 반올림한다. 18행·좌우 16열을 잘라 32×18로 만든 뒤, 결측과 2.5 m 이상을 2.5 m로 채우고 3×3 가우시안 필터와 정규화를 적용한다. 100 ms 간격의 제어 이력 8개에서 실제 촬영 시각을 기록한다. |
| 추론 | 공개 `0-depth_encoder.onnx`가 `[1,8,18,32]`를 특징 128개로 바꾼다. 고유감각·지령 768개 뒤에 128개를 붙여 `actor.onnx`에 `[1,896]`를 입력하고 29개 행동을 받는다. 분석 모듈에서 계산한 단높이나 지형 정답은 정책에 입력하지 않는다. |
| 관절·구동 | 저자의 `G1_29Dof_TorsoBase.sim_joint_names` 순서로 명명된 29개 관절을 매핑한다. 골반 루트인 Unitree MJCF와 몸통 루트인 학습 모델 사이에서 허리 pitch/roll/yaw 세 관절의 입력·출력 부호를 모두 변환한다. 정책의 기본 자세·관절별 행동 배율·PD 게인은 배포 YAML에서 읽는다. 관절의 추가 관성(`armature`)은 Unitree MJCF 값을 사용한다. 관절 목표의 위치·변화율과 각 물리 스텝의 토크를 제한한 뒤 계산된 상태를 검사한다. [한도 출처와 적용 방식](../../docs/sim/hardware-limits.md) |
| 이식 조건 | 제어는 50 Hz, MuJoCo 물리는 500 Hz에서 명시적 PD 토크를 적용한다. 저자 Isaac Lab 설정의 물리 엔진·접촉 모델·신발 충돌 형상·학습 시 무작위 지연을 복제하지 않았다. PC2의 640×480·30 Hz 설정에 맞춰, 각 촬영 예정 시각에 도달한 첫 2 ms 물리 스텝에서 촬영한다. 50 Hz 추론 사이에 새 프레임이 없으면 이전 것을 재사용한다. 추가 전송 지연은 0으로 가정한다. |
| 카메라 방향 | 저자 ZIP의 `scene.camera.offset`에서 몸통 기준 위치와 회전값을 직접 읽는다. 저자의 InstinctLab 명목 머리 카메라 설정과 일치하며, 수직으로 선 몸통 기준 광축은 앞쪽에서 약 48° 아래를 향한다. |

인코더와 actor는 원본 파일 그대로다. Unitree 공장 보행 FSM 501/802 및 `LocoClient.Move`는 이 정책의 인터페이스에 포함되지 않는다. 훈련용 `.pt`와 학습 옵티마이저 상태는 해당 ZIP에 없다. 저자의 InstinctLab `play.py --load_run`은 학습 체크포인트를 먼저 연다. 이 ZIP으로 실행할 때는 위 런처를 사용한다. Isaac 학습 설정은 별도이며, 저자가 고정한 Isaac Sim 5.1.0 요구사항 표는 최소 VRAM 16 GB를 제시한다. [저자 훈련·재생 코드](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/source/instinctlab/instinctlab/tasks/parkour/scripts/play.py) · [설치 버전](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/README.md) · [NVIDIA 요구사항](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)

**정책 카메라의 센서 한계.** 양쪽 적외선 광학 중심 간격을 50 mm로 두고 D435i VGA(4:3)의 명목 시야 75°×62°를 각 눈에 적용한다. 왼쪽 눈이 본 점으로 오른쪽 눈에서도 광선을 쏜다. 모서리에 가려지거나 두 시야의 공통 영역 밖이면 결측으로 기록한다. 실물 SDK에서 받아야 할 개별 보정값·장착 오차, 재질·조명에 따른 스테레오 정합 실패, 전송 지연·드롭은 아직 실측 전이다. 0.30~3.00 m는 제조사의 권장 측정 영역을 채택한 실험 설정이고, 1 mm는 기록 단위다. 두 눈의 기하를 저자의 64×36 광선에서 직접 계산한다. [RealSense D435i 제품 사양](https://www.realsenseai.com/products/depth-camera-d435i/) · [D400 데이터시트의 FOV 표](https://www.realsenseai.com/wp-content/uploads/2025/08/Intel-RealSense-D400-Series-Datasheet-August-2025.pdf#page=67) · [센서 및 촬영 코드](stair_depth.py)

**구현 근거**

- 저자가 공개한 관측, 머리 카메라 자세·해상도, 50 Hz 제어 그리고 계단 훈련 속도 범위 0.45~0.8 m/s는 동일 커밋의 환경 설정에서 확인할 수 있다. [InstinctLab parkour 환경](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/source/instinctlab/instinctlab/tasks/parkour/config/parkour_env_cfg.py)
- 관절 순서·부호와 두 ONNX를 연결하는 순서는 저자의 배포 코드에서 확인한다. [로봇 매핑](https://github.com/project-instinct/instinct_onboard/blob/b6965a4202d8dceaf163dd95edb7742ed5d65e38/instinct_onboard/robot_cfgs.py) · [저자 ONNX 연결](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/source/instinctlab/instinctlab/tasks/parkour/scripts/onnxer.py)
- 모델·설정 파일별 SHA-256과 ZIP 내부 경로는 설치 스크립트에 고정했다. [검증 스크립트](prepare.py) · [Unitree 29관절 MuJoCo 모델](https://github.com/unitreerobotics/unitree_mujoco/blob/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/g1/g1_29dof.xml)
