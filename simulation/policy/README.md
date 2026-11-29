<!-- Author: Codex (IIC) -->
# 머리 깊이 영상으로 29관절 보행 정책 실행

전용 Ubuntu 22.04 시뮬레이터 PC에서 가상 G1이 계단·경사로 앞에서 보는 깊이 영상과 관절 상태를 저자의 학습 가중치에 넣고, 출력을 매 순간 MuJoCo에 다시 적용한다. 실험에 필요한 센서는 몸통과 함께 움직이는 머리 위치의 가상 깊이 카메라 하나다. 실행 중에는 G1 네트워크, SDK 제어 서비스, RealSense USB 장치가 필요하지 않다. 이 실행 프로그램은 IIC가 구현한 MuJoCo 이식판이며 Unitree 모델과 원본 ONNX를 사용한다. 논문 저자가 배포한 별도의 MuJoCo 환경·체크포인트 실행 절차도 제공한다. [저자 공식 MuJoCo 경로](instinctmj-ko.md) · [가상 PC 설치](../README.md)

## 처음 실행

아래 명령은 모두 **별도의 Ubuntu 22.04 시뮬레이션 PC, 저장소 루트**에서 실행한다. 먼저 상위 문서의 `bash simulation/setup.sh`를 완료한다.

```bash
source simulation/.venv/bin/activate
python simulation/policy/prepare.py
python simulation/policy/rollout.py --terrain stairs --seconds 10 --output simulation/runs/sim-stairs-01
python simulation/policy/rollout.py --terrain ramp --seconds 10 --output simulation/runs/sim-ramp-01
```

첫 명령으로 가상환경을 활성화한 다음 저자의 공개 ZIP에서 `parkour_onboard_preview_stair`의 ONNX 두 개와 환경 설정만 설치한다. 파일 위치는 `simulation/vendor/hiking_stair`다. ZIP과 세 파일의 SHA-256을 검증한다. 직접 다운로드가 막히면 저자의 Drive에서 원본 ZIP을 받아 아래와 같이 설치한다. [저자 공개 파일](https://drive.google.com/file/d/10tQylYHdKLVDVnmVHrygLB70neHnPdoF/view)

**시뮬레이션 PC · 브라우저로 받은 ZIP 사용**

```bash
python simulation/policy/prepare.py --archive "$HOME/Downloads/data&model.zip"
```

화면을 보려면 런처에 `--viewer`를 추가한다. 기본값은 그래픽 창이 없는 CPU 실행이다. 각 실험은 새 출력 디렉터리에 저장한다. 지형 기본값은 계단이며 처음 1초 동안 전진 지령은 0, 이후 0.5 m/s다.

**시뮬레이션 PC · 화면으로 경사로 관찰 또는 한 변수만 바꾸어 계단 재실험**

```bash
python simulation/policy/rollout.py --terrain ramp --seconds 10 --viewer
python simulation/policy/rollout.py --terrain stairs --speed 0.65 --seconds 10 --output simulation/runs/sim-stairs-speed065
python simulation/policy/rollout.py --terrain flat --seconds 10 --output simulation/runs/sim-flat-01
```

## 실제 정책이 본 영상 확인

`trajectory.csv`에는 20 ms마다 몸통 위치, 몸통의 위쪽 축과 수직축의 정렬 정도, 속도 지령, 정규화된 깊이 범위와 양발의 상단 접촉 상태를 기록한다. 상태·접촉은 물리 스텝 직후, 영상·명령은 해당 스텝 직전 값이다. `result.json`에서 결과, 종료 시각, 최대 전진 거리와 지형 규격을 확인할 수 있다.

코스 시작 20 cm 앞에 몸통이 도달하면 `depth_approach.png`, 마지막 정책 입력에서는 `depth_last8.png`를 저장한다. 각 그림은 **실제로 인코더에 사용한 8장**을 왼쪽 위부터 시간순으로 표시한다. 오른쪽 아래가 가장 최근 영상이다. 밝을수록 멀며 흰색은 2.5 m 포화값이다. 초기 이력을 채울 때에는 첫 관측을 반복한다. 같은 이름의 NPZ에는 표시용 확대 전 `float32[8,18,32]`와 시각·몸통 위치·속도·상대 프레임 시각을 보관한다.

**시뮬레이션 PC · 실제 입력 텐서와 시각 확인**

```bash
xdg-open simulation/runs/sim-stairs-01/depth_approach.png
python - <<'PY'
import numpy as np
with np.load("simulation/runs/sim-stairs-01/depth_approach.npz") as sample:
    print("encoder frames:", sample["frames"].shape, sample["frames"].dtype)
    print("simulation time:", sample["sim_time_s"], "seconds")
    print("input ages (s):", -sample["frame_offsets_s"])
PY
```

## 검증 결과

고정한 x86_64 Linux 환경에서 Python 3.10, MuJoCo 3.3.7, ONNX Runtime 1.23.2의 CPU 실행으로 확인했다. 첫 지령, 모델, 카메라, 시작 자세와 코스가 동일하다. 사용자의 RTX 3080 PC에서 직접 얻은 수치는 아니다.

| 가상 지형 | 전진 지령 | 관찰한 결과 | 시뮬레이션 시각 | 몸통의 최대 전진 거리 |
|---|---:|---|---:|---:|
| 평지 | 0.50 m/s | 10초까지 보행 유지 | 10.00 s | 5.271 m |
| 12° 경사로 | 0.50 m/s | 상단 도달, 양발 접촉 관측 | 5.66 s | 2.509 m |
| 15 cm 단높이 · 35 cm 디딤면 · 4단 | 0.50 m/s | 상단 접촉 전에 낙상 | 3.28 s | 1.337 m |
| 같은 계단 | 0.65 m/s | 상단 접촉 전에 낙상 | 3.02 s | 1.345 m |

`landing_reached`는 이 실험의 판정이다. 몸통이 상단의 코스 안쪽에 있고 높이가 상단보다 0.5 m 넘게 높으며 몸통 상방축의 수직 성분이 0.8을 넘고, 최근 0.5초에 **각 발이 상단과 접촉**한 상태가 0.25초 이상 지속되어야 한다. 낙상 판정은 몸통 높이 0.40 m 미만 또는 상방축의 수직 성분 0.50 미만 등이다. 이 결과로 G1-EDU의 계단 등반 한계나 논문 성공률을 추정할 수 없다. 같은 코스에서 깊이 기반 치수 계산만 독립 검증하려면 [시뮬레이션 안내](../README.md)를 따른다.

계단 접근 시점(2.38 s)에서 카메라가 행동에 영향을 주는지도 따로 확인했다. 동일한 768개 고유감각·명령 입력을 유지하고 깊이 스택만 모두 0으로 바꾸자, 인코더 특징의 최대 절대차가 4.3263이었고 29개 관절의 원시 행동이 모두 바뀌었다(절대차 1e-5 초과). 최대 행동 차이는 오른쪽 고관절 pitch의 0.8204였다. 이 값은 원시 네트워크 출력 단위이며, 해당 스텝의 새 행동을 기체에 적용한 실험은 아니다.

## 관측·동작 대응과 차이

| 항목 | 이 실행 프로그램에서 사용한 값과 출처 |
|---|---|
| 관측 순서 | 저자 ONNX 배포 순서대로 몸통 각속도 ×0.25, 몸통 좌표계의 중력 단위벡터, 3축 속도 지령, 기본 자세 대비 29개 관절각, 관절 각속도 ×0.05, 직전 원시 행동 29개. 각 항목별로 8개 시점을 오래된 순으로 이어 총 768개다. |
| 깊이 처리 | 몸통에 부착된 가상 핀홀의 64×36 광선으로 매 20 ms에 광축 방향 깊이를 구한다. 위쪽 18행, 좌우 16열씩 제거하여 32×18로 만들고 3×3 가우시안 필터와 0~2.5 m 정규화를 적용한다. 100 ms 간격의 8프레임으로 시간 범위 0.7 s를 구성한다. |
| 추론 | 공개 `0-depth_encoder.onnx`가 `[1,8,18,32]`를 특징 128개로 바꾼다. 고유감각·지령 768개 뒤에 128개를 붙여 `actor.onnx`에 `[1,896]`를 입력하고 29개 행동을 받는다. 분석 모듈에서 계산한 단높이나 지형 정답은 정책에 입력하지 않는다. |
| 관절·구동 | 저자의 `G1_29Dof_TorsoBase.sim_joint_names` 순서로 명명된 29개 관절을 매핑한다. 골반 루트인 Unitree MJCF와 몸통 루트인 학습 모델 사이에서 허리 pitch/roll/yaw 세 관절의 입력·출력 부호를 모두 변환한다. 검증한 배포 YAML의 기본 자세, 관절별 행동 배율, PD 게인, armature 및 토크 한계를 읽는다. MuJoCo에서 실제 모터 범위도 적용된다. |
| 이식 조건 | 제어는 50 Hz, MuJoCo 물리는 500 Hz에서 명시적 PD 토크를 적용한다. 저자 Isaac Lab 설정의 물리 엔진·접촉 모델·신발 충돌 형상·학습 시 무작위 지연을 복제하지 않았다. 이 비교에서는 영상 지연 0프레임을 사용한다. |
| 카메라 방향 | 저자 ZIP의 `scene.camera.offset`에서 몸통 기준 위치와 회전값을 직접 읽는다. 저자의 InstinctLab 명목 머리 카메라 설정과 일치하며, 수직으로 선 몸통 기준 광축은 앞쪽에서 약 48° 아래를 향한다. |

인코더와 actor는 원본 파일 그대로다. Unitree 공장 보행 FSM 501/802 및 `LocoClient.Move`는 이 정책의 인터페이스에 포함되지 않는다. 훈련용 `.pt`와 학습 옵티마이저 상태는 해당 ZIP에 없다. 저자의 InstinctLab `play.py --load_run`은 학습 체크포인트를 먼저 연다. 이 ZIP으로 실행할 때는 위 런처를 사용한다. Isaac 학습 설정은 별도이며, 저자가 고정한 Isaac Sim 5.1.0 요구사항 표는 최소 VRAM 16 GB를 제시한다. [저자 훈련·재생 코드](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/source/instinctlab/instinctlab/tasks/parkour/scripts/play.py) · [설치 버전](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/README.md) · [NVIDIA 요구사항](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)

**구현 근거**

- 저자가 공개한 관측, 머리 카메라 자세·해상도, 50 Hz 제어 그리고 계단 훈련 속도 범위 0.45~0.8 m/s는 동일 커밋의 환경 설정에서 확인할 수 있다. [InstinctLab parkour 환경](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/source/instinctlab/instinctlab/tasks/parkour/config/parkour_env_cfg.py)
- 관절 순서·부호와 두 ONNX를 연결하는 순서는 저자의 배포 코드에서 확인한다. [로봇 매핑](https://github.com/project-instinct/instinct_onboard/blob/b6965a4202d8dceaf163dd95edb7742ed5d65e38/instinct_onboard/robot_cfgs.py) · [저자 ONNX 연결](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/source/instinctlab/instinctlab/tasks/parkour/scripts/onnxer.py)
- 모델·설정 파일별 SHA-256과 ZIP 내부 경로는 설치 스크립트에 고정했다. [검증 스크립트](prepare.py) · [Unitree 29관절 MuJoCo 모델](https://github.com/unitreerobotics/unitree_mujoco/blob/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/g1/g1_29dof.xml)
