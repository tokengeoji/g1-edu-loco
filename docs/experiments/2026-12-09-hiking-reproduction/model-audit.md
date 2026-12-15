<!-- Author: Codex (IIC) -->
# 공개 모델의 신원과 재사용 범위

연구실의 계단 정책은 저자가 예시로 배포한 Stair MLP다. 논문 v2의 일반 보행 평가, 특화 정책의 실기체 평가, InstinctMJ의 Parkour 체크포인트에는 서로 다른 근거가 있다. 공개 파일의 원소형·입출력 이름·차원·연산 순서·가중치 크기·SHA-256은 원본을 읽어 생성했다. [검사 결과](model-manifest.json) · [검사 코드](audit_models.py)

| 대상 | 출처와 실제 확인 결과 | 재사용 범위 |
|---|---|---|
| PAPER 일반 walking | 다중 지형에서 학습한 일반 정책을 표 2에서 평가. 부록 A.7 표 6은 CNN, MaxPool, 128차원 특징, 게이트 은닉 256, 4개 ELU 전문가(256, 128, 64)를 기술한다. | 프로젝트 ZIP에서 이 평가 모델로 식별된 파일을 찾지 못했다. [부록 A.7](https://arxiv.org/html/2601.07718v2#A1.SS7) · [평가 설계](https://arxiv.org/html/2601.07718v2#A3) |
| PAPER stair specialist | 일반 정책에서 계단·평지로 40,000회 추가 학습. 특화 보행 속도 0.45~0.55 m/s, 옆방향 0. | 최종 논문 평가 개체와 ZIP 예시의 동일성 UNKNOWN. [부록 A.8](https://arxiv.org/html/2601.07718v2#A1.SS8) |
| RELEASE Stair ONNX | `parkour_onboard_preview_stair`. 두 파일 모두 포트명 input → output, float32, 배치 1. 인코더 [1,8,18,32] → Conv(8→4, 3×3, stride 1, pad 1)·ReLU → reshape 2304 → 256 → 256 → 128, 각 투영 후 ReLU. graph에 Pool 연산 없음. Actor [1,896] → 512 → 256 → 128 → 29, 중간 ELU, 마지막 선형. 768 고유감각 뒤에 128 특징을 붙인다. | 고정 ONNX 재생·교사 추론 가능. ZIP의 agent.yaml은 0바이트이며 critic·optimizer·훈련 PT 없음. 동일 MLP의 재개용 PT는 확인한 배포 경로에서 UNKNOWN. [공식 프로젝트](https://project-instinct.github.io/hiking-in-the-wild/) · [배포 ZIP](https://drive.google.com/file/d/10tQylYHdKLVDVnmVHrygLB70neHnPdoF/view) |
| RELEASE Stand ONNX | `stand_onboard`. 입출력과 네트워크 구조는 Stair와 같고 두 ONNX의 SHA는 각각 다르다. env.yaml은 양쪽 바이트 동일. | 저자 전환 절차에서 기립 정책으로 사용. LAB 초기 1초의 영속도 지령은 Stair 정책에 입력한다. [ZIP 목차·그래프](model-manifest.json) |
| RELEASE InstinctMJ PT | `model_57000.pt`, 검증된 SHA, iter=57000. PT의 Actor 게이트 896→4, 전문가 4개 각각 896→256→128→64→29. Critic 게이트 920→4, 전문가는 scalar 출력. 별도 actor/critic CNN, 정책·가치 정규화 통계(5376/5400), AMP 판별기 670→1024→512→1, 각 optimizer 상태 포함. 저장된 agent.yaml은 WasabiPPO, AdamW. | 해당 InstinctMJ 순서·환경에서 재생 가능. 재개에 필요한 상태가 파일에 있으나 학습 재개와 Isaac 호환성은 검증하지 않았다. MuJoCo/Isaac의 관절 열 순서가 다르다. [저자 호환성 안내](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/README.md#attention) · [PT/설정 배포 폴더](https://drive.google.com/drive/folders/1B2AP5MEC5hDF7w5ws9oIiRKStL_gRxhE) |

## AMP 참조 동작

두 배포 경로의 보행 NPZ와 선택 YAML 해시가 각각 같다. NPZ에서 관절명 29개, 50 Hz, joint_pos [18982,29], base_pos_w [18982,3], base_quat_w [18982,4]를 읽었다. 첫 표본부터 마지막까지 379.62초다. 논문은 MPC 합성 보행과 NOKOV 인체 모션을 retarget한 보행 자료를 설명한다. 달리기에 쓴 LAFAN 1.54초는 별도 자료다. 이 NPZ에는 행동 로그확률·보상·깊이 영상이 없다. 논문 라이선스는 CC BY 4.0, InstinctLab/InstinctMJ 코드 저장소는 CC BY-NC 4.0이며, 배포 ZIP과 Drive의 가중치·모션 자체에 적용되는 개별 허가 문구는 UNKNOWN이다. [부록 A.9.1](https://arxiv.org/html/2601.07718v2#A1.SS9.SSS1) · [InstinctLab 라이선스](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/LICENSE) · [InstinctMJ 라이선스](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/LICENSE)

## 파일 검사 재현

개발용 SIM 분석 환경의 저장소 루트에서 아래와 같이 실행했다. 확인된 원본 ZIP과 기존 저자 자산은 읽기 전용 입력이다. 새 PC에서는 공개 ZIP을 받고, PT와 참조 파일은 기존 `simulation/policy/upstream/fetch.py`로 준비한다. 두 소스 경로는 manifest에 기록한 리비전으로 체크아웃한다. Unitree XML은 공개 소스 SHA와 연구실 컨테이너 파일이 일치했다. Stair의 두 ONNX와 env.yaml도 12/7 추론 기록과 일치했다. [해시 대조 기준](../2026-12-07-paper-original/onnx-check.json)

```bash
PYTHONNOUSERSITE=1 /home/jsj/miniconda3/envs/g1-rpl-matched-mujoco/bin/python \
  docs/experiments/2026-12-09-hiking-reproduction/audit_models.py \
  /tmp/hiking-model-a0-verified.zip /home/jsj/g1-edu-loco-sim/runs/instinctmj-author/assets/parkour \
  /tmp/instinctlab-a0 /home/jsj/g1-edu-loco-sim/runs/instinctmj-author/source/InstinctMJ \
  /tmp/hiking-a0-g1_29dof.xml --lab-container jsj-hiking-20261209-lab
```
