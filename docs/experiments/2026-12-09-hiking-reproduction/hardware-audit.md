<!-- Author: Codex (IIC) -->
# 하드웨어 적용 범위

2026-12-09에 연구실 SIM 컨테이너에서 정지 상태의 계단 장면을 새로 생성했다. 29개 관절 모두 URDF 축, 직접 토크 액추에이터, 공식 MJCF의 질량·관성·충돌 형상 검사를 통과했다. 적용된 29개 각도·속도·토크 범위가 12월 7일 guard JSON과 수치상 정확히 같았다. CSV의 VERIFIED_SIM은 이 조건에서 검사한 관절측 한계를 가리킨다. 열·전류와 병렬 기구 등 실물 제약의 확인 상태는 항목별로 기록했다. [관절·센서별 CSV](hardware-capability.csv) · [컴파일된 장면 수치](hardware-model.json) · [기존 29축 제한](../2026-12-07-paper-original/edu29-limits.json)

| 자료 | 적용 범위 |
|---|---|
| UNITREE_MJCF / URDF | 29축 모델의 관절·링크·액추에이터 원본. SDK 29 DOF PR/AB 순서를 확인했다. [MJCF](https://github.com/unitreerobotics/unitree_mujoco/blob/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/g1/g1_29dof.xml) · [인덱스](https://github.com/unitreerobotics/unitree_mujoco/blob/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/g1/g1_joint_index_dds.md) · [URDF](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/g1_description/g1_29dof.urdf) |
| G1_EDU / MJL | EDU 제품표의 관절 가동 범위, 무릎 토크와 Unitree RL MJLab의 관절별 모터 대응. 모델의 속도·토크 상한과 제품표의 공통 범위를 사용했다. [제품표](https://www.unitree.com/g1/) · [모터 매핑](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/2d393b4a0b12fa03df4abe09fe63fa45c31675b3/src/assets/robots/unitree_g1/g1_constants.py) |
| SDK / MANUAL / UNITREE_SDK2 | IIC Drive의 SDK 가이드 중 Joint serial number and joint limit, G1 Robot Ankle Joint Control Modes 및 저수준 스레드 설명을 확인했다. ROAS 한국어 사용자 매뉴얼 v1.5.3의 모델 사양(p.6), Calibration과 허리 자유도(p.42–45)를 대조했다. [공식 개발 문서](https://support.unitree.com/home/en/G1_developer/about_G1) · [공개 저수준 예제](https://github.com/unitreerobotics/unitree_sdk2/blob/aaf69cb56c9d5ed63d8b284008ec3a8ab999bec1/example/g1/low_level/g1_ankle_swing_example.cpp) |
| D435I / D400 | D435i 제품의 권장 거리, D400 데이터시트의 VGA 광학 프로필과 광학 기준선. [제품](https://www.realsenseai.com/products/depth-camera-d435i/) · [D400 데이터시트](https://www.realsenseai.com/wp-content/uploads/2025/08/Intel-RealSense-D400-Series-Datasheet-August-2025.pdf) |

**관절과 제어.** CSV의 sdk와 actor_index는 0부터 시작한다. SDK 12–14번 허리 3축만 torso-root Actor → pelvis-root MJCF 변환에 −1을 곱한다. 각 로컬 축, 두 기준 자세, PD 게인, action scale, 20 ms당 최대 목표 변화량을 같은 행에서 볼 수 있다. 무릎에는 제품의 0~165°와 120 N·m를 적용했다(URDF −0.087267 rad, 139 N·m). hip pitch에는 제품의 +154°와 모델의 −2.5307 rad가 각각 좁은 끝값이다. hip roll은 URDF 32 rad/s·88 N·m와 MJLab 20 rad/s·139 N·m에서 20 rad/s·88 N·m를 취한다. 목표 변화량 상한은 연구실의 제한 규칙이다. 실물 펌웨어의 필터 및 20 ms 이내 실제 추론·전송 완료 여부는 UNKNOWN이다. SDK 예제에는 500 Hz 제어 및 송신 스레드가 있다. [guard](../../../simulation/mujoco/g1_hardware.py) · [LAB 제어기](../../../simulation/policy/rollout.py)

**질량·발·접촉.** 기본 무부하 MJCF는 30개 링크 합계 35.112142 kg이다. 배포 자세로 초기화하고 pelvis 원점을 세계 (0, 0, 0.846) m에 두었을 때 전신 질량중심은 (0.029315, 0.000072, 0.775832) m였다. JSON의 각 링크 항목은 질량, 로컬 관성 중심, 주축 프레임 회전(wxyz), 해당 주축에 대한 관성 모멘트를 담는다. EDU 제품 질량은 배터리 포함 약 35 kg 이상이다. 각 발 충돌 형상은 발목 roll 링크 위 반경 5 mm 구 네 개다. 구 중심의 뒤쪽 x=−0.05 m, y=±0.025 m, 앞쪽 x=0.12 m, y=±0.03 m이며 z는 모두 −0.03 m다. 전체 충돌 외곽은 0.18 × 0.07 m다. M2의 최소 going 0.25 m는 모델 발의 앞뒤 외곽보다 0.07 m 길다. 착지 위치와 다관절 도달 가능성은 궤적에서 검사해야 한다. 발 mesh는 시각화 용도다. 디딤면의 모델 마찰 [1, 0.005, 0.0001]은 미끄럼·비틀림·구름 계수이며 실제 신발/계단 조합의 값은 UNKNOWN이다. [관성·충돌 형상](hardware-model.json) · [모델 검사](../../../simulation/mujoco/g1_model_check.py)

**병렬 기구와 모터.** 실물에서 좌우 발목과 허리 pitch/roll은 A/B 모터가 병렬 링크를 구동한다. PR 좌표의 각도·속도·토크 범위로 자세에 따른 AB 모터 한계나 기계적 간섭을 평가할 수 없다. 기존 현장 기록은 mode_machine=5, 허리 3축의 움직임, 당시 앱 잠금 해제를 뒷받침한다. 개별 기체의 영점, 발의 압축, 충격 허용치, 연속 토크·피크 지속시간·토크-속도 곡선, 전류/권선 온도·배터리 전압에 따른 출력 저하 한도는 UNKNOWN이다. 80°C는 연구실 모니터 경보 설정이다. [현장 기록](../../teleop-802-501-comparison.md) · [공개 모델 검사 범위](../../sim/hardware-limits.md)

**카메라.** URDF의 torso→d435_link는 xyz=(0.0576235, 0.01753, 0.41987) m, rpy=(0, 0.8307767, 0) rad이다. 저자 배포 정책 광선 원점은 torso 기준 (0.048799, 0.010000, 0.437803) m이며 회전은 JSON의 정규화 전 wxyz에 기록했다. 링크 원점과 광선 원점의 오프셋을 실물 장착 오차로 환산할 보정값은 UNKNOWN이다. 정책 격자 89.51° × 58.29°에는 각 눈의 VGA 공칭 시야 75° × 62°와 기준선 50 mm의 가시성 검사를 추가한다. 640×480 전방 측정 장면은 별도로 72.935° × 58°를 쓴다. 실물 VGA 수신 기록 82장/4초와 별도 관측 약 30 Hz는 센서→제어의 시간 지연 분포를 제공하지 않는다. 개별 광학 장착 오차, 질감·조도별 결측 및 깊이 오차와 USB 지연은 UNKNOWN이다. [정책 모델](hardware-model.json) · [별도 전방 프레임](../2026-12-07-stair-policy/camera-sample/frame.json) · [기존 실물 수신 기록](../../camera-check.md)

**개발 PC의 SIM 컨테이너로 재확인.** 저장소 루트에서 실행한다. 아래 스크립트는 기존 ONNX/YAML, 기본 MJCF를 검증하고 배포 자세에서 forward만 수행한다. JSON에는 확인한 파일별 SHA-256 및 구현 버전이 포함된다.

```bash
d=docs/experiments/2026-12-09-hiking-reproduction
docker exec -i -w /workspace jsj-g1-mujoco-official python3 - < "$d/inspect_hardware.py" > /tmp/hiking-hardware-check.json
cmp "$d/hardware-model.json" /tmp/hiking-hardware-check.json
```
