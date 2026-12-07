<!-- Author: Codex (IIC) -->
# Unitree G1 EDU

| 목적 | 안내 |
| --- | --- |
| 실기체 조작과 카메라 | [Real · G1에 USB로 연결한 D435i를 Windows에서 보고 보행 조작하기](docs/real/README.md) · [D435i 깊이·기체 상태의 수집 경로](docs/real/stair-data.md) |
| 이 PC에서 시뮬레이터 실행 | [G1 EDU 29축 보행·텔레옵·카메라·LiDAR](docs/sim/README.md) · [카메라·LiDAR의 유효 범위와 사각지대](docs/sim/sensor-limits.md) · [내 장면·코드 적용하기](docs/sim/development.md) · [환경 버전](docs/sim/README.md#sim-versions) |
| 깊이를 보고 계단 오르기 | [같은 컨테이너에서 계단 정책 실행](docs/sim/README.md#stairs) · [깊이에서 관절 목표까지의 처리 과정](docs/sim/stair-data.md) · [관절 한도와 판정](docs/sim/hardware-limits.md) · [단높이·접근 거리별 등반 결과표](docs/experiments/2026-12-07-stair-policy/README.md) |
| 키보드로 걸을 모드 | 연구실 실기체와 MuJoCo에서 `8 → Enter`로 501을 선택한다. [501 보행·802 무이동·500 진입 미확인 기록](docs/teleop-802-501-comparison.md) |
| Unitree의 공식 구성 확인 | [G1 모델, 보행 가중치, 공개 학습 설정과 데이터 출처](docs/locomotion-training-data.md) |
