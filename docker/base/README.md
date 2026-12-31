<!-- Author: Codex (IIC) -->
# G1 EDU CPU 환경

[이미지 정의](Dockerfile)는 기체 상태 수집과 내장 보행기, 카메라 및 계단 치수 측정에 쓰인 라이브러리 버전을 고정한다. 학습한 계단 정책의 추론 지연은 [GPU 환경](../gpu/README.md#b0-profile)에서 별도로 측정했다.

| 구성 | 역할 |
|---|---|
| Ubuntu 20.04 ARM64, Python 3.8, GCC 9 | Python 기록기와 C++ 제어 모듈의 실행 환경 |
| ROS 2 Foxy, Cyclone DDS 0.10.2 | 센서 메시지와 상태 자료 처리 |
| Unitree SDK2 | C++ 보행 서비스, Python 상태 구독 및 29축 관절 자료 해석 |
| RealSense SDK | D435i 깊이와 센서 보정 정보 수집 |

[하드웨어와 실기 기록](../../docs/real/README.md) · [관절·IMU 기록 형식](../../src/g1stairs/monitoring/README.md) · [온도 판정](../../src/g1_health_monitor/README.md)
