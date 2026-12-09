<!-- Author: Codex (IIC) -->
# 종료 순간의 입력과 물리 반응

첫 줄은 실제 정책이 소비한 SIM 광축 깊이와 결측 마스크이고 다음 8장은 마지막 인코더가 사용한 전처리 영상이다. 아래 그래프는 마지막 0.9초의 신체 관측·깊이 특징, 행동, 관절 목표·실제각, 토크, 각속도 및 양발 여유 높이를 같은 SIM 시각으로 표시한다. 검은 세로선은 마지막 후보 시각이다. 거부 후보는 마지막 점 하나다. 상단 도달에서는 왼쪽 무릎을 예시로 선택했다.

- M0-stairs05-v050-r1, left_knee_joint, landing. [시간 그래프](figures/landing_reached-landing-left_knee_joint.png)
- M0-stairs075-v050-r1, waist_pitch_joint, q_post_rad. [시간 그래프](figures/hardware_limit_exceeded-q_post_rad-waist_pitch_joint.png)
- M0-stairs15-a125-v050-r1, left_hip_roll_joint, q_post_rad. [시간 그래프](figures/hardware_limit_exceeded-q_post_rad-left_hip_roll_joint.png)
- M0-stairs15-v050-r1, left_knee_joint, dq_post_rad_s. [시간 그래프](figures/hardware_limit_exceeded-dq_post_rad_s-left_knee_joint.png)
- M0-stairs15-v060-r1, left_ankle_roll_joint, q_post_rad. [시간 그래프](figures/hardware_limit_exceeded-q_post_rad-left_ankle_roll_joint.png)
- M1-h050-s1001, right_ankle_roll_joint, q_post_rad. [시간 그래프](figures/hardware_limit_exceeded-q_post_rad-right_ankle_roll_joint.png)
- M1-h075-s1001, left_ankle_pitch_joint, q_post_rad. [시간 그래프](figures/hardware_limit_exceeded-q_post_rad-left_ankle_pitch_joint.png)
- M2-h050-n4-g25-s1003, right_ankle_pitch_joint, q_post_rad. [시간 그래프](figures/hardware_limit_exceeded-q_post_rad-right_ankle_pitch_joint.png)
- M4-h050-stop, left_knee_joint, landing. [시간 그래프](figures/landing_stabilized-landing-left_knee_joint.png)
