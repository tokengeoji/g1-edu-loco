<!-- Author: Codex (IIC) -->
# Google Drive 보행 연구 자료실

[개요](../README.md) · [실험 문서](experiments/README.md) · [검증 기준](../evaluation/README.md) · [프로젝트 전체](https://drive.google.com/drive/folders/1wQf9P46GtWrGr6corPcJYHpGy-Dc_4Q_)

GitHub에서 실험 결과, 실패 원인, 영상별 기록 범위를 읽을 수 있다. Drive 원본에는 기존 열람 권한이 적용된다. 2026년 12월 31일 기준이다.

## 실기와 영상

| 찾는 자료 | GitHub에서 읽기 | Drive에서 열기 |
|---|---|---|
| 영상과 관절 기록 | [시도별 영상과 관절 CSV 대조표](experiments/2026-12-30-pc2/replay.md) | [실기 비교 6개](https://drive.google.com/drive/folders/1hpigmtJ7lEC-cwuq42ebYC7shOm-AbDw) · [두 엔진 재생 22건](https://drive.google.com/drive/folders/18KenrQ-Kn0ATRM1B02V2viK0Qv42a4km) · [관절 CSV](https://drive.google.com/drive/folders/1W57p4fIZ17WDOdcuzzbsHqdngXjxPU6k) |
| 제어권 인계와 종료 사유 | [최근 7건과 전체 22건](experiments/2026-12-30-pc2/README.md) · [29축 집계](experiments/2026-12-30-pc2/all_by_axis.csv) | [보고서](https://drive.google.com/drive/folders/1XSOdxUKO4ILZXHQNcQLH5lHfbbtf-kcm) · [기록 색인](https://drive.google.com/file/d/1mRuca_MSfzqPsQ7Y6zYU41b5OUz1xw5Z/view) · [인계 원본](https://drive.google.com/drive/folders/1jHZcIpr4njvjT2nqej4x57dTFRmR5e-x) |
| 실측과 시뮬레이션 비교 | [영상 분석](experiments/2026-12-30-pc2/video-review.md) · [하중과 지연](experiments/2026-12-30-pc2/transfer.md) | [영상 분석 PDF](https://drive.google.com/file/d/1xUeF1S8g9tCm_QX3TksWhggErPf4XPqd/view) · [전환 분석 PDF](https://drive.google.com/file/d/1I1Ay4Qz9QCnuNxHsW9hJ1SEdyShRqVFv/view) · [물리 틱](https://drive.google.com/drive/folders/19OVl6mXrXRTI-2PQt9sUtOTrlfSFschj) |
| 센서와 문제 해결 | [평지 보행](teleop-802-501-comparison.md) · [트러블슈팅](real/troubleshooting.md) | [이전 센서 기록](https://drive.google.com/drive/folders/1CPZc77JPepmysmJYPw6ujH28ymddPICJ) · [진단 자료](https://drive.google.com/drive/folders/1iUEQA_s0wqhWF8kiEQIlhgHzvqoyQs9D) · [실기 전체](https://drive.google.com/drive/folders/17PHHJVf9ROQRDhpbHAORPFF62SffbzMK) |

## 가중치와 학습 이력

| 기록 | GitHub에서 읽기 | Drive에서 열기 |
|---|---|---|
| GPU 0 · 혼합 4단 | [U952 검증](experiments/2026-12-27-stairs/gpu0_u952.md) | [전체](https://drive.google.com/drive/folders/1ayuBwKEycrhHdOJ6NsHuCsFbLcpUwBoe) · [U952 학습 묶음](https://drive.google.com/file/d/1rw7MzxdtnXwB2fXIsSXYbLJVI1sNlv3y/view) · [SHA-256](https://drive.google.com/file/d/1S6v09yPZRgL39SamwX1DR0pn2twF5gOm/view) |
| GPU 1 · 18 cm 10단 | [U1558 검증](experiments/2026-12-27-stairs/gpu1_u1558.md) | [전체](https://drive.google.com/drive/folders/10uETNSmP3ktucsrnWU8DPq81F0FG5ueE) · [U1558 학습 묶음](https://drive.google.com/file/d/1j8kMoqAmT67XwpBC8knN1Q57Crx6FRkZ/view) · [SHA-256](https://drive.google.com/file/d/1BZUZv5AeUSJ1eVaYhvUswhxdjJLnw8x4/view) |
| B0 · U346과 F200 | [제어기 구성](real/stair-policy.md) · [보정 분리 시험](experiments/2026-12-31-f200-ablation.md) | [B0 정책](https://drive.google.com/file/d/1fMSPjaXWvxIrje8b0gclfgz4F067vkxR/view) · [당시 정책과 코드](https://drive.google.com/drive/folders/1YZyyX4HnCA-LW4Ap87ZUsWKqIpGpykS4) |
| 로컬 PPO | [고정 자세 비교표](experiments/2026-12-31-b0-adaptation/README.md) | [B12750 연구용](https://drive.google.com/file/d/1-n_kK7MpIKwhRWWy2OhLiak2VW9xTTau/view) · [B13200](https://drive.google.com/file/d/1SM_ib8Zyyiwr36Z_d2INECgDPePsyL1d/view) · [B13200 평가](https://drive.google.com/file/d/1RiNy6nmirdmQ69_ww1mGtrXxdkCAM0X6/view) |
| 실측 조건 적응 | [시차와 기존 보행](experiments/2026-12-31-b0-adaptation/retention.md) | [적응 시험 전체](https://drive.google.com/drive/folders/1nHDSNX7PofkQJPsbUIHi8xlYOrS6xACn) · [고정 시험](https://drive.google.com/file/d/1AX-XJSvI9MnVLZ0GjhjPVQd_wMuhaFw4/view) · [50회 구간](https://drive.google.com/file/d/17hSDQthsXdhJ3R3YIjuZI2221lQyKTG5/view) |

[업데이트별 보고서와 체크포인트](experiments/2026-12-27-stairs/checkpoints.md) · [세 실행의 학습 조건](experiments/2026-12-27-stairs/three_runs_20261229.md) · [학습 보관함](https://drive.google.com/drive/folders/1bsttpPS9M7BA-nlAlf_kvIOda_7yeoj-)

<details>
<summary>모델 파일 구분과 SHA-256</summary>

위 B12750 링크는 원본 학습 체크포인트와 추론 파일을 담은 연구용 보관본이다. [기체용 묶음](real/stair-policy.md#policy-file)은 5,335,040바이트로, 구성과 파일 해시가 다르다. B0와 B12750 각각에 대해 하드웨어 설정, Actor, 깊이 인코더, F200의 내부 파일 4개를 해당 코드의 기준 해시와 대조했다.

| Drive 파일 | 크기(바이트) | 로컬 사본과 일치한 SHA-256 |
|---|---:|---|
| `gpu1_u346_f200_settled_20261229.tar` | 5,335,040 | `6e2f727f29c0f4e382c78951b035391d698283329cbc1b9bcf3fce03aa0bd48c` |
| `gpu1_f200b_12750_policy.tar` | 24,494,080 | `af8857062bb6d77065df844038bdbc582b3b0e9f305de772bece9e1d1892da23` |
| `gpu1_f200b_13200_policy.tar` | 24,494,080 | `17632870d3dab39763c8eb13f7461d76e460beff0a80286b8e77cbf1c1bd5c11` |

</details>

<details>
<summary>초기 실험과 이전 실행</summary>

- [실행별 폴더](https://drive.google.com/drive/folders/1Rf5xnn5QnWpatuc_A2-izn7wyFW3LXde) 이름은 보관 당시 분류다. 현재 실행 여부는 표시하지 않는다.
- [GPU 1 초기 10단](https://drive.google.com/drive/folders/19X9kgU0sZAh5KHY-oZkb7NEYeXblOOrQ) · [GPU 0 초기 복구](https://drive.google.com/drive/folders/1oe8iN67BzPYRkFTdsG6nSRYvPSotTIu8)
- [균일 분포](https://drive.google.com/drive/folders/1MxjzMP7K1H06C_WCATIKmBatk14AtRgP) · [가중 분포](https://drive.google.com/drive/folders/1rpBVfcuYEmeEtsKChdIg5JGLb7CFySNS) · [U75 이관](https://drive.google.com/drive/folders/1CZTj4QItVU-HQJ4C8wmzmgk-hGIR2Mwh) · [제동 변화](https://drive.google.com/drive/folders/1ma99-iSBUMWvlhVMPJ-LEi_UdP9clShE)
- [GPU 0 혼합 계단](https://drive.google.com/drive/folders/1xPD49HiMLhbT7hGeIVU3oUMJ0cdG46Cv) · [GPU 1 혼합 계단](https://drive.google.com/drive/folders/1uoOGU8iPscnTKEHiyiMxU9XvyemmPMws)
- [이전 학습](https://drive.google.com/drive/folders/1g8FCW8HJr3XOxORqZoAh0rnKP4VZP0PL) · [GPU 0의 17×33](https://drive.google.com/drive/folders/1KIs76H1SOHgP60O9O8B2WRNxJhsEdVLc) · [GPU 1 순차 학습](https://drive.google.com/drive/folders/1CD-TmG7PxGzz_TZo2rZU6mxmnzb-MGx2)
- [과거 보관 자료](https://drive.google.com/drive/folders/1nnytxTOyxY0ILZLQKfIkZlaknHNVx5C1) · [이전 가중치](https://drive.google.com/drive/folders/1hHCY_NFvawBSroW83tghn1i3vfk2iK7v) · [이전 학습 파일](https://drive.google.com/drive/folders/12To4TSslxvFsWfN0JBDY4tAv-KEkDqC2)

</details>

## 엔진 간 비교와 목표 계단

| 시험 | GitHub에서 읽기 | Drive에서 열기 |
|---|---|---|
| 12월 26일 · U615와 U868 | [상행·하행 실패 분석](experiments/2026-12-27-stairs/README.md#실패-분석) | [18 cm 10단 상세 평가](https://drive.google.com/drive/folders/1z_748LaIxL6_tKulgNYmEWwBTUTSr69Z) |
| 12월 24일 · 모델과 속도 | [정책](../evaluation/local_mujoco/results/2026-12-24-eng5-18cm/README.md) · [속도](../evaluation/local_mujoco/results/2026-12-24-eng5-speed/README.md) | [평가 자료](https://drive.google.com/drive/folders/1noppESCa_K2XXIJZAPqX3Jr3su992-z6) · [속도 PDF](https://drive.google.com/file/d/1uJZ2RtYIWs93C6w9_IO4dg8pDlbKcqTI/view) |
| 12월 20~21일 · 계단 규격과 깊이 주기 | [교차 검증](../evaluation/local_mujoco/results/2026-12-21-verification/README.md) · [30·60 Hz](../evaluation/local_mujoco/results/2026-12-21-verification/depth.md) | [전체](https://drive.google.com/drive/folders/1CqoQsNSZ5o9QOZTRuUmb9EBZo2s-W2b-) · [Isaac 0.50 m/s](https://drive.google.com/drive/folders/19jj5F86vOjViYxRxp3l4ICt0L9w9LnzO) · [Isaac](https://drive.google.com/drive/folders/1VJMo2PskYbcY7ryuhM83dXr-brFrO4st) · [18 cm](https://drive.google.com/drive/folders/1Qq4tLlGARj6y_eQ54w6FoHbYRNvj9U1t) · [10단](https://drive.google.com/drive/folders/1eDALHxE2cBOU95vmOh3aC-mtkoe-NTxE) · [16 cm](https://drive.google.com/drive/folders/1R7Z8od4oy4dKeO-1nV1C9n3oLqBeIyOR) |
| 12월 19~20일 · 체크포인트 | [보고서](../evaluation/local_mujoco/results/2026-12-19-gate/README.md) · [평가 코드와 결과](../evaluation/local_mujoco/README.md) | [전체](https://drive.google.com/drive/folders/1ILpSYa55zIcAA08ZXl5moKfeb75UJDWU) · [자동 비교](https://drive.google.com/drive/folders/1_zcHx8YrqcdQppPlnJ5ZP0kvBzfw5-1Y) · [엔진 대조](https://drive.google.com/drive/folders/19f1MnSnLim-XUwLFLDl1hE1Cna9OqQ4B) · [계단 평가](https://drive.google.com/drive/folders/1wbYwxNhRydXauzSn0qaWXZdjCS-nK7Lc) |

## 참고 자료

[29축 한계](sim/hardware-limits.md) · [센서 범위](sim/sensor-limits.md) · [논문과 공개 설정](experiments/2026-12-27-stairs/reference.md) · [Drive 문서](https://drive.google.com/drive/folders/12OZZBLkOJarHrtlkrMGRoumQ47bDrKrK) · [SDK 자료](https://docs.google.com/document/d/19zWQ_dzpEi2x5Sw1CTLCrENBISpxnno_TCgQpMfb2ug/edit) · [G1 매뉴얼](https://drive.google.com/file/d/1a3YB1D-TMrGSOSjBVLqAeOhfV7_v-GpH/view) · [휴머노이드 자료](https://drive.google.com/file/d/1EXsUIj0xjaLaP7pHqsLB98dKtFNht7WS/view)
