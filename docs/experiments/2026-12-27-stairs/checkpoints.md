<!-- Author: Codex (IIC) -->
# GPU별 체크포인트 검증

[자료실](../../records.md) · [실험 문서](../README.md) · [실패 원인 분석](README.md#실패-분석) · [로컬 PPO와 B0](../2026-12-31-b0-adaptation/README.md)

방향별 100회, 0.50 m/s, 18 cm × 29 cm 10단에서 고정한 정책을 MuJoCo로 평가했다. 각 칸은 **일반 완주율 / 안전 완주율**이다. 같은 갱신 번호라도 GPU별 초기 가중치와 선행 학습이 달랐다. U 번호를 선택하면 해당 구간의 원래 조건과 계단별 지지 수치를 볼 수 있다.

Drive 열에서는 학습 묶음과 검증용 해시 목록을 연다. 대용량 물리 기록은 해당 GPU 폴더에서 같은 U 번호로 찾을 수 있다. 검증표가 없는 백업은 성능을 비워 두었다.

## GPU 0

[Drive 폴더](https://drive.google.com/drive/folders/1ayuBwKEycrhHdOJ6NsHuCsFbLcpUwBoe) · 검증표 21건

| 갱신 | 상행 | 하행 | Drive |
|---|---:|---:|---|
| [U952](gpu0_u952.md) | 97% / 0% | 0% / 0% | [학습](https://drive.google.com/file/d/1rw7MzxdtnXwB2fXIsSXYbLJVI1sNlv3y/view) · [해시](https://drive.google.com/file/d/1S6v09yPZRgL39SamwX1DR0pn2twF5gOm/view) |
| [U950](gpu0_u950.md) | 99% / 0% | 0% / 0% | [학습](https://drive.google.com/file/d/11t_H2_L0fTyBru96Fh_w1FGUKuBWsEp6/view) · [해시](https://drive.google.com/file/d/19aisZxuZv6uQZKwAV7kkrPlvv7aN15vq/view) |
| U946 | — | — | [학습](https://drive.google.com/file/d/1V1vutHktIr_8Osf2ouFaXpONvBr3Wuax/view) · [해시](https://drive.google.com/file/d/1G1_hHMX8B-8tfDHxJ9CQNn4xAGyDpJT3/view) |
| [U937](gpu0_u937.md) | 98% / 0% | 0% / 0% | [학습](https://drive.google.com/file/d/1u9wBCHtNEOMlHi-zZPLTmDxQMEtEYWXg/view) · [해시](https://drive.google.com/file/d/1kJHOu39BvNxMYrmq-XOMctz71dpy6d6A/view) |
| [U900](gpu0_u900.md) | 90% / 0% | 0% / 0% | [학습](https://drive.google.com/file/d/12wbjMyY6aj3rquYtW_Y19Ox67na4iA2F/view) · [해시](https://drive.google.com/file/d/1Cj0UukSgpQ76BksKRysGIpB6D781As7s/view) |
| [U850](gpu0_u850.md) | 93% / 0% | 0% / 0% | [학습](https://drive.google.com/file/d/1PJlGNhqe8_6tuF4hdW4zS6ys72fetGqZ/view) · [해시](https://drive.google.com/file/d/17qq6xzpvGeELukCFJQA7k7TjZU_ujBDD/view) |
| [U800](gpu0_u800.md) | 98% / 0% | 0% / 0% | [학습](https://drive.google.com/file/d/1EfLLqrFQ-tj1ShF7uUjT_MSdWZqfR3Q8/view) · [해시](https://drive.google.com/file/d/1u8soaBr_LkiBEsgCyCSKB0Zc8ecV8HwW/view) |
| [U750](gpu0_u750.md) | 96% / 0% | 0% / 0% | [학습](https://drive.google.com/file/d/1Vd1BFk_7Qan1zhnV7XYUnJ5WOEXJdy0Y/view) · [해시](https://drive.google.com/file/d/1Y3J059RhcbG7ukx04jpxElWjPrm5oong/view) |
| [U700](gpu0_u700.md) | 94% / 0% | 0% / 0% | [학습](https://drive.google.com/file/d/1juXL089uiHrwXBuyKZYrW9ETjXjtxIGb/view) · [해시](https://drive.google.com/file/d/1Nq5k1QD1lkeGOMSgvE156-5b86zVRgLj/view) |
| [U650](gpu0_u650.md) | 85% / 0% | 0% / 0% | [학습](https://drive.google.com/file/d/1wPPh_bYLv7mjlmvkv0C9G_IwQNev60lb/view) · [해시](https://drive.google.com/file/d/1z2aZRfXpV4BLZ2pppp-b5OGYIF7_MKC1/view) |
| [U600](gpu0_u600.md) | 87% / 0% | 0% / 0% | [학습](https://drive.google.com/file/d/154v__NNawNk61ZVvqPFtXyWb4U43Tizb/view) · [해시](https://drive.google.com/file/d/1bdnTDBhvH1BDsgDMKorTJ7m6wJ-LIfAF/view) |
| [U550](gpu0_u550.md) | 72% / 0% | 1% / 0% | [학습](https://drive.google.com/file/d/15ilCwsg7wvZ_5zGkmbDsf8H_E86VrNKF/view) · [해시](https://drive.google.com/file/d/199_31ZvX-sjfYtGSzZkRDVu3-aQyJ_5z/view) |
| [U500](gpu0_u500.md) | 55% / 0% | 0% / 0% | [학습](https://drive.google.com/file/d/1xEhKvIMLjK8Gm3zzROFxDmCSX6_MAeTD/view) · [해시](https://drive.google.com/file/d/1lz13XsXwSjf5Q6v5lT1X8SDAFkSgYa1V/view) |
| [U450](gpu0_u450.md) | 49% / 0% | 31% / 0% | [학습](https://drive.google.com/file/d/1816Nlmh3XIX3L6zNsN9u31SPkxJqLY41/view) · [해시](https://drive.google.com/file/d/1-D_0xXcIneDEs9-tokEhEn7jYg7hJAiC/view) |
| [U400](gpu0_u400.md) | 77% / 2% | 66% / 2% | [학습](https://drive.google.com/file/d/1ijpLLS5vJY2zCxePBs1BJUmVCgjEVsCs/view) · [해시](https://drive.google.com/file/d/16HzEycvxih0BDosHi0awe97djTT8E31m/view) |
| [U350](gpu0_u350.md) | 25% / 0% | 88% / 68% | [학습](https://drive.google.com/file/d/1SM-k0xjtLqzFFpeWx3wkEDWtW9_6O2nh/view) · [해시](https://drive.google.com/file/d/1m2l0bF9Ho-6RC27H8oGeART300St2ykh/view) |
| [U300](gpu0_u300.md) | 2% / 0% | 94% / 84% | [학습](https://drive.google.com/file/d/1gCqXUdHOKSPWH139tCYujM8lSrufKxtp/view) · [해시](https://drive.google.com/file/d/1n-zIkwDOkx7csbdvHWlsFBM60tRWn_4W/view) |
| [U250](gpu0_u250.md) | 0% / 0% | 95% / 86% | [학습](https://drive.google.com/file/d/1gTlslvE2SIRCyWTJw3sCPFwPnRkVJojE/view) · [해시](https://drive.google.com/file/d/1qzDpfd4Gt-w5LnPsVjtmCMZOZDdagwhL/view) |
| [U200](gpu0_u200.md) | 0% / 0% | 81% / 70% | [학습](https://drive.google.com/file/d/1Y0WhDRcUStGL_flwFdVxxhE-nn0PPZQZ/view) · [해시](https://drive.google.com/file/d/1wuBytRJvas8dVUCamw7EgL8jnCi-E-LW/view) |
| [U150](gpu0_u150.md) | 0% / 0% | 84% / 78% | [학습](https://drive.google.com/file/d/118taYhChAJaOeb1y45yMC0OXAyXwB_Cy/view) · [해시](https://drive.google.com/file/d/1GEkNhUYEg_djHNGkprmb0NgsfcO1HvVm/view) |
| [U100](gpu0_u100.md) | 0% / 0% | 84% / 71% | [학습](https://drive.google.com/file/d/1aQInF5VAPkeSZJJkgI-hqiFoHO0ADbTe/view) · [해시](https://drive.google.com/file/d/1s6zJ_Oz5bMehruoh4lcAAwx_LBcLe4t0/view) |
| [U50](gpu0_u50.md) | 0% / 0% | 95% / 72% | [학습](https://drive.google.com/file/d/1gqVLecsAkySpeObrVSBrws5hxQgkHALx/view) · [해시](https://drive.google.com/file/d/1LMT6n8pC-qyshmAe40ehMb79lYzYCYJS/view) |

## GPU 1

[Drive 폴더](https://drive.google.com/drive/folders/10uETNSmP3ktucsrnWU8DPq81F0FG5ueE) · 검증표 33건

| 갱신 | 상행 | 하행 | Drive |
|---|---:|---:|---|
| [U1558](gpu1_u1558.md) | 80% / 0% | 0% / 0% | [학습](https://drive.google.com/file/d/1j8kMoqAmT67XwpBC8knN1Q57Crx6FRkZ/view) · [해시](https://drive.google.com/file/d/1BZUZv5AeUSJ1eVaYhvUswhxdjJLnw8x4/view) |
| [U1550](gpu1_u1550.md) | 77% / 0% | 1% / 0% | [학습](https://drive.google.com/file/d/1hCU0iAa1vJtuxIgZWIlc69GY-wuV24ss/view) · [해시](https://drive.google.com/file/d/1ZMZJ_nZiISNUHl0cQ4Gntz1n5b48QA7u/view) |
| [U1528](gpu1_u1528.md) | 79% / 0% | 1% / 0% | [학습](https://drive.google.com/file/d/1Ng8qkPhIMe_bs6zvHuKHTpt4CR70Dmg9/view) · [해시](https://drive.google.com/file/d/11xNVNAsH9jkyezwa86Po5EYkfF11oQa9/view) |
| [U1500](gpu1_u1500.md) | 90% / 0% | 2% / 0% | [학습](https://drive.google.com/file/d/1ZCxp-XZ1qiMdhTeVoc6NYYwhuD7Uc2Bx/view) · [해시](https://drive.google.com/file/d/1B5AdB9fsqcRlwGWqBT592G3UCssP1Y8g/view) |
| [U1450](gpu1_u1450.md) | 77% / 0% | 0% / 0% | [학습](https://drive.google.com/file/d/1-68BZ64I_R4ZYWBEuah-z_1azLiXlrkf/view) · [해시](https://drive.google.com/file/d/1Tp3q8zlhRYL1y7JcmPhbrJTfaUQ1OmAd/view) |
| [U1400](gpu1_u1400.md) | 60% / 0% | 1% / 0% | [학습](https://drive.google.com/file/d/1GfTM4INWfYHPk1jI5UJ6zB45NhHjmby_/view) · [해시](https://drive.google.com/file/d/1lF0rScbjCOa0xYzTsDN-mT1H3iS6YKpV/view) |
| [U1350](gpu1_u1350.md) | 64% / 0% | 0% / 0% | [학습](https://drive.google.com/file/d/1uUrHbVm16SGUNnrlrP1gmOBBvyPHBhhj/view) · [해시](https://drive.google.com/file/d/1dFeNdbhmERTnHiWZFokGsl55bJOA92NZ/view) |
| [U1300](gpu1_u1300.md) | 59% / 0% | 0% / 0% | [학습](https://drive.google.com/file/d/1_UVD5z1KWeinN5ei7D6ayb8jb9CMPVeC/view) · [해시](https://drive.google.com/file/d/1yudKL81ZcYeMqt32Zm5c3Itpo_bCz0Uc/view) |
| [U1250](gpu1_u1250.md) | 61% / 0% | 0% / 0% | [학습](https://drive.google.com/file/d/1aSvQoyB398SjyJLjPWgYj2C_U2lAD1IX/view) · [해시](https://drive.google.com/file/d/1q_yGkHWhPjzPtF-sQq3B2o4r6J1LewWE/view) |
| [U1200](gpu1_u1200.md) | 54% / 0% | 2% / 0% | [학습](https://drive.google.com/file/d/1oqsUqf7n3a9htXln37Nc5xuxQlGH_qgb/view) · [해시](https://drive.google.com/file/d/1TOsHD7aljxoYcjFTyKKMF415ecWTEcFB/view) |
| [U1150](gpu1_u1150.md) | 52% / 0% | 1% / 0% | [학습](https://drive.google.com/file/d/1e0kHxPTXqDASdjmt3IgwDEXBeH8w5jaD/view) · [해시](https://drive.google.com/file/d/1xCQgzzxtBwbeW63LoCMmn4kfXCdtuuBg/view) |
| [U1100](gpu1_u1100.md) | 47% / 0% | 4% / 0% | [학습](https://drive.google.com/file/d/1bsrRuVOq_vX3UaPidM1Tw6tgXoKTIAq-/view) · [해시](https://drive.google.com/file/d/1S1Xqpky1zkBQBAD1Dpdqf-032KXXc1Mr/view) |
| [U1050](gpu1_u1050.md) | 29% / 0% | 2% / 0% | [학습](https://drive.google.com/file/d/1M3kbomJFX68tnXVksvZIFPWjasop3Ori/view) · [해시](https://drive.google.com/file/d/1iZv8YFlnTNZdzSAxGLM91ry5xAs5e85V/view) |
| [U1000](gpu1_u1000.md) | 12% / 0% | 65% / 19% | [학습](https://drive.google.com/file/d/1fJT_PxZHEP5mwL2cwjtdviAfb7Bd9vIP/view) · [해시](https://drive.google.com/file/d/1EbMEW6emS8Hnxh3n5n_7nhAkopGXr4u3/view) |
| [U950](gpu1_u950.md) | 22% / 0% | 59% / 19% | [학습](https://drive.google.com/file/d/1NBRBB3X3dEGoDygrgH_foG5S2DSlZmbc/view) · [해시](https://drive.google.com/file/d/1z76FHLp8g19TxgqbFR6nI_HG5nKq-l01/view) |
| [U900](gpu1_u900.md) | 16% / 0% | 75% / 45% | [학습](https://drive.google.com/file/d/1XdaL5UUkCZ3d68HTIqa6jO2r0EK78_eo/view) · [해시](https://drive.google.com/file/d/1eqILcpg_3-ok4xbBtCF76MWzJDce2Xxe/view) |
| [U850](gpu1_u850.md) | 0% / 0% | 66% / 41% | [학습](https://drive.google.com/file/d/1ezBgS3Ut8G3u2JFTfIR_IXBTM_FYKVG6/view) · [해시](https://drive.google.com/file/d/1F2pbYqFnDt9OxCEqyElDnzrnHMRutfiV/view) |
| [U800](gpu1_u800.md) | 16% / 0% | 68% / 9% | [학습](https://drive.google.com/file/d/1DO23nPQavW2xo6Rak3h99-G8Wpx4NKw2/view) · [해시](https://drive.google.com/file/d/1vUQQq6ORG9prR2oEq_ggNGO5okqGZA42/view) |
| [U750](gpu1_u750.md) | 13% / 0% | 75% / 27% | [학습](https://drive.google.com/file/d/1J4Uu5sDGAfYgfBw5u_HKi4h6hAyjKXHx/view) · [해시](https://drive.google.com/file/d/1vHdaLacLxcTIzV-96WL_SOopf-2yqx3y/view) |
| [U700](gpu1_u700.md) | 28% / 0% | 64% / 59% | [학습](https://drive.google.com/file/d/1MAy_nrvMfEuXnD9Tzj4esJUoQ-ZbtXzp/view) · [해시](https://drive.google.com/file/d/1Nj5Pl0JHINBKayY3myXqLtg_eO6u1VBi/view) |
| [U650](gpu1_u650.md) | 23% / 0% | 69% / 68% | [학습](https://drive.google.com/file/d/1hJkS8RL1-Tr_uCGJtBcWtYph7axCD4D_/view) · [해시](https://drive.google.com/file/d/1swHQOONbLHw7H7gE-Nj22zsi2s5z0JWZ/view) |
| [U600](gpu1_u600.md) | 35% / 0% | 70% / 66% | [학습](https://drive.google.com/file/d/1xFlwR4ydlgqBbTP5asGjaK6l4L3PrgoJ/view) · [해시](https://drive.google.com/file/d/1D-hm94N2I_5kIyqgjSYfy2BXf6nR9kQ4/view) |
| [U550](gpu1_u550.md) | 34% / 0% | 81% / 78% | [학습](https://drive.google.com/file/d/1PszwsQmEeo_GyOB-QA_AGNRuyKVJrEh8/view) · [해시](https://drive.google.com/file/d/1dDan_O9kC8RdYwn1_MP2GMyZsowt-hXB/view) |
| [U500](gpu1_u500.md) | 61% / 0% | 80% / 75% | [학습](https://drive.google.com/file/d/1mQc_JY_RZjYot2FIXghgn6f3Ns3QCwOq/view) · [해시](https://drive.google.com/file/d/1l_u5otM43jnpomlK--sLvtU1P0aFhvG3/view) |
| [U450](gpu1_u450.md) | 43% / 0% | 82% / 66% | [학습](https://drive.google.com/file/d/13e9yG2-NyYmVxKmcKXe0iKjIjE2hbtC9/view) · [해시](https://drive.google.com/file/d/1ka7WGS2mKjqK2hHLaAOD7-xNfZBPGtg_/view) |
| [U400](gpu1_u400.md) | 50% / 0% | 85% / 76% | [학습](https://drive.google.com/file/d/1PkZYJRmzGaYukHol-jGregbsKgOpB0eC/view) · [해시](https://drive.google.com/file/d/1M1gg8yOJRFqH5GyPKxVHWCifK1kP7sUA/view) |
| [U350](gpu1_u350.md) | 47% / 0% | 69% / 58% | [학습](https://drive.google.com/file/d/1MQ7kvfKAnh4ejkxDyrrWJ48OZiSqkMK_/view) · [해시](https://drive.google.com/file/d/1pcd6DNMVxXQhDXI6jeTi6UgCW04tIBAY/view) |
| [U300](gpu1_u300.md) | 54% / 0% | 35% / 27% | [학습](https://drive.google.com/file/d/1DnoBDYofCdwGtAaKXC4qBVEJR-td2Xdo/view) · [해시](https://drive.google.com/file/d/1771840r0lICMZoF4YgzMCQKlByhx8LPP/view) |
| [U250](gpu1_u250.md) | 52% / 0% | 53% / 41% | [학습](https://drive.google.com/file/d/12c0-i9XBCzfhgwyQG-TlerszCtJ1XeWV/view) · [해시](https://drive.google.com/file/d/1S1ppeYjNktNXVIGF4E-TjQAEkXcHIu9K/view) |
| [U200](gpu1_u200.md) | 58% / 0% | 59% / 41% | [학습](https://drive.google.com/file/d/1YhvmclZ6h3oqpTmiLaQ-p7pV_JJUqKqA/view) · [해시](https://drive.google.com/file/d/1lNS0zDLRgtUw8HwcWl_VZ6GwYhIkNUj4/view) |
| [U150](gpu1_u150.md) | 47% / 0% | 46% / 12% | [학습](https://drive.google.com/file/d/16e5k82eLq_dTX5iHJQLY8ja-FeF_4OXZ/view) · [해시](https://drive.google.com/file/d/1rr75GJGOMt2-qnRSYgR2LfYTuS0t5OXo/view) |
| [U100](gpu1_u100.md) | 73% / 0% | 25% / 6% | [학습](https://drive.google.com/file/d/1VJCz8PzZynjwapIGEtjIdj9JA7qUMdYP/view) · [해시](https://drive.google.com/file/d/1FY1cHS3_J8rtmZe3wLFrkiU1Ocnbb4Fr/view) |
| [U50](gpu1_u50.md) | 17% / 0% | 2% / 1% | [학습](https://drive.google.com/file/d/1Po_5VnOuSyQBwiIA6EP4yyU3VRNDvh97/view) · [해시](https://drive.google.com/file/d/1MYtDZpjMLUl-Nh9ZKgo9TA2pgju86__j/view) |
