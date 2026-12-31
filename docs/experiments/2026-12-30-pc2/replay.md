<!-- Author: Codex (IIC) -->
# 실기 영상과 두 시뮬레이터의 기록 재생

[실기 분석](README.md) · [실제 영상에서 확인한 동작](video-review.md) · [스윙 궤적·걸림·학습 보상 재분석](gait-clearance-audit.md) · [자료실](../../records.md)

12월 30일 촬영본 4편에서 구간 6개를 추렸다. 영상은 자막 없이 원본 시간 간격을 유지한다. 왼쪽 갈색 계단은 **Isaac Sim RTX**, 가운데는 **실기 촬영본**, 오른쪽 파란 계단은 **MuJoCo**다. 제어 기록이 없는 시간에는 양옆을 비웠다. 원본을 열려면 해당 Drive 자료의 열람 권한이 필요하다.

## 촬영 구간별 비교

시간은 잘라낸 영상의 첫 프레임을 0초로 한 근삿값이다. 촬영 장치와 로봇의 공통 시계가 없어 동작으로 시간을 맞췄다. P11과 L7은 연결한 시도 자체도 추정이다.

| 촬영본 · 구간 | 기록 | 영상 길이 | 양옆 화면이 나오는 시간 | 영상과 데이터 |
|---|---|---:|---|---|
| V1 · 01 | L5 | 6.33초 | 1.57–4.57초 | [비교 영상](https://drive.google.com/file/d/1aBFr9h32dWPHEWCfheP5dzmroHqXYZlc/view) · [관절 CSV](https://drive.google.com/file/d/1_NDc3aKO5-wM5wJADdRnmmYxNph9mPDD/view) · [두 엔진](https://drive.google.com/file/d/1NH6Om017q6REz2Wb5Ot0vPlReziKo0tZ/view) |
| V1 · 02 | L6 | 4.73초 | 0–2.93초 | [비교 영상](https://drive.google.com/file/d/119SCeakg8dB7CmDIG1KTL59xOaawJyvR/view) · [관절 CSV](https://drive.google.com/file/d/1Gy1st9Y1robXnaWld0Uv93qeFnoJIRQK/view) · [두 엔진](https://drive.google.com/file/d/17wK5FoXVE-1j00CiLiZZRRDN86mdz1VS/view) |
| V2 · 01 | P11 (추정) | 4.37초 | 3.13초와 3.17초 | [비교 영상](https://drive.google.com/file/d/1FIqbASDUXnriLjym-vjZFJwD7YwvMOI3/view) · [관절 CSV](https://drive.google.com/file/d/1NX-jJ4HvgIeYtAl2nhIFU7AcnRTx0_Pt/view) · [두 엔진](https://drive.google.com/file/d/1vJwFkEGPhVleAg5Bv56T0m_kJy2owfTF/view) |
| V3 · 01 | L7 (추정) | 11.13초 | 6.67–9.63초 | [비교 영상](https://drive.google.com/file/d/1gL1bcrIacw-muqAjfJtQw4BPbuA-dj4L/view) · [관절 CSV](https://drive.google.com/file/d/1NeJNYluKLebHik6VQueMB8KHtOcBu17T/view) · [두 엔진](https://drive.google.com/file/d/1pB-TssAGReR2DItsFTSrs14BubxG3oIH/view) |
| V4 · 01 | L2 | 5.30초 | 1.20–4.20초 | [비교 영상](https://drive.google.com/file/d/1iW6i9mb0wX5__pflb0yBKfVoQWtTEAAt/view) · [관절 CSV](https://drive.google.com/file/d/1ZD6VJktcUNlUe-cjBjzOizxr8kDtqRvY/view) · [두 엔진](https://drive.google.com/file/d/1nAn54cKagy49lAtvTlwg6eFgY9Wnte8n/view) |
| V4 · 02 | L3 | 5.47초 | 0.67–3.67초 | [비교 영상](https://drive.google.com/file/d/17WN3gTo--Y_AVY-mov-DuSHqriv_H4dW/view) · [관절 CSV](https://drive.google.com/file/d/1Jq30rwZ4XJAWOzCtWU2KoHvuFODS40Ma/view) · [두 엔진](https://drive.google.com/file/d/1fOtCOEfXqex9SR17MPcWh589XHrzTMbH/view) |

‘두 엔진’은 해당 인계 파일에 저장된 구간들을 앞에서부터 연이어 재생한다. 중간 기록이 없으면 다음 구간의 첫 실측 상태에서 다시 시작하므로 촬영본과 재생 길이가 다르다. CSV에는 해당 촬영 구간과 겹치는 실측값이 들어 있다.

### 왜 중간부터 보이는가

- **L7**은 인계 요청 기준 −0.283~1.009초와 32.843~35.838초만 남았다. 두 구간 사이 31.834초가 비어 있다. 첫 구간은 추정한 촬영 범위보다 앞선다. 비교 영상에서 자세가 처음 표시되는 시각은 6.67초, 전진 명령을 적용한 물리 재생은 8.93초부터다.
- **P11**은 약 11.57초의 공백 뒤에 관절 표본 20개와 목표 송신 19개가 남았다. 마지막 약 95 ms 중 두 프레임만 촬영본과 겹친다. 이 19틱에서 PhysX가 보고한 지형 접촉은 0틱이고 MuJoCo에서 발과 지형이 접촉한 것은 첫 1틱이다. 실제 하중은 측정하지 않았다.
- **종료 시각**은 촬영된 균형 상실과 보조자의 지지까지 포함한다. 기체가 FSM 802로 바뀐 시각은 남아 있지 않다.

## 저장된 인계 기록 22건

[두 엔진 영상 모음](https://drive.google.com/drive/folders/18KenrQ-Kn0ATRM1B02V2viK0Qv42a4km) · [구간별 검산표](https://drive.google.com/file/d/1XuSr4Z1w_EhQHAk2BvFeSSqCuZ4q4SkX/view) · [물리 계산 결과와 검산 코드](https://drive.google.com/file/d/1mWApkKl-MQ7kXlNaowe_9KHKyCzzBUqQ/view)

| 구분 | 개별 영상 |
|---|---|
| 최근 기록 | [L1](https://drive.google.com/file/d/1spgf43kekB-SsZMS-8H2IA_1rG0GZgeY/view) · [L2](https://drive.google.com/file/d/1nAn54cKagy49lAtvTlwg6eFgY9Wnte8n/view) · [L3](https://drive.google.com/file/d/1fOtCOEfXqex9SR17MPcWh589XHrzTMbH/view) · [L4](https://drive.google.com/file/d/1sMm8qiCsyQzHOSovYqfO74S8km4eFofj/view) · [L5](https://drive.google.com/file/d/1NH6Om017q6REz2Wb5Ot0vPlReziKo0tZ/view) · [L6](https://drive.google.com/file/d/17wK5FoXVE-1j00CiLiZZRRDN86mdz1VS/view) · [L7](https://drive.google.com/file/d/1pB-TssAGReR2DItsFTSrs14BubxG3oIH/view) |
| 이전 기록 | [P01](https://drive.google.com/file/d/1YfIz5EdVc1RDtK0najbrkCNaxS8vDl6U/view) · [P02](https://drive.google.com/file/d/1kPkAdhkGI0TewNqqCylvYUUpsWF8rP70/view) · [P03](https://drive.google.com/file/d/15AD8Jw7pTagJ0H3NZZAXAFNdclFvwQQ-/view) · [P04](https://drive.google.com/file/d/1kYII7pI3VvAyMm3ieiDpOW9eWr8qBGP9/view) · [P05](https://drive.google.com/file/d/1CM6T8LFVMA_ymnN_lVfmTXvruH6yazpS/view) · [P06](https://drive.google.com/file/d/1zREf9aN0giuRPf47nAjaORGDazHhvtd9/view) · [P07](https://drive.google.com/file/d/1zawESU9Fi_N0oZafOPogRWTDuobBd2Oi/view) · [P08](https://drive.google.com/file/d/1r5hLcbMk3CVProjboXqucuoewdMDlTW-/view) · [P09](https://drive.google.com/file/d/1GZnMzfI_DPgaE7HY7D_UNgZRLgBTbPW5/view) · [P10](https://drive.google.com/file/d/1wvW4lXsmbvLC_aCG29CoiHRypdw2oN9C/view) · [P11](https://drive.google.com/file/d/1vJwFkEGPhVleAg5Bv56T0m_kJy2owfTF/view) · [P12](https://drive.google.com/file/d/1CpYfN5p4V50eS45mRmjM52X1VfK-U-QK/view) · [P13](https://drive.google.com/file/d/1O3Sr0QYm9MJ63rpvGQx1f_11JVvSTOoM/view) · [P14](https://drive.google.com/file/d/1x-eAVaWL-w6N8V6m-zOMUxQrSat20JVZ/view) · [P15](https://drive.google.com/file/d/1s9LPcLNjJ9G0oQnji-igUcfeKwk3oiIG/view) |

인계 파일 23개 중 1개는 0바이트였다. 읽을 수 있는 22건에 42개 연속 구간, 29축 관절 표본 9,887개가 있었다. 전체 송신 195,069회 중 상세 명령을 보존한 8,544회를 두 엔진에 각각 적용했다. 연속 구간 안에서 새 송신이 없던 3틱은 직전 목표를 5 ms씩 유지했다. 저장 공백 20곳은 보간하지 않았다.

## 재생 환경과 검증 범위

| 항목 | Isaac Sim | MuJoCo |
|---|---|---|
| 물리 계산 | Isaac Sim 5.1 · CPU PhysX | MuJoCo 3.2.3 |
| 영상 생성 | Isaac Sim 6.1 RC · RTX, G1 USD | MuJoCo 3.17 · EGL, G1 MJCF |
| 모델 질량 | 33.34 kg | 35.11 kg |
| 주행로 바깥 충돌 바닥 | 출발면보다 2 cm 아래 | 출발면보다 20 cm 아래 |

두 엔진의 계단은 높이 18 cm, 깊이 29 cm, 폭 1.3 m, 10단이다. 출발 평지 1 m와 도착 평지 2.5 m를 포함한 12개 구조물의 경계를 대조했다. 첫 계단까지의 골반 거리 0.50 m와 초기 병진 속도 0은 재생에 사용한 가정이다. 실기 보조자의 힘, 줄의 장력과 실제 이동 궤적은 알 수 없다.

실측 각도를 입력한 자세와 기록된 목표를 200 Hz로 적용해 엔진이 계산한 자세를 구분했다. 이 재생에서는 B0가 새 깊이 영상을 보고 행동을 선택하지 않는다. 두 모델의 관성·접촉 차이가 누적되므로 화면에서 넘어진 시각을 실기 전도 시각으로 해석할 수 없다.

비교 영상 1,120프레임 중 449프레임이 관절 기록과 겹쳤다. 별도 22건의 2,472프레임을 포함해 총 3,592프레임을 디코딩해 시각, 좌우 배치와 영상 내용을 대조했다. 업로드한 MP4 28개의 파일 크기와 SHA-256이 로컬 검산값과 일치했다.
