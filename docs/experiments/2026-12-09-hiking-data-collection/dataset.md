<!-- Author: Codex (IIC) -->
# 전체 SIM 수집 파일 열기

개발 PC의 전체 데이터 묶음은 `/home/jsj/g1-hiking-verification/runs/collections-1210/g1-edu-hiking-sim-20261210.zip`에 있다. 다른 PC에서는 이 ZIP을 한 파일로 복사하고 같은 버전의 체크섬 영수증과 검사기를 사용한다. ZIP 안에서 `matrix-1209/M0/M0-stairs15-v050-r1/`처럼 단계와 실행 ID로 찾아갈 수 있다. [묶음 크기와 SHA-256](bundle.json) · [모든 파일의 경로·크기·SHA-256](bundle-files.csv.gz) · [검사기](bundle.py)

| ZIP 내부 경로 | 내용 |
|---|---|
| study/ | 기존 연구·추가 수집 보고서, 수집·검증 스크립트, SIM 관련 코드 및 원본 자료 출처. 이 ZIP 자체의 해시 영수증은 저장소와 ZIP 옆의 파일에서 확인한다. |
| historical-1207 | 12월 7일에 보존한 18조건·저자 환경 및 추론 비교 참고 파일. 기존 인덱스의 153개 파일을 원래 경로대로 담았다. [당시 SHA-256](../2026-12-09-hiking-reproduction/historical-sha256.txt) |
| matrix-1209 | 167개 LAB 실행의 원본, 명령·검증 로그, 단계 결과. M3 42개 행은 M0 원본을 가리킨다. 매 촬영·추론·물리 후보의 NPZ와 실패 직전 상태를 해당 실행 폴더에서 직접 읽는다. [필드 명세](../2026-12-09-hiking-reproduction/recording.md) |
| front-1209 | 기존 2개 대표 LAB 실행의 6개 자세에서 독립 VGA 경로로 수집한 깊이·측정 결과·높이 지도 |
| native-1209 | 기존 저자 PT 실행의 후보 상태, 원본 및 reset 대조, 무효 실행, 실제 진단 코드 |
| a2-parity, postcheck | 기록 on/off와 예외 복원 회귀의 양성·음성 사례 및 실행 로그 |
| front-collection-1209, timing-collection-1209 | 후속 정적 VGA 수집 및 저장된 입력에 대한 CPU 재생 시각 측정 |
| trace-index-1210 | LAB 매 추론에서 수락·거부 물리 스텝과 사용한 노출을 잇는 인덱스. history/의 167개 NPZ에서 깊이 이력 37칸의 노출 ID·시각과 신체 이력 8칸의 출처를 조회한다. |
| native-collection-1210 | 후속 저자 PT 진단에서 기록한 센서·추론·제어·물리 데이터 |

**개발 PC 또는 파일을 복사한 PC**, 저장소 루트의 Python 3 표준 라이브러리로 검사한다. 다음 명령은 먼저 묶음 전체의 크기와 SHA-256을 검증한다. 첫 명령은 모든 구성 파일을 다시 읽고, 두 번째 명령은 선택한 한 실행을 새 폴더에 풀면서 해당 파일의 SHA-256을 대조한다. 같은 명령에서 `--prefix`를 생략하면 전체 데이터를 푼다.

```bash
report=docs/experiments/2026-12-09-hiking-data-collection
bundle=/home/jsj/g1-hiking-verification/runs/collections-1210/g1-edu-hiking-sim-20261210.zip
python3 "$report/bundle.py" verify "$bundle"
python3 "$report/bundle.py" verify "$bundle" --prefix matrix-1209/M0/M0-stairs15-v050-r1 --extract extracted-15cm
```

**ZIP 원본을 재구성하기.** 기존 파일의 바이트를 보존한 개발 PC에서 다음 명령을 실행한다. ZIP을 전부 푼 폴더로 재구성할 때는 첫 번째 입력인 runs를 추출 폴더로, 마지막 --study-root 인수를 그 폴더 아래 study로 지정한다. 명시한 디렉터리의 일반 파일을 경로순으로 저장하고 새 체크섬 영수증과 색인을 생성한다. ZIP 헤더 시각은 정규화된다. 각 실험 시뮬레이션 시각·벽시계 기록은 원래 데이터 파일 내용에 보존된다. 12월 9일 단계별 tar.gz에 포함됐던 3,019개 파일의 원본 바이트를 ZIP에서 바로 꺼낼 수 있다. [기존 구성 파일 SHA-256](../2026-12-09-hiking-reproduction/raw-files.csv.gz) 압축 라이브러리 버전에 따른 묶음 바이트 차이는 개별 파일 SHA-256으로 구별할 수 있다.

```bash
new_root=$(mktemp -d)
python3 "$report/bundle.py" build runs "$new_root/rebuilt.zip" "$new_root" \
  historical-1207 matrix-1209 front-1209 native-1209 a2-parity postcheck \
  front-collection-1209 timing-collection-1209 trace-index-1210 native-collection-1210 --study-root .
python3 "$report/bundle.py" verify "$new_root/rebuilt.zip" --receipt "$new_root/bundle.json"
```
