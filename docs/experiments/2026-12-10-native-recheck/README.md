<!-- Author: Codex (IIC) -->
# InstinctMJ 첫 목표 및 두 번째 발목 명령 재검증

2026-12-10 KST 개발 PC에서 저자 InstinctMJ Play와 `model_57000.pt`를 재생했다. 이 체크포인트는 4개 전문가를 가진 Parkour PT다. 연구실 MuJoCo의 상승·하강 성적은 별도 배포된 Stair ONNX에서 측정했다. 두 모델의 실험 통계는 따로 읽어야 한다. [배포 파일·구조](../2026-12-09-hiking-reproduction/model-audit.md) · [세 조건의 실제 결과](guard-trials.csv)

## 원본 재생과 계단에서의 짝지은 실험

`author`는 저자의 기본 Play 시작 지형과 reset을 사용한다. `stairs`는 공개 타일 `pyramid_stairs_inv`의 낮은 중앙에서 +X 상승 방향을 선택하고 seed 42와 동일한 출발 위치·방향을 고정했다. `stairs-reset-target`은 이 조건에서 reset 때 지연 큐에 처음 쓰는 관절 목표만 현재 관절각으로 초기화했다. 세 실행 모두 같은 가중치와 29축 검사기를 거쳤다. 검사기는 적분 전에 요청각과 큐에서 실제 선택된 목표를 각각 확인한다. 5 ms 물리 스텝 네 번이 정책 주기 20 ms에 해당한다. [저자 지형 설정](https://github.com/project-instinct/InstinctMJ/blob/6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb/src/instinct_mj/tasks/parkour/config/parkour_env_cfg.py) · [reset·지연 큐와 짝지은 조건](../2026-12-09-hiking-reproduction/native/README.md)

- **저자 기본 Play.** 무작위로 배정된 `perlin_rough` 행 1·열 0에서 첫 지령 [0, 0, +1]과 함께 첫 왼 무릎 지연 목표 변화량 −0.669000 rad를 거부했다. 물리 스텝은 0회다. 계단 시험 횟수에서 제외했다. [실행별 종료 기록](guard-trials.csv)
- **계단, 원래 reset.** 첫 왼쪽 무릎은 q=0.669000 rad, action=−0.984365, 정책 요청=0.323821 rad였다. 큐에서 선택된 목표는 reset의 0 rad였다. 변화량 −0.669000 rad가 허용 ±0.400000 rad를 넘어 첫 적분을 거부했다. 종료 순간 29축을 사후 대조하면 오른쪽 무릎도 동시에 동일한 변화량을 위반했다. 이 후보의 왼 무릎 계산상 PD 토크는 −66.296850 N·m다. 수락한 스텝과 발 접촉은 0회다. [스텝별 원 신호 요약](guard-samples.csv) · [종료 순간 29축 각도·변화량 위반 전수](all-terminal-position-violations.csv)
- **같은 계단, reset 목표 초기화.** 네 번 적분한 뒤 두 번째 정책 호출에서 왼쪽 발목 roll 목표 0.285144 rad가 상한 0.261800 rad를 0.023344 rad 초과했다. 그 시점 실제 q=0.019255 rad, dq=2.218786 rad/s였고 지연 큐에는 아직 앞선 허용 목표 0.223705 rad가 있었다. 4번째 수락 스텝의 적분 후 발목 토크는 3.187818 N·m, 5번째 후보 검사 전 시뮬레이터에 보인 표본은 1.801199 N·m다. 거부한 5번째 후보의 적분 후 값은 비어 있다. 수락한 네 스텝 모두 발 접촉은 0건이다. [요청·지연·적분 시점 CSV](guard-samples.csv)

앞서 기록한 동일 seed의 full-trace 재생과 비교했다. 원래 reset의 72개 필드에서 종료 관절·시각이 일치하고 최대 action 차이는 4.77×10⁻⁷, 계산된 PD 토크 차이는 최대 2.15×10⁻⁶ N·m였다. reset 목표 초기화의 78개 필드는 원소별로 일치했다. 이 조건에서 네 번 수락한 스텝의 29축 모델 제한 적용 후 PD 토크를 실제 솔버 힘과 비교한 최대 차이는 5.37×10⁻⁶ N·m였다. 원본 Play의 시작 조건은 무작위이므로 이 반복 오차에는 지정된 두 계단 조건만 넣었다. [전체 신호별 반복 비교](repeat-comparison.csv)

## 같은 깊이에서 발목 요청이 바뀐 이유

두 실제 추론에서 8개 depth 슬롯은 같은 촬영 ID를 가리킨다. 두 encoder 입력과 출력 128개가 원소별로 같았다. 신체 관측의 직전 action 29개는 첫 호출에서 모두 0이며, 두 번째 호출에서 첫 정책 출력과 전 축이 같다. 이 두 실제 896차원 입력을 기준으로 6개 신체 이력과 깊이 특징 각각을 첫 번째 또는 두 번째 호출의 값으로 선택해 공개 PT의 원래 `MoeLayer`를 오프라인 평가했다. 128조합에 서로 다른 입력이 64개 있다. 서로 다른 항을 교차한 벡터는 계산한 진단 입력이며, 유효 보행·물리 스텝·센서 표본 수에 더하지 않는다. [조합 출력·축 이름](actor-replay.npz) · [관측기 및 원본 actor 재생 코드](analyze.py)

왼쪽 발목 roll의 실제 action은 0.510069에서 0.650157로 증가했다. 가능한 모든 그룹 교체 순서에서 평균한 증가분은 **직전 action 이력 +0.157081**, 관절속도 이력 −0.012667, 관절각 이력 −0.004130, 깊이 특징 0이다. 나머지 세 항까지 합하면 실제 변화량 약 +0.140088이 된다. 이 시점 다른 입력을 모두 두 번째 호출 값에 두고 직전 action 이력만 첫 호출 값으로 넣으면 action=0.495835, 같은 관절 변환에서 요청=0.217462 rad가 나온다. 관측 이력과 동역학은 연동되므로 이 수치는 지정한 두 입력 사이에서의 신경망 반응만 설명한다. 이 값을 물리 엔진이나 다음 보행 단계에 투입하지 않았다. [7개 그룹별 결과](actor-groups.csv) · [두 실제 입력에서 29축 재생 오차](actor-check.json)

직전 action 이력에서 바뀐 곳은 8개 슬롯 중 최신 하나였다. 두 번째 호출의 896개 값 중 이 슬롯에서 관절 하나의 값만 첫 호출 값으로 되돌리는 실험을 29번 했다. 왼 무릎의 직전 action 하나를 되돌렸을 때만 왼쪽 발목 요청이 상한 아래로 들어왔다(0.256522 rad). 오른쪽 고관절 pitch를 되돌리면 0.265815 rad, 왼쪽 발목 roll 자체를 되돌리면 0.278821 rad였다. 이는 첫 action이 다음 발목 명령에 어떻게 들어가는지 확인한 정적 재생값이다. [29축 단일 교체 결과](previous-action-joints.csv)

**연구 설계에 쓰는 범위.** 독립적인 reset 검사 항목으로 첫 지연 목표의 출처, 첫 정책이 실제로 받은 직전 action, 두 번째 정책에 피드백된 첫 action, 첫 두 호출에서의 요청각 여유를 저장할 근거가 생겼다. 정상 이력에 0을 계속 채우거나 위반 출력을 자르면 다른 폐루프 정책이 되므로 원본 PT의 계단 성능 판정은 BLOCKED로 남긴다. 접촉 전 중단이어서 이 PT에 대한 발 미끄러짐, 걸림, 착지 능력은 측정되지 않았다.

## M4 실물 근거 재확인

기존 연구실 기록은 D435i 깊이 수신을 확인했고, 저장소의 `config/calibration.example.json`은 높이 0.8 m가 포함된 형식 예제라고 명시한다. 개발 PC의 기존 `g1_realsense_pose_docker_v0.1.0.zip`부터 `v0.5.0.zip`까지 6개 배포본의 `VALIDATION_RESULTS.json`도 확인했다. v0.1.0은 USB 부재, 나머지 다섯 건의 `camera.model`은 D415다. v0.5.0 내부 검증 JSON의 SHA-256은 `1e92cdaf0e5d49b6335c6ff9e182af1f443ff5986a570190f5a787811370c55d`다. 이 자료로 연구실 G1 탑재 D435i 위치·방향 오차나 실계단에서의 깊이 오차 분포를 정할 수 없다. [교정 파일 원문](../../../config/calibration.example.json) · [실기체 기록과 M4 항목별 근거](../2026-12-09-hiking-data-collection/field-evidence.md)

| M4 시험 | 이번에 확인한 자료 | 수치 범위를 정하는 데 필요한 관측 |
|---|---|---|
| 연구실 신발–계단 마찰 | 재료쌍에 대응하는 실측 범위 미확보, BLOCKED | 같은 신발과 디딤면의 하중, 접선력과 미끄러짐 시작 시점 |
| 카메라 장착 편차 | 탑재 G1 반복 장착 실측 미확보, BLOCKED | 몸통·광학 프레임의 6자유도 기준 변환과 반복 측정한 편차 |
| 실계단에서의 D435i 오차 | 깊이 수신 기록과 설정 예제만으로 분포 산출 불가, BLOCKED | 기하 정답·보정 자세와 연결한 원본 깊이, 거리·입사각별 잔차와 결측률 |

## 재현

개발 PC의 격리된 native SIM 컨테이너 `jsj-hiking-20261209-native`에서 실행했다. 네트워크 모드는 `none`, 호스트 마운트는 0개, GPU는 GeForce RTX 3080 12 GiB다. 이미지 ID는 `sha256:c7416b212fa7ce74a398aade888eb05c97a640a33cde16b8bc7771333a5a1819`다. 코드 기준 리비전은 `dc66b73d0d19447c9ca018a2ec18e20c6a67f5bf`이며 InstinctMJ 0.1.0, MJLab 1.6.0, instinct_rl 1.0.2, MuJoCo / MuJoCo-Warp 3.11.0, Warp 1.14.0, PyTorch 2.10.0, NumPy 2.4.2, Python 3.11.18이었다. 모델과 4개 부속 파일의 해시는 각 실행 폴더의 `diagnostic.json`에, 안전 한계 파일 해시는 `joints.json`에 있다. [데이터 사전](../2026-12-09-hiking-data-collection/native/README.md) · [원자료 압축](raw.tar.gz)

이번 원본은 컨테이너의 `/output/recheck-1210`에 있다. `raw.tar.gz`의 SHA-256은 `1bfdb9056ee90bf1106c308d378e8020ef9b5a2b8eefb19a33613576ae1d1c77`이다. 압축 파일에는 조건별 실제 명령 인자·종료 정보·촬영·관절·정책·솔버 원시 신호, 표준출력과 `runtime-sha256.txt`가 들어 있다. 실제 종료 코드 3을 받은 유효 재생은 3회, 무효 재생은 0회다.

**개발 PC의 native SIM 컨테이너 내부.** 검증된 저자 자산을 `/data`, 저장소를 `/workspace`에 둔다. 새 실행 디렉터리를 사용한다. 각 guard 종료 코드는 3이다. 이전 쌍이 있으면 분석 명령에 `--prior /output/collection-1210b`를 붙여 신호별 재현 오차를 쓸 수 있다. 배포 문서의 `raw.tar.gz`를 풀어도 분석 명령의 첫 경로로 쓸 수 있다.

```bash
cd /workspace
mkdir /output/native-new
for trial in author stairs stairs-reset-target
do
  python -u simulation/policy/upstream/diagnose_start.py --case "$trial" --full-trace \
    --output "/output/native-new/$trial" >"/output/native-new/$trial.log" 2>&1
  test "$?" -eq 3 || exit 1
done
python docs/experiments/2026-12-10-native-recheck/analyze.py \
  /output/native-new /data /output/native-analysis
```
