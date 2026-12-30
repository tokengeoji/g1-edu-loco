<!-- Author: Codex (IIC) -->
# G1 EDU 실기체 트러블슈팅

[운영 가이드](README.md) · [텔레옵 키 안내](../../src/g1_teleop/README.md#b0-control) · [B0 시험 결과와 검증 한계](stair-policy.md) · [실기 인계 집계와 영상 대조](../experiments/2026-12-30-pc2/README.md)

**인계 직후 힘이 빠졌다면 실기체에서 같은 동작을 반복하지 않는다.** 기체가 지지된 상태에서 기존 터미널 출력과 저장된 기록부터 확인한다. 이 문서의 진단 명령은 모터 명령을 보내지 않는다.

| 화면에 나온 메시지나 증상 | 먼저 확인할 항목 |
|---|---|
| [`s`를 눌러도 전환되지 않음](#selection) | GPU 버전, 소문자 키, 실제 FSM |
| [`인계 요청 수락` 뒤 `FSM 1000 미확인`](#ownership) | 요청 응답과 실제 제어권 확인을 구분 |
| [전진 입력 없이 Enter 직후 무릎이 꺾이거나 힘이 빠짐](#support) | 첫 쓰기 여부와 무릎·발목 토크 변화 |
| [`20 ms 이상` 또는 `송신 중단`](#timing) | 실패 단계, 송신 횟수와 최대 간격 |
| [`첫 자세 차이` 또는 정책 시작 후 자세 이상](#joints) | 실행 버전, 관절 순서, 게인과 이전 동작 이력 |
| [`USB 깊이 40 ms 초과`](#depth) | 깊이 수신 시각과 정책이 선택한 영상 시각 |
| [전진하지 않음, 갑자기 802로 돌아옴](#return) | B0 송신 상태, 전진 입력 시각, 복귀 요청 유무 |
| [PC2 재부팅 후 컨테이너가 켜짐](#docker) | Docker 재시작 정책과 컨테이너 시작 명령 |

<a id="selection"></a>
## `s`를 눌러도 모드가 바뀌지 않는다

- **버전 확인** — GPU 개발본은 시작 안내에 `WalkRun FSM 802에서 s`가 나온다. `FSM 501에서 s`나 `관절 위치 유지`가 표시되면 과거 버전이다. 추론과 송신을 분리한 버전에는 `추론 50 Hz / 송신 200 Hz 분리`도 표시된다. 이미 열었던 텔레옵은 실행 중에 새 코드로 바뀌지 않는다.
- **키와 단계 확인** — 소문자 `s`는 내장 보행에 정지를 요청하고 B0를 준비한다. 대문자 `S`로는 선택할 수 없다. `준비 완료` 단계까지 B0의 모터 송신은 0회다. 준비 후 Enter를 받은 시점에 처음으로 제어권 인계를 요청한다.
- **현재 모드 확인** — `FSM 802 요청 수락 · 현재 FSM=501`은 조회 시점에 여전히 501이었다는 뜻이다. 이 기체의 501은 내장 허리 3자유도 보행, 802는 WalkRun이다. `s`가 501에서 802로 자동 전환하지 않는다. [기체에서 확인한 모드](../teleop-802-501-comparison.md)

**컨테이너 내부**에서 현재 FSM, `GetFsmMode`와 보행 서비스 상태만 읽는다. `GetFsmMode=0`은 서비스가 보고한 정적 상태다. 양발 지지와 실제 직립은 이 값으로 확인할 수 없다.

```bash
g1 teleop --status
```

<a id="ownership"></a>
## 인계 요청은 수락됐는데 FSM 1000이 확인되지 않는다

[Unitree 공식 예제 FAQ](https://github.com/unitreerobotics/unitree-app-templates/blob/7b3edef4fbd44ec872a906d7945877321f3aad5f/g1_mimic_demo/README.md#start-does-not-enter-user-control)는 시작 상태로 WALKRUN을 지정하고 인계 후 FSM 1000을 확인한다. 프로젝트는 [User Development Mode](https://support.unitree.com/home/en/G1_developer/high_motion_development)의 `SwitchToUserCtrl()`과 `rt/user_lowcmd`를 쓴다. 별도 디버그 모드 강제 진입이나 호스트 서비스 변경은 이 경로의 절차에 없다.

| 마지막으로 확인된 메시지 | 판단과 다음 확인 |
|---|---|
| `B0 준비 실패 · 인계 요청 없음` | 제어권 요청 전이다. 앞에 표시된 [카메라](#depth), [관절](#joints), CUDA 또는 구독자 오류를 확인한다. |
| `B0 정지 목표 갱신 중 · 인계 요청 없음` | 준비 이후에도 유효한 속도 0 목표가 계속 필요하다. 영상이나 CUDA 추론 지연을 확인한다. |
| `인계 요청 수락` | 서비스 호출이 성공했다. 이어지는 FSM 조회 결과를 찾는다. |
| `4초 내 FSM 1000 미확인` | 이 텔레옵은 B0 모터 송신을 시작하지 않았다. 마지막 FSM과 인계 직전 모드를 대조한다. 조회 사이 기체 상태는 알 수 없다. |
| `FSM 1000 확인 이후` | 사용자 제어를 관측했다. [첫 쓰기 및 송신 간격](#trace)을 확인한다. |
| `B0 모터 목표 송신 시작` | 첫 DDS 쓰기가 성공했다. 후속 LowState에서 관절 반응을 대조한다. 개별 명령의 적용 시각은 알 수 없다. |

<a id="support"></a>
## 전진 키를 누르지 않았는데 Enter 직후 힘이 빠진다

속도 0에서도 B0는 29축 관절 목표를 갱신한다. 전진 입력이 없어도 인계 순간 몸을 지지하는 제어기가 바뀐다. 힘이 빠진 느낌만으로 댐핑 모드 진입이나 정책 오류를 판정할 수 없다.

1. **첫 쓰기가 없으면** `writes=0`과 종료 표시 `end`를 함께 확인한다. `closed`는 작업 종료를 뜻하며 내장 제어 복귀까지 확인하지 않는다. 구독자 미확인, 송신 오류, 상태 수신 지연을 구분한다.
2. **몇 번 쓰고 중단됐다면** 첫 쓰기부터 마지막 쓰기까지의 간격과 종료 사유를 확인한다. `max_gap_ns`는 성공한 두 쓰기 사이의 최댓값이다. 쓰기가 한 번뿐이면 0이어도 송신이 지속됐다는 근거가 없다.
3. **쓰기가 이어졌다면** [SDK 순서](../../src/g1stairs/monitoring/telemetry.py)의 0부터 센 왼쪽·오른쪽 무릎 3·9번, 발목 pitch 4·10번의 인계 전후 `tau_est`, `q`, `dq`와 `target`, `demand_nm`을 비교한다. 같은 시점의 몸통 `wxyz`와 `gyro`도 본다. 목표와 측정각이 같으면 위치 오차에 따른 비례 토크는 0이다. 실제 토크는 속도와 다른 토크 항에도 영향을 받는다.
4. **특정 관절만 반응이 다르면** `motor_mode`와 `motorstate`의 변화, [관절 매핑과 게인](#joints)을 확인한다. 명령의 `mode`와 관절이 회신한 상태 필드는 따로 본다.

[다른 G1 개발팀의 실기 사례](https://zenn.dev/algo_dynamics/articles/g1-switch-to-user-ctrl)에서도 명령 공백, 첫 자세의 지지 토크 부족, 게인 순서 오류를 조사했다. 해당 사례는 다른 정책으로 여러 조건을 함께 변경했다. [연구실 기체의 낙상 보고](stair-policy.md#standing-output)에는 당시 첫 명령의 기체 적용 시각과 토크 이력이 없어 같은 원인으로 확정할 수 없다.

<a id="trace"></a>
### 인계 기록 읽기

분리 송신 버전은 인계 요청 시점부터의 기록과 직전 상태 일부를 메모리에 보관하고 모터 작업 프로세스가 종료할 때 `/workspace/runs/b0-handoff-*/handoff.json`에 저장한다. 인계가 확인되지 않으면 요청 시각만 남을 수 있다. 구버전, 강제 종료, 저장 오류라면 파일이 없을 수 있다. 원본 기록은 컨테이너 안에 보관한다.

[한 단 모드](single-step.md) 도입 이후에는 인계 전 최대 60행과 인계 직후 200행에 이어 마지막 최대 600행(200 Hz에서 약 3초)을 남긴다. `clock_anchor`로 UTC를 추정한다. `command`와 `speed_m_s`는 처리 중인 입력이며 송신 성공은 `write_ns`로 구분한다. 한 단 모드에서 `step_phase`도 남긴다. `times.last_owner_ns`는 최근 FSM 1000 확인 시각이다. 작업 프로세스가 살아 있는 동안 텔레옵이 제어권 이탈을 관측해 전달한 경우에만 `exit_fsm`, `exit_observed_ns`가 남는다. 종료 후 FSM은 이 기록으로 알 수 없다. PD 초과 문구는 정책 목표와 속도 제한 후 송신 후보를 구분한다.

**컨테이너 내부**에서 가장 최근에 저장한 인계 기록을 읽는다. 특정 기록을 보려면 같은 명령 뒤에 해당 기록 폴더 경로를 붙인다. 이 명령은 저장된 파일만 읽으며 모델, 카메라, DDS를 열지 않는다.

```bash
g1-stair --handoff
```

| 출력 | 해석 |
|---|---|
| RPC, 응답→1000 | 인계 요청부터 서비스 응답까지, 응답부터 PC2가 FSM 1000을 읽기까지 각각 걸린 시간이다. 펌웨어 내부 전환 시각은 알 수 없다. |
| 1000→첫 쓰기, 최대 간격 | 첫 쓰기는 SDK 호출 성공 시점이다. 최대 간격은 전체 송신 동안 계산한다. 기록에 생략된 중간 샘플은 공백으로 세지 않는다. |
| 인계 전 추정 / 첫 PD 요구 / 첫 쓰기 후 추정 | 요청 직전 LowState의 `tau_est`, 첫 관절 목표와 게인으로 계산한 `demand_nm`, 첫 쓰기 뒤 수신한 LowState의 `tau_est`다. 미수신은 `?`로 표시한다. 수신 시점과 모터 적용 시점은 다를 수 있다. |
| 이후 mode / motorstate | 모터 상태 메시지의 원시 값이다. 지속적으로 비정상인 관절은 기체 버전에 맞는 제조사 상태표와 비교한다. 이 값 하나로 댐핑, 균형 상실이나 제어권을 판정하지 않는다. |

**속도 0 요청 중에도 발은 움직일 수 있다.** 전진 키를 누른 첫 5 ms에 직전 정지 목표가 남는 경우도 있다. `command`와 `speed_m_s`는 처리 중인 입력이다. `candidate_ns`는 검사한 후보의 추론 입력 시각, `policy_sample_ns`와 `policy_speed_m_s`는 쓰기에 성공한 목표를 만든 추론의 입력 시각과 속도다. `rejected_forward`가 있으면 해당 전진 요청이 거부됐다. 최종 표본에 쓰기가 없을 때 이전 쓰기를 복사하지 않는다.

새 분리 송신 버전은 같은 폴더의 `policy.npz`에 카메라 수신 시각, 실제 18×32 Z16 입력과 단위, SDK 순서의 관절값, 몸통 IMU, 직전 목표, 속도와 경과 시간, 응답을 저장한다. 인계 요청 전 36개, 요청 후 처음 50개와 마지막 최대 3,000개 추론을 보관한다. 파일은 송신기가 닫힌 뒤 작성한다. 부하가 큰 원본 컬러 영상은 저장하지 않는다.

- `target`은 B0 응답이다. 응답이 없으면 `reply_ns=-1`이고 목표는 결측이다. `eligible`은 응답 시점에 입력과 시간이 유효했다는 의미다. 실제 송신 횟수는 `writes`로 확인한다. 관절 검사와 속도 제한을 거친 실제 송신 목표는 `handoff.json`에 있다.
- **컨테이너 내부**에서 `g1-stair --state /workspace/runs/<run>/policy.npz --backend cpu`로 재계산한다. `<run>`은 보관된 인계 폴더명으로 바꾼다. 송신하지 않은 응답도 정책 이력에 포함한다. `sequence`가 끊기면 36개 영상 이력과 초기 깊이 평균이 다시 확보된 구간만 비교한다. `compared`가 0이면 일치 여부를 판단할 수 없다. 이전 버전의 누락된 영상을 복원할 수는 없다.

[기록 형식과 조회 코드](../../evaluation/hardware/handoff_trace.py) · [분리 송신 시험 결과](stair-policy.md#split)

<a id="timing"></a>
## 20 ms 지연 또는 송신 중단 메시지가 나온다

- `단일 주기 처리 지연`, `송신 전 주기 지연` 뒤에 **인계 요청 없음**이 붙으면 준비 중 실패했다. **FSM 1000 확인 이후**가 붙으면 제어권 확인 후 종료됐다. 두 메시지가 나온 [기존 버전의 시험 결과](stair-policy.md#standing-output)를 구분한다.
- 분리 버전의 목표 주기는 정책 추론 20 ms, 모터 갱신 5 ms다. 한 번 늦어진 미송신 명령을 폐기하고 새 상태로 다시 계산한다. 지연 횟수만으로 송신 종료를 판정하지 않는다. [제어 루프](../../evaluation/hardware/pc2_stairs.py)에서 출력한 종료 사유를 확인한다.
- `모터 갱신 40 ms 초과`는 송신 간격, `B0 추론 응답 40 ms 초과`는 정책 요청 후 대기 시간, `관절 또는 IMU 수신 지연`은 센서 수신 시각을 가리킨다. 이 값은 프로젝트 기준이다. 펌웨어가 언제 어느 모드로 복귀할지는 이 기준으로 예측할 수 없다.

<a id="joints"></a>
## 첫 자세 차이나 관절별 반응 이상이 나타난다

`첫 자세 차이 20 ms 이동각 초과 · left_elbow_joint · 1.299배`는 구버전에서 첫 목표와 측정각의 차이를 한 정책 주기의 이동 가능 각도로 나눈 값이다. 처리 시간 지연과 다른 검사다. [현재 추종 방식](stair-policy.md#tracking)은 여러 송신 주기에 걸쳐 목표를 따라간다.

[Unitree의 정책 동작 이상 FAQ](https://github.com/unitreerobotics/unitree-app-templates/blob/7b3edef4fbd44ec872a906d7945877321f3aad5f/g1_mimic_demo/README.md#the-policy-starts-but-the-motion-is-wrong)에 따라 출력 차원, 관절 순서, 기본각과 이력을 확인한다. B0에서는 [관절별 각도·게인 변환](../../evaluation/hardware/b0_replay.py), 허리 세 축 부호, 직전 송신 목표가 다음 관측에 들어가는지 [29축 대응 시험](../../evaluation/hardware/test_b0_mapping.py)으로 대조한다.

공식 WalkRun 예제의 [29축 설정](https://github.com/unitreerobotics/unitree-app-templates/blob/7b3edef4fbd44ec872a906d7945877321f3aad5f/g1_mimic_demo/deploy_template/config/config.yaml#L14-L21)을 [관절별 명령에 적용하는 코드](https://github.com/unitreerobotics/unitree-app-templates/blob/7b3edef4fbd44ec872a906d7945877321f3aad5f/g1_mimic_demo/deploy_template/include/FSM/State_Passive.h#L13-L20)와 [이 프로젝트의 송신 코드](../../src/g1_teleop/native/userctrl.cpp)를 함께 확인한다. 분리 송신 버전은 SDK 슬롯 0~28에서 명령의 `mode=1`을 설정하고 미사용 6개 슬롯은 0으로 둔다. 이 기체의 펌웨어가 해당 값을 처리하는 방식과 낙상의 인과관계는 미확인이다.

**컨테이너 내부**에서 텔레옵 작업 종료 후 저장된 모델과 CUDA 실행, SDK 직렬화를 점검한다. 이 검사는 DDS 채널을 열지 않으며 실기 균형과 모터 응답은 검증하지 않는다.

```bash
g1-stair --check --backend cuda
```

<a id="depth"></a>
## 카메라 프레임은 늘어나는데 USB 깊이가 40 ms를 넘는다

**컨테이너 내부**에서 D435i의 컬러와 깊이 수신을 따로 확인한다.

```bash
g1 camera status --wait 20
```

- **깊이 수신이 멈춤** — [USB 장치 매핑과 센서 확인](../../docker/gpu/README.md#camera-remap)에서 D435i와 다른 카메라를 구분한다. 컬러 수신만으로 깊이 수신을 판단하지 않는다.
- **깊이 수신은 이어짐** — 누적 유효 프레임 수는 각 추론에 사용한 프레임의 지연을 알려주지 않는다. 정책은 수신 후 20~40 ms가 지난 영상을 선택한다. 분리 버전에서는 이 구간이 잠시 비어도 유효한 새 깊이가 도착했다면 해당 추론을 건너뛴다. 마지막 유효 깊이 수신 후 40 ms가 넘으면 `USB 깊이 수신 중단`이 표시될 수 있다. [센서 진단](stair-policy.md#diagnostics) 깊이가 전부 0인 프레임은 유효 시각을 갱신하지 않는다.
- 내장 보행에는 D435i가 필요 없다. B0는 속도 0일 때도 깊이 입력을 사용한다. 카메라가 끊긴 상태의 자립 균형은 검증되지 않았다.

<a id="return"></a>
## 전진하지 않거나 내장 보행으로 돌아왔다

- `Move(7105) 수락`은 내장 보행 서비스의 응답이다. 실제 발걸음과 B0 실행 여부는 별도로 확인한다.
- B0는 인계 후 속도 0으로 시작한다. 첫 쓰기 성공 후 받은 새 전진 입력만 유효하다. `첫 전진 거부`, 입력 만료, 정지 요청 여부를 확인한다. 속도 0 요청만으로 정지 거리를 알 수 없다.
- `B0 미동작` 뒤 802가 조회됐다면 **내장 보행 복귀 요청 수락**이 앞에 있었는지 확인한다. [텔레옵](../../src/g1_teleop/control.py)은 송신 오류 때 자동으로 복귀 명령을 보내지 않는다. 이후 802가 확인돼도 복귀 원인과 실제 균형 회복은 불명이다.
- B0가 종료되고 기체가 이미 내장 501 또는 802의 정적 상태라면 `b`는 상태를 조회하고 키 입력을 복구한다. B0가 제어 중일 때의 `b`는 복귀 선택이므로 [상태별 의미](../../src/g1_teleop/README.md#b0-control)를 구분한다. Ctrl+C로 송신을 끝내도 내장 제어 복귀가 보장되지는 않는다.

<a id="docker"></a>
## 컨테이너는 수동으로, 카메라는 자동으로 켜고 싶다

**G1 호스트**에서 대상 이름, 역할, 재시작 정책과 시작 명령을 조회한다.

```bash
docker inspect -f '{{.Name}} {{index .Config.Labels "org.iic.g1.role"}} {{.HostConfig.RestartPolicy.Name}} {{json .Config.Cmd}}' jsj-g1-gpu-d435i
```

목표 설정은 역할 `operator-gpu`, 재시작 정책 `no`, 시작 명령 `["g1","camera","keep-alive"]`다. `unless-stopped`가 보이면 [운영 컨테이너 재시작 정책](../../docker/gpu/README.md#컨테이너-수동-시작과-카메라-자동-실행)을 확인한다. [Docker 재시작 정책 변경](https://docs.docker.com/reference/cli/docker/container/update/#update-a-containers-restart-policy---restart)은 이미 실행 중인 컨테이너를 중지하지 않는다. SSH나 `docker exec` 셸을 닫아도 컨테이너와 그 안의 카메라 발행기는 계속 실행된다.
