<!-- Author: Codex (IIC) -->
# G1 PC2 호스트에서 기존 컨테이너 시작·접속

PC2에 SSH로 로그인한 터미널에서 실행한다. 현재 연구실의 `jsj-g1-tools`는 여기에 해당한다.

**G1 호스트 · 컨테이너 상태 확인**

```bash
docker ps -a --filter 'name=^/jsj-g1-tools$' --format '{{.Names}}  {{.Status}}'
```

| 출력 | 다음 동작 |
| --- | --- |
| `Up …` | 바로 아래의 셸 접속 명령을 실행한다. |
| `Exited …` 또는 `Created` | 본인의 운영 컨테이너인지 확인한 뒤 시작하고 접속한다. |
| 출력이 비어 있음 | [컨테이너 최초 생성](container-creation-ko.md)을 따른다. |

시작하거나 재사용하기 전에 운영 이미지와 컨테이너의 이미지 ID 및 `operator-tools` 역할을 확인한다. 태그의 이미지 ID가 달라진 기존 컨테이너는 기록을 보관한 뒤 교체한다. [소유 대상·이미지 ID 확인과 기록 보관](previous-runs.md)

**G1 호스트 · 정지 상태일 때만 시작**

```bash
docker start jsj-g1-tools
```

**G1 호스트 · 컨테이너 셸에 접속**

```bash
docker exec -it jsj-g1-tools bash
```

이제 [컨테이너 내부 명령](operator-features-ko.md#depth)으로 RGB와 깊이 수신을 확인하고 두 영상을 기록한다. 다른 기능을 함께 실행할 때는 PC2에 새 SSH 터미널을 열어 같은 접속 명령을 실행한다. 컨테이너 셸에서 `exit`를 입력하면 G1 호스트 셸로 돌아간다. 기본 이미지에서 수동으로 시작한 깊이 발행기와 SSH 중계 셸은 촬영·수신이 끝날 때까지 열어 둔다.

<details>
<summary>카메라 발행까지 포함해 운영 컨테이너 전체를 종료할 때</summary>

다른 사용 작업과 녹화가 끝났고 저장을 확인했을 때만 실행한다. 실기체 조작 세션이 있으면 조작자가 먼저 정지와 종료를 확인한다.

**G1 호스트 · 전체 종료**

```bash
docker stop jsj-g1-tools
```

컨테이너 내부의 기록은 다음 시작 때 다시 열 수 있다. 교체 전에는 완료한 기록을 백업한다. [Windows 백업](stair-record-backup-ko.md) · [기존 컨테이너 보관](previous-runs.md)

</details>
