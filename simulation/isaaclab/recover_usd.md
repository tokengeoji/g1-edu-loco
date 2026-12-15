<!-- Author: Codex (IIC) -->
# 기존 작업 컨테이너에서 USD 다운로드 재개

`prepare_usd.py`에서 `Temporary failure in name resolution`로 종료되었으면 **현재 SSH 터미널**에서 우선 같은 컨테이너를 재시작한다. 준비기는 이미 받은 USD를 SHA-256으로 확인하고 필요한 파일부터 받는다.

```bash
docker start -ai jsj-g1-stair-a6000-1
```

같은 오류로 다시 SSH 호스트 프롬프트가 나오면 아래 블록을 한 번 실행한다. 이 절차는 **이미 생성되어 종료된** 초기 버전의 컨테이너에 적용한다. GPU 할당·프로젝트 체크아웃·실험용 소스 커밋을 유지한다. 같은 컨테이너의 `/tmp`에서 수정된 다운로드 도구만 실행해 원래 준비기가 읽는 경로에 모델을 채운다. 네 개 USD 파일 각각은 기존 준비기에 고정한 SHA-256과 일치해야 한다.

```bash
(
  set -eu
  c=jsj-g1-stair-a6000-1
  test "$(docker inspect --format '{{.State.Status}} {{index .Config.Labels "org.iic.purpose"}}' "$c")" = 'exited g1-stair-sim'
  docker start "$c" >/dev/null
  trap 'docker kill --signal=CONT "$c" >/dev/null 2>&1 || :' EXIT
  docker kill --signal=STOP "$c" >/dev/null
  docker exec -w /workspace/g1-edu-loco "$c" bash -ec '
    fix=748fa3b5c9b8ed85fddb50004f9980f218aff8cc
    git fetch --no-tags --depth=1 origin "$fix"
    test "$(git rev-parse FETCH_HEAD)" = "$fix"
    script=$(mktemp /tmp/jsj-usd-XXXXXXXX.py)
    trap "rm -f -- \"$script\"" EXIT
    git show "${fix}:simulation/isaaclab/prepare_usd.py" > "$script"
    /isaac-sim/python.sh "$script" /workspace/unitree_model
  '
  docker kill --signal=CONT "$c" >/dev/null
  trap - EXIT
  if [[ $(docker inspect --format '{{.State.Running}}' "$c") == true ]]; then
    docker attach "$c" || :
  fi
  if [[ $(docker inspect --format '{{.State.Status}}' "$c") == exited ]] &&
     ! docker cp "$c:/workspace/.jsj-g1-prepared-commit" - >/dev/null 2>&1; then
    docker start -ai "$c"
  fi
)
```

`STOP`은 최초 설치 오류로 PID 1이 곧바로 끝나는 것을 잠시 보류한다. 그동안 `docker exec`는 같은 컨테이너에서 USD 다운로드만 수행한다. 디스크에 저장할 때 검증된 임시 파일을 원자적으로 교체하므로 이전 다운로드가 동시에 마무리되어도 동일한 내용이 남는다. `CONT`로 원래 시작 절차를 재개한다. 원래 준비기가 이미 실패한 경우에는 실제 준비 완료 기록을 검사한 뒤 같은 컨테이너를 한 번 재시작한다. 완료 문구가 이미 출력된 상태에서 연결되면 Enter를 누른다.

복구 도중 SSH 연결이 끊겨 PID 1이 정지 상태에 남았으면 같은 서버에서 `docker kill --signal=CONT jsj-g1-stair-a6000-1`로 재개할 수 있다. 다운로드가 실패하면 마지막 오류 줄의 도메인·종류와 `docker logs --tail 40 jsj-g1-stair-a6000-1` 출력을 확인한다. 두 공식 배포 경로 모두에 대한 DNS 또는 HTTPS 접근이 막혀 있으면 해당 네트워크 접근이 복구되거나 검증된 자료가 공급되어야 한다.

개발 PC의 CPU 컨테이너에서 위 복구 명령을 시험했다. 기존 프로젝트 커밋 `3f1cb513`을 유지한 상태에서 실제 USD 4개를 받았고 기존 준비기가 디스크에서 네 해시를 다시 확인했다. 별도 실행에서는 Hugging Face 연결을 의도적으로 차단하고, 수정된 준비기가 Unitree 공식 GitHub에서 4개 전부 받아 동일한 해시를 검증하는 것도 확인했다. A6000 서버에서의 성공 여부는 그 터미널의 출력으로 확인한다.
