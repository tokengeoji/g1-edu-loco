# 적응형 PPO 전환 후 학습 프로세스 인식

원본·물질점 실행은 같은 적응형 PPO 작업 트리에서 각자의 출력 경로를 사용한다. 기존 감시기는 고정된 옛 체크아웃에서만 실행 파일을 찾아, 학습기가 정상적으로 체크포인트를 쓰는 동안에도 상태를 supervised_retry로 표시했다.

패치는 실행별 adaptive-ppo-launch.json의 스키마·런 이름·절대 작업 트리와 Git 루트·리비전·부모 체크포인트 SHA 형식을 확인한다. 실행 중인 Python의 실제 스크립트와 출력 경로, 적응형 플래그와 부모 SHA도 일치해야 한다. 배포 정보가 없거나 잘못된 경우에는 원래 체크아웃을 확인한다. 기존 평가·백업 조회 및 명시적 종료 처리 코드는 그대로 사용한다.

기존 런 디렉터리를 대상으로 다음 명령을 실행한다. 설치기는 새 소스를 시험하고 이전 파일을 SHA로 명명해 보존한 뒤 파일을 원자적으로 교체한다. 같은 패치를 다시 적용해도 파일이 추가되지 않는다.

```bash
/isaac-sim/python.sh install_health_identity.py "$run"
/isaac-sim/python.sh test_health_identity.py "$run/health_watch.py"
```

실제 배포에서는 실행별 .health.lock 소유와 감시기의 argv·cwd를 확인해 해당 감시기 PID만 교체했다. 전후에 학습기·대조군·감독기 프로세스의 시작 tick을 확인했다. health.stop 또는 의도적 중지·완료는 기존 상태를 유지한다. [실행 속성·첫 두 번의 자동 기록](deployment.json)
