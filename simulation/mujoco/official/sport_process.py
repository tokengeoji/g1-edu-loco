# Author: Codex (IIC)
"""Keep one domain-0 SDK service alive for the lifetime of the physics server."""
from contextlib import contextmanager
import fcntl
import subprocess


@contextmanager
def sport_process():
    with open("/run/g1-tools/sport.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("이 컨테이너에 DDS sport 서비스가 이미 실행 중입니다.") from error
        with subprocess.Popen(["g1-sim-dds"]) as service:
            try:
                yield service
            finally:
                if service.poll() is None:
                    service.terminate()
                    try:
                        service.wait(timeout=4)
                    except subprocess.TimeoutExpired:
                        service.kill()
