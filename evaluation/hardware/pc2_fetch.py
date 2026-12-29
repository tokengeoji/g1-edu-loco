# Author: Codex (IIC)
"""Fetch the private B0 data file inside the PC2 diagnostic container."""
import getpass
import hashlib
import http.client
import os
import re
import sys
import tempfile
import warnings

if __package__:
    from .pc2_stairs import BUNDLE, BUNDLE_BYTES, BUNDLE_SHA, require
else:
    from pc2_stairs import BUNDLE, BUNDLE_BYTES, BUNDLE_SHA, require


def fetch(ident, dest=BUNDLE):
    require(re.fullmatch(r"[A-Za-z0-9_-]{12,120}", ident), "잘못된 Drive 파일 ID")
    require(sys.stdin.isatty(), "PC2 대화형 터미널 전용")
    require(not dest.is_symlink() and not dest.exists(), "기존 모델 파일을 보존합니다.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        token = getpass.getpass("Drive 읽기용 단기 OAuth 액세스 토큰 (화면에 표시하지 않음) > ")
    require(token and token.isascii() and token.isprintable() and not any(c.isspace() for c in token),
            "토큰 형식 오류")
    connection = http.client.HTTPSConnection("www.googleapis.com", timeout=45)
    try:
        connection.request("GET", "/drive/v3/files/"+ident+"?alt=media",
                           headers={"Authorization": "Bearer "+token})
        response = connection.getresponse()
        require(response.status == 200, f"Drive 응답 HTTP {response.status}")
        data = response.read(BUNDLE_BYTES+1)
    finally:
        connection.close()
    require(len(data) == BUNDLE_BYTES and hashlib.sha256(data).hexdigest() == BUNDLE_SHA,
            "다운로드한 모델의 크기 또는 SHA-256 불일치")
    with tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, dest)
    print(dest.name, BUNDLE_SHA)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("사용법 · g1-stair-fetch DRIVE_FILE_ID")
    try:
        fetch(sys.argv[1])
    except (ValueError, OSError, EOFError, http.client.HTTPException, getpass.GetPassWarning):
        # Never print request headers, response bodies or credential material.
        sys.exit("모델 수신 실패 · 기존 파일, 인증, 연결 및 무결성 확인")
