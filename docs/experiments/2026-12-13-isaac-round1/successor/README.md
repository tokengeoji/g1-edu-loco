# 계승 실행 배포 서명

실행은 `isaac-g1-official-stair-material-round1-v5`다. 배포 기록은 부모 PPO 318 가중치, 실행 인자, 가동할 서비스 사본 및 학습 매니페스트의 SHA-256을 담고 있다. 아래 명령은 이 디렉터리에서 배포 당시 만든 Ed25519 공개키로 서명을 확인한다. 서명은 저장소에서 Base64로 표현했다. 공개키의 SHA-256은 `32b6f9189b7afcc188c10dcc2967c65c207ba51fedbf10150eae8d4b67ebf7b4`다.

```bash
sig=$(mktemp)
base64 -d attestation.sig.b64 > "$sig"
openssl pkeyutl -verify -rawin -pubin -inkey attestation-ed25519.pub \
  -in successor-attestation.json -sigfile "$sig"
rm "$sig"
```
