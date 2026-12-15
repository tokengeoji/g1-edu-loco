# Isaac Round 2 deployment

The two Ed25519 attestations bind the policy provenance, input files, command lines, immutable source revision and service scripts of the actual deployments. The model and Adam state at entry are the same Round 1 PPO 320 bytes. Both runs use seed 31001, 75 native Isaac lanes, strict material slip and the official 29-joint policy.

| Run | GPU port | Budget | Ankle reward |
| --- | ---: | --- | --- |
| isaac-g1-official-stair-material-round2-v5 | 8775 | Until strict completion | Inherited default |
| isaac-g1-official-stair-material-round2-ankle-ab | 8776 | Three accepted PPO updates, through 323 | All loaded supports |

The prospective 75-condition evaluations at 320, 321 and 323 include both locked nominal and V5 at the same deterministic command seed. Fixed nominal uses 12/12/24 seconds. The V5 evaluation and collection use 18/18/30 seconds. The complete run state is under `/workspace/runs/<run>`. Files in this directory are copies of the signed actual launch manifests. A signature verifies identical bytes within the signed deployment. An independently registered personal identity is outside this per-deployment key scheme.

From this directory, verify the principal deployment as follows. Substitute `ankle` for `principal` to verify the comparison.

```sh
cd principal
base64 -d attestation.sig.b64 > /tmp/g1-round2-attestation.sig
openssl pkeyutl -verify -pubin -inkey attestation-ed25519.pub -rawin -in successor-attestation.json -sigfile /tmp/g1-round2-attestation.sig
```

At immutable commit `89ea2b27fc8263ffcf5ecdd814d31bad57a35bcc`, the native verifier also checks file hashes on the training host.

```sh
cd /workspace/g1-round2-stair-runtime
/isaac-sim/python.sh simulation/isaaclab/stair_command_successor.py verify /workspace/runs/isaac-g1-official-stair-material-round2-v5
/isaac-sim/python.sh simulation/isaaclab/stair_command_successor.py verify /workspace/runs/isaac-g1-official-stair-material-round2-ankle-ab
```
