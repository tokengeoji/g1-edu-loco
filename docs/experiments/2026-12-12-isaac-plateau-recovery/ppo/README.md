# Official PPO optimizer recovery

The PPO 272 parent and its original 273 child were hard-linked from the live run before the rolling files advanced. The 75 complete sampled episodes contained 15,747 decisions. All 29 exploration samples per decision were recovered bit-for-bit from the parent CUDA state. The replay of the existing optimizer recovered the native actor to 5.96e-8, the critic to 1.12e-8 and log standard deviation exactly.

| One committed update | Existing optimizer | Adaptive policy, separate critic |
|---|---:|---:|
| Actor rate used | 4.6875e-7 | 2.5e-6 |
| Next actor rate | 4.6875e-7 | 6.6667e-6 |
| Critic rate | 4.6875e-7 | 3e-4 |
| Accepted Adam minibatches | 20 | 20 |
| Exact full-rollout KL | 0.004351 | 0.006664 |
| Value MSE on the training batch | 0.247027 | 0.174933 |
| Value MSE on the next rollout, recorded GAE target | 0.251881 | 0.172847 |
| Value MSE on the next rollout, realized return through termination | 4.988435 | 4.694612 |

Both arms received the same inputs, rewards, returns, order and initial Adam moments. The treatment rejected two complete proposals at actor rates 1e-5 and 5e-6, restored weights, moments and RNG after each and accepted 2.5e-6. The next rollout supplied an independent set of 14,241 states from the existing policy. The three sampled training completions in PPO 273 belong to the common parent. Frozen evaluation measures the resulting policies.

The historical logs show that PPO 1 rejected proposed KL values of 0.308503 and 0.019350. PPO 65 rejected 0.010317. Its 4.6875e-7 rate persisted through update 274, the last row in this audit. The logs establish the missing recovery path. Sampled mean return was −3.478 at update 1, −3.470 at 130, −3.281 at 272 and −3.407 at 274. Several reward and approach-curriculum changes occurred during that span, which limits cross-update return comparisons. The independent contribution of the initial critic to the KL overshoot remains undetermined. A separate test ran the new warm-up on the official first physical rollout. After 20 critic steps on 10,365 on-policy decisions the full actor and encoder remained byte-identical, scale remained identical, KL was zero, and critic parameters changed by up to 0.0060223. Mature checkpoints skip warm-up. The fresh-only schedule fits the critic for five successive rollout updates. The physical 0→1 replay tests the first warm-up on archived data. A separate regression test exercises the five-update transition and verifies that the next update can change the actor.

The optimizer uses two Adam parameter groups. A full-batch Gaussian KL above 0.01 rejects the proposal. A retry halves the policy rate for that proposal and restores the complete optimizer state. The durable policy rate adjusts by a smaller factor and can also increase after a small accepted KL. The critic rate stays at 3e-4. Gradient norm clipping is separate for the actor group and critic group. Three additional single-factor fits used the same 15,747 transitions, restored Adam moments and 20 steps. With grouped clipping and both learning rates at 4.6875e-7, KL was 0.004353 and value MSE was 0.239575. Raising only the critic rate to 3e-4 lowered MSE to 0.174933 and reproduced the grouped control actor hash exactly. Adapting only the policy rate raised KL to 0.006664 and retained the grouped control critic MSE of 0.239575. Its actor hash matched the combined treatment exactly. These comparisons measure one accepted update on this batch. [Single-factor fits](single-factor-optimizer.json)

The runtime evidence directory is `/workspace/runs/isaac-g1-official-stair-ft-v1/recovery-roadmap/ppo`. Each raw source, seed, hash and child path is recorded in [matched-optimizer.json](matched-optimizer.json). The next-rollout measurements are in [heldout-critic.json](heldout-critic.json). The initial 0→1 warm-up is in [bootstrap-warmup.json](bootstrap-warmup.json).

## Reproduction

Run from the checkout that contains the study code with the Isaac Python environment. The `--output` directory contains the preserved source file, original parent, child and batch paths listed in the evidence. Both panels use the evaluator from immutable revision `5da275e0c32e6fe034f1859527ee3c4e91bb6268`, seed 31001, rollout 0, legacy 75-lane placement, safe finish, randomized-entry-v3, and the original release dynamics.

```bash
run=/workspace/runs/isaac-g1-official-stair-ft-v1
/isaac-sim/python.sh -m simulation.isaaclab.stair_ppo_recovery_trial --output "$run/recovery-roadmap/ppo" --training "$run/training"
/isaac-sim/python.sh -m simulation.isaaclab.stair_ppo_recovery_trial --output "$run/recovery-roadmap/ppo" --training "$run/training" --optimizer-factors
/isaac-sim/python.sh -m simulation.isaaclab.stair_ppo_recovery_trial --output "$run/recovery-roadmap/ppo" --training "$run/training" --heldout-critic-only
/isaac-sim/python.sh -m simulation.isaaclab.stair_ppo_recovery_trial --output "$run/recovery-roadmap/ppo" --training "$run/training" --bootstrap-capture "$run/reward-ab-0000/capture.json"
```

## Verified optimizer-only deployment candidate

The isolated worktree `/workspace/g1-optimizer-recovery-273` starts from the live source revision `7abfaeff4d9a11aabf83fc570511c126ad1e5e0c`. The published patch reproduces its staged tree. It covers the optimizer, restore call sites and optimizer tests. Applying this patch to the original revision and replaying 272→273 reproduced the experimental adaptive child file byte for byte. A restore from that adaptive child retained all 23 Adam parameter states, their step tensors and stored moments exactly, as well as the two learning rates. [Restore evidence](actual-checkpoint-restore.json)

The exact file and tree hashes are in [optimizer-only-source.json](optimizer-only-source.json). The [deployment patch](optimizer-only.patch) passed a dry run on the live source checkout.

The read-only deployment preflight checks patch and source identity. Its optional `--verify-latest-parent` mode also checks the running PID and output, the complete durable checkpoint, and the private remote backup hash and size. It prints the two CLI arguments and exact parent hash for a supervised handover. The live trainer, health monitor and backup supervisor keep using `/workspace/g1-official-finetune`.

A selected production handover waits for the existing resume workflow to seal the current rollout, any scheduled evaluations and the private remote parent. Preserve intentionally stopped or completed sessions. At a guarded handover the owner rechecks the same trainer PID/start ticks, session, newest rolling sequence, hash and completed evaluation receipts, then deploys only the verified patch in the live source checkout. The first resume appends `--adaptive-official-ppo --optimizer-parent-sha256 <verified-parent-sha256>`. Subsequent resumes recover the groups, rates, warm-up counter and Adam moments from the saved checkpoint. Before accepting promotion, verify the first new progress row, actual KL, both learning rates, child checkpoint and private remote readback. Production activation remains a separate supervised decision.
