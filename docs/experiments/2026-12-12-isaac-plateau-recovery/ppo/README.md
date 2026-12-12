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

A preliminary run retained the historical minibatch early-stop and accepted four adaptive minibatches versus the control’s 20. Its weights and result are preserved under `pilot-minibatch-stop`. For the reported comparison, the full-batch KL check and rollback permit equal accepted budgets of 20 minibatches per arm. Both arms received the same inputs, rewards, returns, order and initial Adam moments. The treatment rejected two complete proposals at actor rates 1e-5 and 5e-6, restored weights, moments and RNG after each and accepted 2.5e-6. The next rollout supplied an independent set of 14,241 states from the existing policy. The three sampled training completions in PPO 273 belong to the common parent. Frozen evaluation measures the resulting policies.

The historical logs show that PPO 1 rejected proposed KL values of 0.308503 and 0.019350. PPO 65 rejected 0.010317. Its 4.6875e-7 rate persisted through update 274, the last row in this audit. The logs establish the missing recovery path. Sampled mean return was −3.478 at update 1, −3.470 at 130, −3.281 at 272 and −3.407 at 274. Several reward and approach-curriculum changes occurred during that span, which limits cross-update return comparisons. The independent contribution of the initial critic to the KL overshoot remains undetermined. A separate test ran the new warm-up on the official first physical rollout. After 20 critic steps on 10,365 on-policy decisions the full actor and encoder remained byte-identical, scale remained identical, KL was zero, and critic parameters changed by up to 0.0060223. Mature checkpoints skip warm-up. The fresh-only schedule fits the critic for five successive rollout updates. The physical 0→1 replay tests the first warm-up on archived data. A separate regression test exercises the five-update transition and verifies that the next update can change the actor.

The optimizer uses two Adam parameter groups. A full-batch Gaussian KL above 0.01 rejects the proposal. A retry halves the policy rate for that proposal and restores the complete optimizer state. A first rejection up to KL 0.015 divides the next durable proposal by 1.2. Larger or nonfinite overshoots divide it by 1.5. A first-pass acceptance below KL 0.005 multiplies the next proposal by 1.25. The allowed range is 1e-8 to 3e-5. The critic rate stays at 3e-4. Gradient norm clipping is separate for the actor group and critic group. Three additional single-factor fits used the same 15,747 transitions, restored Adam moments and 20 steps. With grouped clipping and both learning rates at 4.6875e-7, KL was 0.004353 and value MSE was 0.239575. Raising only the critic rate to 3e-4 lowered MSE to 0.174933 and reproduced the grouped control actor hash exactly. Adapting only the policy rate raised KL to 0.006664 and retained the grouped control critic MSE of 0.239575. Its actor hash matched the combined treatment exactly. These comparisons measure one accepted update on this batch. [Single-factor fits](single-factor-optimizer.json)

The runtime evidence directory is `/workspace/runs/isaac-g1-official-stair-ft-v1/recovery-roadmap/ppo`. Each raw source, seed, hash and child path is recorded in [matched-optimizer.json](matched-optimizer.json). The next-rollout measurements are in [heldout-critic.json](heldout-critic.json). The initial 0→1 warm-up is in [bootstrap-warmup.json](bootstrap-warmup.json).

## Frozen policy evaluation after one matched PPO update

Both frozen children used the same 75 initial physics, body, depth and configuration hashes. Denominators include all attempts. All four original safe completions were on downhill courses. The adaptive child retained one of those four.

| Course | Attempts per policy | First collision, original → adaptive | First stable support, original → adaptive | Safe completion, original → adaptive |
|---|---:|---:|---:|---:|
| Up | 25 | 11 → 8 | 5 → 7 | 0 → 0 |
| Down | 25 | 4 → 3 | 7 → 8 | 4 → 1 |
| Up and down | 25 | 6 → 9 | 6 → 6 | 0 → 0 |
| Total | 75 | 21 → 20 | 18 → 21 | 4 → 1 |

First contact occurred on 47 original and 49 adaptive lanes, giving collision fractions of 21/47 and 20/49 among reached lanes. Whole-episode failures moved between categories. Foot side collisions were 35 → 33, loaded-foot slips 23 → 27, joint-limit failures 4 → 6, and deadlines 9 → 8. The primary trainer retained its existing optimizer. [Paired fixed-model evidence](frozen-optimizer.json)

One preliminary control repeat had the same 4 safe completions and 21 first collisions. A separate RTX launch ended during initialization before producing a trajectory. Its console log is retained under the runtime directory in `pinned-adaptive-rtx-launch-failure`. Both panels counted in the table completed on the pinned source. [Control repeat](control-replication.json)

## Consecutive adaptive updates

Restoring the adaptive 273 child recovered its complete Adam groups and RNG. Fresh rollout 274 used its onboard observation pipeline, the original 75 physical lanes, seeded approach offsets and the next random-entry-v3 speed schedule. It contributed 14,323 transitions. All 23 Adam states advanced from step 5,438 to 5,458. The prior proposal of 6.6667e-6 was restored, rejected at full-rollout KL 0.013656, then accepted at 3.3333e-6 and KL 0.008174. The next saved proposal was 5.5556e-6 while the critic rate remained 3e-4. Two of the 75 sampled training trajectories safely completed. [Full 274 training and checkpoint receipt](adaptive-274.json)

Rollout 275 added 13,883 fresh decisions with one sampled completion. All Adam steps advanced from 5,458 to 5,478. The policy accepted 2.7778e-6 at KL 0.008080 after rejecting a 5.5556e-6 proposal at KL 0.010482. Its next proposal was 4.6296e-6 and its critic rate was 3e-4. Independent RNG replay for both fresh rollouts reproduced every 29-axis sampled raw action and the post-collection GPU state exactly. Each update changed all eight actor, eight encoder, six critic, and one log-scale tensor. [275 child](adaptive-275.json) · [274 raw replay](adaptive-274-resume-proof.json) · [275 raw replay](adaptive-275-resume-proof.json)

Both branches began from PPO 272 and ran 225 training episodes with 60 accepted Adam minibatches. On-policy trajectories differed in length. The existing optimizer used 15,747, 14,241 and 12,903 transitions (42,891 total). The adaptive optimizer used 15,747, 14,323 and 13,883 (43,953 total).

## Frozen PPO 275

Both models were graded on seed 31001 and rollout 0 using random-speed-entry-v3. The first column in each pair comes from the main run's archived periodic evaluation. The adaptive model ran in an independent Isaac process with the original release dynamics. All initial poses, 768-element body histories, requested commands and course configurations matched. [Main archive](primary-275.json) · [Paired raw grading](frozen-optimizer-275.json)

| Course | Trials per policy | First contact, main → adaptive | First collision | Stable first support | Safe completion |
|---|---:|---:|---:|---:|---:|
| Up | 25 | 17 → 15 | 8 → 6 | 4 → 7 | 0 → 0 |
| Down | 25 | 15 → 16 | 9 → 7 | 6 → 8 | 2 → 2 |
| Up and down | 25 | 17 → 17 | 7 → 6 | 5 → 5 | 0 → 0 |
| Total | 75 | 49 → 48 | 24 → 19 | 15 → 20 | 2 → 2 |

Among trials that reached the stairs the first-collision fractions were 24/49 and 19/48. Over all 75 starts, whole-episode side collisions were 36 → 33, support slips 26 → 21, joint-limit failures 2 → 2, deadlines 9 → 16 and incomplete descents 0 → 1. Mean original reward was −3.3065 → −3.2200. Both policies completed only downhill trials.

The complete first actor depth histories matched on 47/75 archived-versus-adaptive pairs. Among those 47, both policies reached the first step 28 times, first collisions were 15 → 11, stable first supports 7 → 11 and safe completions 2 → 0. The other 28 trials yielded 9 → 8 first collisions and 0 → 2 safe completions. Across 43,200 unique reset-image pixels, 270 processed values differed. The normalized maximum and RMS differences were 0.080284 and 0.001031. Three crop pixels changed validity between renders. Among pixels valid in both images the maximum raw axial difference was 0.291 mm and 28 pixels crossed a millimetre quantization boundary. Reapplying the recorded crop, fill, blur and normalization on CPU reproduced every initial actor image exactly. Lanes with the same validity masks had a maximum normalized difference of 0.0000991. [Initial image and outcome measurements](frozen-initial-archive-275.json)

The original PPO 275 checkpoint was also rerun from the same isolated source as the adaptive model. Reset physics, course configuration, actual actor body and depth inputs, and initial commands matched in all 75 pairs. The following counts use the existing strict completion detector. [Repeat results and trial receipts](frozen-optimizer-repeat-275.json)

| Course | Trials per policy | First contact, repeat → adaptive | First collision | Stable first support | Safe completion |
|---|---:|---:|---:|---:|---:|
| Up | 25 | 18 → 15 | 9 → 6 | 7 → 7 | 0 → 0 |
| Down | 25 | 14 → 16 | 6 → 7 | 7 → 8 | 3 → 2 |
| Up and down | 25 | 16 → 17 | 5 → 6 | 5 → 5 | 0 → 0 |
| Total | 75 | 48 → 48 | 20 → 19 | 19 → 20 | 3 → 2 |

Of the 48 contacts in each policy, 43 occurred on lanes where both policies reached the stairs. No lane safely completed under both policies. The original optimizer's repeat had 35 whole-episode side collisions, 26 slips, 3 joint-limit failures and 8 deadlines. The adaptive policy had 33, 21, 2 and 16 respectively, plus 1 incomplete descent. Mean original reward was −3.1663 on the repeated original and −3.2200 on the adaptive. These 75-condition trials use one seed.

In the repeat and adaptive panels, the maximum and RMS differences in the normalized initial image were both zero. With the same original checkpoint, archived and repeated runs produced bit-identical 29-axis first commands on the 47 lanes with bit-identical initial depths. Across all 75 input-identical repeat-versus-adaptive pairs, the largest first raw-action change after training was 0.008183. [All three input comparisons and subset outcomes](frozen-initial-all-275.json)

## Reproduction

Run from the checkout that contains the study code with the Isaac Python environment. The `--output` directory contains the preserved source file, original parent, child and batch paths listed in the evidence. The two PPO 273 panels used the evaluator from immutable revision `5da275e0c32e6fe034f1859527ee3c4e91bb6268`. The PPO 275 comparison used the primary-source revision `7abfaeff4d9a11aabf83fc570511c126ad1e5e0c` with the optimizer-only patch for the separate adaptive training. Each fixed panel used seed 31001, rollout 0, legacy 75-lane placement, safe finish, randomized-entry-v3 and the original release dynamics.

```bash
run=/workspace/runs/isaac-g1-official-stair-ft-v1
/isaac-sim/python.sh -m simulation.isaaclab.stair_ppo_recovery_trial --output "$run/recovery-roadmap/ppo" --training "$run/training"
/isaac-sim/python.sh -m simulation.isaaclab.stair_ppo_recovery_trial --output "$run/recovery-roadmap/ppo" --training "$run/training" --optimizer-factors
/isaac-sim/python.sh -m simulation.isaaclab.stair_ppo_recovery_trial --output "$run/recovery-roadmap/ppo" --training "$run/training" --heldout-critic-only
/isaac-sim/python.sh -m simulation.isaaclab.stair_ppo_recovery_trial --output "$run/recovery-roadmap/ppo" --training "$run/training" --bootstrap-capture "$run/reward-ab-0000/capture.json"
/isaac-sim/python.sh -m simulation.isaaclab.stair_ppo_recovery_trial --output "$run/recovery-roadmap/ppo" --training "$run/training" --grade-continuation
/isaac-sim/python.sh -m simulation.isaaclab.stair_ppo_frozen_inputs --output "$run/recovery-roadmap/ppo" --include-repeat
```

The continuation command runs the study collector against the staged optimizer-only checkout and reads all physics, controller, reward and PPO modules there. The output directory must be new. Use the child of the preceding update as the next parent with its exact hash.

```bash
stage=/workspace/g1-optimizer-recovery-273
study=/workspace/g1-stair-recovery
arm=/workspace/runs/isaac-g1-official-stair-ft-v1/recovery-roadmap/ppo
cd "$stage"
env G1_STAIR_SAFE_FINISH=1 G1_STAIR_COMMAND_PROTOCOL=operator-clock-v1 G1_STAIR_LANE_LAYOUT=legacy \
  /isaac-sim/python.sh -u -c 'import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); runpy.run_path(sys.argv.pop(1),run_name="__main__")' \
  "$stage" "$study/simulation/isaaclab/stair_entry_fixed_control.py" \
  --continue-adaptive --checkpoint "$arm/adaptive-273.pt" --sha256 946fca25faa40125d82fc36c467bc9c649bfd1580f4a7273d27df6195f7fe318 \
  --update 273 --output "$arm/independent-continuation-274" --headless --enable_cameras --device cuda:0
```

## Verified optimizer-only deployment candidate

The isolated worktree `/workspace/g1-optimizer-recovery-273` starts from the live source revision `7abfaeff4d9a11aabf83fc570511c126ad1e5e0c`. The published patch reproduces its staged tree. It covers the optimizer, its training and restore call sites, the official first-update verifier and optimizer tests. The bootstrap still writes the historically verifiable empty Adam state at PPO 0. The adaptive phase splits the actual optimizer groups before fitting the first rollout and records their rates in the manifest and activation journal. Applying this patch to the original revision and replaying 272→273 reproduced the experimental adaptive child file byte for byte. A restore from that adaptive child retained all 23 Adam parameter states, their step tensors and stored moments exactly, as well as the two learning rates. [Restore evidence](actual-checkpoint-restore.json)

The exact file and tree hashes are in [optimizer-only-source.json](optimizer-only-source.json). The [deployment patch](optimizer-only.patch) passed a dry run on the live source checkout.

The read-only deployment preflight checks patch and source identity. Its optional `--verify-latest-parent` mode also checks the running PID and output, the complete durable checkpoint, and the private remote backup hash and size. It prints the two CLI arguments and exact parent hash for a supervised handover. The live trainer, health monitor and backup supervisor keep using `/workspace/g1-official-finetune`.

A selected production handover waits for the existing resume workflow to seal the current rollout, any scheduled evaluations and the private remote parent. Preserve intentionally stopped or completed sessions. At a guarded handover the owner rechecks the same trainer PID/start ticks, session, newest rolling sequence, hash and completed evaluation receipts, then deploys only the verified patch in the live source checkout. The first resume appends `--adaptive-official-ppo --optimizer-parent-sha256 <verified-parent-sha256>`. Subsequent resumes recover the groups, rates, warm-up counter and Adam moments from the saved checkpoint. Before accepting promotion, verify the first new progress row, actual KL, both learning rates, child checkpoint and private remote readback. Production activation remains a separate supervised decision.
