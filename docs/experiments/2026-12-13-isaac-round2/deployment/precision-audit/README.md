# PPO 326 recovery on 75 Isaac lanes

Two native runs of the previous principal code stopped before physics on the same seeded PPO 326 reset. The commanded root position matched the PhysX root readback. Across the rotated pelvis, waist, and torso chain, float32 translation near the 512 m grid boundary left lane 64's torso 93.669 µm away from the requested lateral start. The existing 50 µm position tolerance caught this discrepancy. [Native failures](native-325-failures.json) · [Transform measurements](transforms-artifact.json)

The first candidate repaired rollout 326 and still failed three of 140 development draws. The deployed code verifies the measured waist geometry against a near-origin reference, checks the joint configuration and root readback, and adjusts only the lateral root position of affected rows. It verifies the full observed state of every unaffected row and rechecks the original pose tolerances. The corrected source passed all 140 development and 128 preregistered prospective draws. Across 20,100 lane resets, the largest independent lateral error was 49.822 µm. All previously in-tolerance poses matched in the 4,650 baseline and 10,500 first-candidate rows that could be compared. [Rejected candidate](candidate-summary.json) · [Prospective panel](registered-prospective-reset.json) · [Accepted panel and hashes](accepted-sweep.json)

The production run used the signed checkout `af47cdc18b931e3e6323bf778981033d66020001` and the verified PPO 325 file. In real collection, the reset for lane 64 matched the isolated probe and left 2.116 µm of lateral error. PPO 326 collected 11,193 transitions and took 20 Adam steps. The actor, encoder, critic and exploration scales all changed. One of the 75 stochastic training episodes finished safely. In the preceding fixed PPO 325 evaluation, 0/75 finished under locked nominal and 0/75 under V5. [Production readback and raw trajectory](../principal/reset-repair-325/accepted-326.json) · [Weight and Adam comparison](../principal/ppo-326-transition.json) · [Independent private Drive metadata](private-drive-get.json)

The original Round 1 learner resumed from its own verified PPO 325 file and saved PPO 326. The separate three-update ankle comparison finished at PPO 323. [Round 1 resumption](../round1-handoff/round1-325-restore.json) · [Round 1 weight comparison](../round1-handoff/ppo-326-transition.json) · [Bounded ankle run](../ankle/native-bounded-stop.json)

To reproduce the reset panel on the training host, use the same Isaac binary, GPU configuration and environment values below. Run from the immutable checkout above and use a new output directory. The sweep constructs the training grid and release configuration for each draw and verifies state before a physics step.

```sh
cd /workspace/g1-round2-verified-runtime
export PYTHONPATH="/workspace/g1-round2-verified-runtime:${PYTHONPATH:-}"
export G1_STAIR_SAFE_FINISH=1 G1_STAIR_MATERIAL_PHASE=1
export G1_STAIR_LANE_LAYOUT=legacy G1_STAIR_COMMAND_PROTOCOL=operator-clock-v1
export G1_STAIR_SLIP_ESTIMATOR=material-displacement-v2 G1_STAIR_CRITIC_CONTEXT=heading-v1
export G1_STAIR_DOMAIN_PROFILE=entry-pose-v1 G1_STAIR_SYMMETRY_PROFILE=mirror-v1
export G1_STAIR_STRAIGHT_EXPOSURE=balanced-half-v1 G1_STAIR_HEADING_PROFILE=straight-stair-heading-v2
/isaac-sim/python.sh /workspace/g1-round2-stair/docs/experiments/2026-12-13-isaac-round2/deployment/native_reset_sweep.py \
  /workspace/runs/reset-reproduction-326 af47cdc18b931e3e6323bf778981033d66020001 --future 128 --prospective
```
