# Operator timing and first-step control in Isaac

Frozen official-derived PPO 270, SHA-256 `6740de985b3c1943bb5f0c5892e24d9e42b68671c90bb32f2c36336044774385`. Every panel uses 75 physical lanes, seed 31001, random-command rollout 0, nominal release pose, legacy layout, the original loaded-slip estimator and the strict four-step/one-second bilateral finish. Runs use deterministic mean actions and zero optimizer steps. The archives include action commands, 500 Hz contacts, root and sole poses, and stereo exposures. Each JSON summary gives the receipt path and checksums and the outcomes of all 75 height, depth and direction combinations.

## What reproduced

* In the original evaluation, 3,115 of 3,160 low-toe holds selected a “swing” foot that already supported at least 10% of bodyweight. Both feet were loaded in 2,902 of these decisions. Ground truth loads were used only for this audit.
* Seven deadline lanes mostly held on the low-toe condition. One mostly held on localization loss. Counts of 277–394 and 388 are cumulative 20 ms decisions. Longest uninterrupted runs are recorded by lane in `observed-defects.json`.
* Downhill lane 31 reached the landing at 5.46 s. Its left foot passed the side boundary at 5.89 s (0.65042 m from the centerline, x 2.529 m on a landing ending at 2.95 m).
* The seeded external forward-speed budgets for the 25 continuous lanes integrated to 2.983–3.784 m before entry gating. Every budget was shorter than that lane’s finish distance (3.95–4.35 m from a nominal start). Actual velocity can differ from its command.

## Versioned experiment

The v4 command draws the same random speeds as v3 through 5.9 s and continues drawing 0.25–0.50 m/s through the episode. The time limits are 18 s for single flights and 30 s for the continuous course. Existing v3 and ordinary fixed-clock rollouts retain their previous schedules and time limits.

All lanes share two operator inspection points, 1.40 m and 3.75 m past the first camera-measured lip. Gravity, yaw rate and local sole kinematics estimate motion. Control slows within 0.25 m of the next point. The first waypoint requires a 2.5 s hold and three new exposures with a bounded descending tread before forward travel can resume. The second waypoint latches stop. These coordinates are fixed operator task parameters; no per-lane course geometry, terrain contacts or arrival callback enters the supervisor. The local link transforms are simulator equivalents of joint forward kinematics. Hardware odometry accuracy was not measured.

Entry tracks the first measured target through up to 600 ms of optical occlusion, checks live depth and posture, and can reassign a grounded leading foot when the other foot demonstrably lifts. Sustained blocking can request up to two short retreats, only with both soles still on the measured departure surface. Actual recovery requires the original lip to agree with the measured odometry. Continuing uncertainty produces an explicit failed episode after 1.5 s of blocking. Physical hard failures on the same tick retain priority. No physical collision, slide or incomplete descent is a safe completion.

The pilot used a timed intermediate hold. Its raw data also showed all four reacquisition attempts selecting a neighbouring lip of equal height, 24–30 cm from the tracked front. The final version checks lip identity before reacquiring and while seeking a new alignment. An attempted independent repeat exhausted Vulkan texture memory during camera startup. Its console log and request remain in `recovery-roadmap/command/v4-confirmed/physical-width-evaluations/command-p270-v4-rx26vku9`; that attempt contributes zero scored trials.

To reproduce the frozen panel, run `simulation.isaaclab.stair_entry_recovery_panel` with the checkpoint SHA above, `--mode random-speed-entry-v4`, `--seed 31001`, and an output JSON path under an isolated directory. Use `G1_STAIR_COMMAND_PROTOCOL=operator-clock-v1`, `G1_STAIR_SAFE_FINISH=1`, `G1_STAIR_LANE_LAYOUT=legacy` and the Isaac Python environment. To independently verify an existing raw panel, pass `--score /path/to/receipt.json --output /path/to/score.json`. Match outcome and contact rates by lane and keep same-rule simulator variability visible.

## Frozen measurements

| 75-lane physical panel | First contact reached | First collision / all trials | First stable support | Safe finishes | Deadlines | Explicit entry failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original v3 evaluation 270 | 48 | 24/75 | 17 | 1 | 8 | 0 |
| Fresh v3 comparison | 45 | 21/75 | 18 | 2 | 11 | 0 |
| V4 pilot, timed intermediate hold | 55 | 25/75 | 22 | 0 | 0 | 2 |
| V4 with lip-identity check and optically latched hold | 51 | 21/75 | 22 | 1 | 0 | 6 |

Fresh v3 and final v4 matched the actor input, depth history, applied raw action, command, physical reset state and scene geometry in all 75 lanes at the first decision. Among lanes actually reaching a stair the first collision rates were 21/45 and 21/51. Terminal side collisions rose from 36 to 39 and slip failures from 24 to 27. Hardware-limit failures went from 2 to 1. V4 recorded one incomplete descent. All safe finishes in these panels were downhill. The fixed control also changed 19 terminal reasons on a repeat of the original archive under v3, with 75 identical initial rigid states and 47 byte-identical initial depth histories.

| Route, 25 lanes each | First collision v3 → v4 | First stable v3 → v4 | Safe v3 → v4 |
| --- | ---: | ---: | ---: |
| Up | 10 → 11 | 4 → 5 | 0 → 0 |
| Down | 7 → 7 | 8 → 8 | 2 → 1 |
| Continuous | 4 → 3 | 6 → 9 | 0 → 0 |

For lane 31 the original v3 outcome was lateral exit. The fresh v3 ended in side collision. The final v4 gave a stop at 5.50 s, qualified all four descending supports and held bilaterally for one second. Lane 34 also held bilaterally for one second, but its three ordered supports failed the four-step criterion. All eight final-v4 transition authorizations had at least 40 ms of qualified contact on the designated foot. All four reverse commands produced actual backward motion of 5.66–8.01 cm. Every one of those lanes eventually aborted for unsuccessful reacquisition. Four final-v4 first steps reached stable support beyond the fresh v3 count, while safe completions fell from two to one. These results keep v4 experimental.
