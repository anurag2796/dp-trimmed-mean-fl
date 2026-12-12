# Pre-registration: unclipped attacks vs central DP clipping regime (C15)

**Status:** Registered 2026-11-20, committed with the configurations and scripts before any run.
**Date:** 2026-11-20.

This note, the 6 configurations `benchmarks/configs/c15{u,d}_{ipm4,ipm10,signflip10}_n80_eps1.json`, the configuration
generator `benchmarks/make_c15_configs.py`, and the analysis script `benchmarks/analyze_c15.py` are prepared and
committed prior to any run of study C15. Evaluation records will be placed in
`results/capstone/2026-11-20-c15-unclipped-attacks/`.

## Why

Every registered study in this paper (C1 through C14) clips all client updates to norm C (0.4 by default), private or
not. Under server-side clipping, no attacker update exceeds norm C, which keeps the attacks relatively mild: even in
study C6 with loose clipping C = 8 (near the honest update norm), the IPM attack costs the plain mean only ~3 percentage
points.

A reviewer can argue that trimming appeared ineffective in our experiments because the attacks were blunted by
server-side clipping, and that trimming would demonstrate substantial benefit against stronger attacks from the
adversarial robustness literature (such as large scaling, large sign-flip, or large-epsilon IPM attacks). However,
those literature attacks that wreck plain averaging require unbounded update norms. Central differential privacy
fundamentally forbids unbounded norms, because differential privacy requires clipping to bound the global sensitivity
and calibrate noise.

Study C15 directly measures both regimes on the same task:
1. **Arm U (unclipped, non-private regime):** Update norms are unconstrained (approximated by setting clip_norm = 1e6,
   where no update comes near the bound). This allows literature attacks to exert their full strength against plain
   averaging.
2. **Arm D (paper regime, clipped with DP):** Update norms are clipped to C = 0.4 and calibrated DP noise is added,
   evaluating both plain mean and trimmed mean under central DP.

## Data (no harness change)

The simulation harness `benchmarks/run_c3_signflip.py` is used unchanged (sha256 `a515c65c…`). Attacks are applied
before server-side clipping. The configuration template is `benchmarks/configs/c4_ipm_n80_eps1.json`.
The dataset is Kermany pneumonia classification using precomputed frozen ResNet-18 features:
- Features path: `features/kermany_resnet18.pt` (sha256 `31ff0447…`, verified against C4/C6).
- Class balancing: balanced per run, 2,682 training images and 468 test images (as in C4 and C6).
- Model: Linear classification head on frozen features (512 inputs, 2 classes).

## Design (fixed)

- **Setting:** Cohort size N = 80, 20 % attackers (16 Byzantine clients), trim ratio β = 0.2 (k = 16 trimmed per
  dimension), T = 8 rounds, 5 local epochs, client learning rate 0.5, IID partitioning, replace-one adjacency,
  privacy parameters ε = 1.0, δ = 1e-5.
- **Attacks (3):**
  1. `"ipm"` scale 4.0: The paper's default strength. With 16 of 80 attackers, the unclipped adversarial sum cancels
     the honest update sum exactly: 64·h − 16·(4·h) = 0.
  2. `"ipm"` scale 10.0: Reverses the honest mean: 64·h − 16·(10·h) = −96·h.
  3. `"sign_flip_scale"` scale -10.0: each attacker sends −10 times its own honest update.
- **Arm U (unclipped regime, no DP):**
  - Server `clip_norm` = 1,000,000.0 (no update comes near it; honest norms are about 8–10 at lr 0.5 per the C13 registration, and the attackers'
    updates are several times larger by design).
  - Only the NON-PRIVATE cells (Q00 plain mean, Q01 trimmed mean) are outcomes.
  - Private cells (Q10, Q11) receive Gaussian noise calibrated to C = 1e6 (noise std ~ 10^6); they are recorded by the
    harness but excluded from all analysis and decision rules by design.
  - Configurations: `c15u_ipm4_n80_eps1.json`, `c15u_ipm10_n80_eps1.json`, `c15u_signflip10_n80_eps1.json`.
- **Arm D (paper regime, clipped with DP):**
  - Server `clip_norm` = 0.4 with DP noise calibrated for ε = 1.0, δ = 1e-5.
  - Evaluates both non-private (Q00, Q01) and private (Q10, Q11) rules.
  - Configurations: `c15d_ipm4_n80_eps1.json`, `c15d_ipm10_n80_eps1.json`, `c15d_signflip10_n80_eps1.json`.
- **Replications and seeds:**
  - 6 configurations, 40 seeds each, 8 runs per seed (4 cells × 2 attack conditions), totaling 1,920 runs.
  - Common random numbers within each arm:
    - Arm U: `seed_base` = 230000, `attack_seed_base` = 231000, `noise_seed_base` = 232000.
    - Arm D: `seed_base` = 234000, `attack_seed_base` = 235000, `noise_seed_base` = 236000.
  - Strictly disjoint from every prior study in the repository (highest previously used seed: 225039).

## Primary outcomes and decision rules (fixed)

Two families of hypothesis tests, with Holm step-down adjustment applied strictly within each family across its 3
tests (and not across families). Paired by seed over 40 seeds, evaluated with two-sided 95% Student-t confidence
intervals:

1. **Family P-U (Arm U non-private robustness benefit):**
   - Contrast: B_U = Q01_att − Q00_att, evaluated per attack under unclipped conditions.
   - 3 tests: `ipm4`, `ipm10`, `signflip10`.
   - Label (project convention, as in C4): from the Holm-adjusted p-value and the sign of the mean: "trimming helps"
     if p_Holm < 0.05 and mean > 0, "trimming hurts" if p_Holm < 0.05 and mean < 0, otherwise "unresolved".
     Nominal 95 % CIs are reported alongside.
2. **Family P-D (Arm D net effect of trimming under DP):**
   - Contrast: D = Q11_att − Q10_att, evaluated per attack under the paper's DP clipping regime.
   - 3 tests: `ipm4`, `ipm10`, `signflip10`.
   - Label (same rule): "trimming pays" if p_Holm < 0.05 and mean > 0, "trimming costs" if p_Holm < 0.05 and
     mean < 0, otherwise "unresolved".

## Secondary outcomes (fixed; nominal 95% CIs)

1. **Attack damage on plain mean:** Q00_clean − Q00_att in Arm U and Arm D per attack.
2. **Attack damage on trimmed mean:** Q01_clean − Q01_att in Arm U and Arm D per attack.
3. **Accuracy levels:** Q00_att, Q01_att, Q00_clean, Q01_clean means and CIs in each arm.
4. **Clean cost of trimming:** Q01_clean − Q00_clean in Arm U and Arm D; in Arm D also DP clean cost
   Q11_clean − Q10_clean.
5. **Arm D private robustness quantities:**
   - B_D = Q01_att − Q00_att (clipped non-private benefit).
   - Attack damage to private rules: Q10_clean − Q10_att and Q11_clean − Q11_att.
   - Attack damage avoided under DP: (Q10_clean − Q10_att) − (Q11_clean − Q11_att).
   - Q10_att and Q11_att means and CIs.
6. **Descriptive cross-arm comparison of Q00_att:**
   - Difference in plain mean accuracy under attack between Arm D (clipped) and Arm U (unclipped):
     mean(Q00_att, Arm D) − mean(Q00_att, Arm U).
   - Descriptive only (unpaired seeds: 234000 vs 230000); measures the degree to which clipping alone caps adversarial
     damage.

## Predictions, stated so they can fail

1. **In Arm U the plain mean collapses under ipm-10 and sign-flip-10:**
   - Predicted outcome: Mean Q00_att below 60 % (chance level is 50 %).
   - *Reason:* Without clipping, 16 malicious updates scaled at 10× dominate the 64 honest updates and reverse the
     descent direction, corrupting the model.
2. **P-U resolves as "trimming helps" (B_U > 0 after Holm) for ipm-10 and sign-flip-10:**
   - Predicted outcome: Holm-adjusted label is "trimming helps" for both attacks in Arm U.
   - *Reason:* Coordinate-wise trimmed mean discards the top and bottom 20% of updates in each dimension (k = 16),
     filtering out the malicious updates and isolating the honest consensus.
3. **Under ipm-4 in Arm U the plain mean stays near its starting accuracy:**
   - Measurement: The simulation harness logs chance accuracy (50.0 %) and per-round accuracies from round 1 to 8,
     but does not evaluate an untrained round-0 model. Proximity to starting accuracy is measured against chance
     accuracy (50.0 %), tested as mean Q00_att within 10 percentage points of chance (i.e., in [40.0 %, 60.0 %]).
   - *Reason:* With 16 attackers scaled at 4.0 and 64 honest clients, 64·h − 16·(4·h) = 0. The unclipped adversarial
     updates exactly cancel the honest signal, leaving the aggregate update near zero and preventing model progress.
4. **P-D does NOT resolve as paying for any attack:**
   - Predicted outcome: None of the three attacks in Arm D resolves as "trimming pays" after Holm adjustment.
   - *Reason:* Under central DP clipping C = 0.4, the sensitivity ratio of trimmed mean requires 1.67× larger noise std
     than plain mean. At N = 80, ε = 1 this penalty exceeded the attack damage avoided in C4 and in every
     registered limits study (C6–C14); clipping also caps what any attacker can do in this arm.

## Known limits

- **Single task and scale:** Evaluates Kermany pneumonia classification at cohort size N = 80 only.
- **Omniscient attacker:** The IPM attacker is assumed to know the exact honest mean update.
- **Proxy for unclipped training:** `clip_norm = 1e6` serves as a practical proxy for unbounded updates. While honest
  and adversarial updates remain orders of magnitude below 1e6, it is mathematically a finite clip bound.
- **Arm U private cells are meaningless by construction:** Differential privacy requires bounding sensitivity by C.
  At C = 1e6, the noise scale is massive and private cells are uninformative; they are recorded by the harness for
  structural uniformity but ignored in analysis.
- **Fixed optimization hyperparameters:** Learning rate lr = 0.5 and rounds T = 8 are fixed without tuning on these
  seeds.

## Pre-run checks

- Configuration generators verified deterministic and idempotent.
- Field-by-field equality against `c4_ipm_n80_eps1.json` verified for all invariant fields.
- Complete suite of unit tests passing in `tests/test_c15.py`.
- **Smoke runs (2026-11-20, scratch directory, not part of the study):** copies of the C4 template with reps 2 and
  seed base 990000 (outside the study's range); all exit 0, 16 runs each, no non-finite value. Mean final test
  accuracy (%), attacked / clean, 2 seeds (far too few for any comparison; recorded only to show the configurations
  run and the regimes behave as described):
  | Configuration | Q00 | Q01 | Q10 | Q11 |
  |---|---|---|---|---|
  | clip 1e6, IPM ×4 | 47.2 / 81.0 | 76.1 / 76.8 | 48.3 / 48.3 | 48.3 / 48.3 |
  | clip 1e6, IPM ×10 | 50.0 / 81.0 | 75.0 / 76.8 | 48.3 / 48.3 | 48.3 / 48.3 |
  | clip 1e6, sign-flip ×10 | 50.0 / 81.0 | 76.4 / 76.8 | 48.3 / 48.3 | 48.3 / 48.3 |
  | clip 0.4, sign-flip ×10 | 82.2 / 81.9 | 82.4 / 82.3 | 62.1 / 67.4 | 60.9 / 61.6 |
  At clip 1e6 the private cells sit at a constant 48.3 % (noise sized for C = 1e6), as expected; they are not
  outcomes.

## Estimated time

Serial execution time is estimated at ~1.25 seconds per run (based on C14 smoke runs on the same machine):
- Total runs: 6 configurations × 40 seeds × 8 runs/seed = 1,920 runs.
- Total runtime: ~2,400 seconds (~40 minutes serially, or ~10–15 minutes with 3–4 parallel workers).

## Seed-range check result

Scanning `benchmarks/configs/*.json` reveals a maximum previously used seed of 225039 (from C14 phase B).
Study C15 allocates:
- Arm U: 230000–232039 (seeds 230000–230039, attack stream 231000–231039, noise stream 232000–232039).
- Arm D: 234000–236039 (seeds 234000–234039, attack stream 235000–235039, noise stream 236000–236039).
All C15 seed ranges are strictly disjoint from all previous studies and mutually disjoint between Arm U and Arm D.
