# Pre-registration: adaptive clip-respecting attack vs differential privacy (C16)

**Status:** Registered 2026-11-20, committed with the configurations and scripts before any run.
**Date:** 2026-11-20.

This note, the 3 configurations `benchmarks/configs/c16_pgd_frac0.2_n80_eps1.json`,
`benchmarks/configs/c16_pgd_frac0.3_n80_eps1.json`, and `benchmarks/configs/c16_pgd_frac0.2_n80_eps4.json`, the
configuration generator `benchmarks/make_c16_configs.py`, and the analysis script `benchmarks/analyze_c16.py` are
prepared prior to any run of study C16. Evaluation records will be placed in
`results/capstone/2026-11-20-c16-adaptive-attack/`.

## Why

Study C15 demonstrated that server-side clipping (C = 0.4) neutralises large-norm attacks from the adversarial
robustness literature (such as IPM and sign-flip scaling), capping damage to the plain mean at under 1 percentage point,
whereas unclipped they drive plain averaging to chance (~50 %).

The obvious rejoinder is an attacker who respects the norm cap by design, but optimises the direction of its update
within the L2 ball of radius C. The framework provides such an attack: `"owned_pgd"`
(`framework/src/fedlearn/simulation/behaviors.py`, `owned_data_attack.py: ascent_upload`).

As specified in its implementation:
- The coalition shares a single upload vector and maximizes the loss on its own training data of a mean-update surrogate
  within an L2 ball of radius C (projected gradient ascent, steps 20, restarts 3, step_ratio 0.25).
- It forecasts round progress using the previous released delta, held fixed during search.
- It knows only coalition-owned examples and the public model and history; it does not know the honest updates.
- It is a heuristic, not a provably optimal attack, and it is not aware of trimming or differential privacy noise.

Lead's preliminary smoke run (2 seeds, outside the study, frac 0.2, eps 1, clip 0.4):
Q00 72.0 att / 81.9 clean, Q01 77.9 / 82.3, Q10 59.7 / 67.4, Q11 57.5 / 61.6 (far too few seeds for any comparison).
These two seeds only show that the attack runs and is not inert under clipping; they support no comparison. Study C16
is the registered 40-seed evaluation of whether trimming pays under central DP against this clip-respecting attack.

## Data (no harness change)

The simulation harness `benchmarks/run_c3_signflip.py` is used unchanged (sha256
`a515c65c0a1765757e5fa71ab3f06002614553ae8b2cab8e355fa6d33dc9f8c5`). Attacks are applied before server-side clipping.
The configuration template is `benchmarks/configs/c4_ipm_n80_eps1.json`.
The dataset is Kermany pneumonia classification using precomputed frozen ResNet-18 features:
- Features path: `features/kermany_resnet18.pt` (sha256 `31ff0447…`, verified against C4/C6/C15).
- Class balancing: balanced per run, 2,682 training images and 468 test images (as in C4, C6, C15).
- Model: Linear classification head on frozen features (512 inputs, 2 classes).

## Design (fixed)

- **Setting:** Cohort size N = 80, trim ratio β = 0.2 (k = 16 trimmed per dimension), T = 8 rounds, 5 local epochs,
  client learning rate 0.5, IID partitioning, replace-one adjacency, delta δ = 1e-5, server clip norm C = 0.4.
- **Attack:** `{"type": "owned_pgd", "fraction": f, "params": {"steps": 20, "restarts": 3, "step_ratio": 0.25}}`.
- **Configurations (3):**
  1. `c16_pgd_frac0.2_n80_eps1`: Primary setting (f = 0.2, 16 attackers; ε = 1.0).
  2. `c16_pgd_frac0.3_n80_eps1`: Attackers exceed trimming quota (f = 0.3, 24 attackers > k = 16; ε = 1.0).
  3. `c16_pgd_frac0.2_n80_eps4`: Weaker privacy regime (f = 0.2, 16 attackers; ε = 4.0).
- **Replications and seeds:**
  - 3 configurations, 40 seeds each, 8 runs per seed (4 cells × 2 attack conditions), totaling 960 runs.
  - Common random numbers across all 3 configurations:
    - `seed_base` = 240000 (seeds 240000–240039).
    - `attack_seed_base` = 241000 (seeds 241000–241039).
    - `noise_seed_base` = 242000 (seeds 242000–242039).
  - Strictly disjoint from every prior study in the repository (highest previously used seed: 236039 from C15 Arm D).

## Primary outcomes and decision rules (fixed)

One family of hypothesis tests, with Holm step-down adjustment applied across the 3 configurations. Paired by seed over
40 seeds, evaluated with two-sided 95% Student-t confidence intervals:

- **Contrast:** D = Q11_att − Q10_att per configuration.
- **Decision rule:**
  - "trimming pays" if p_Holm < 0.05 and sample mean > 0.
  - "trimming costs" if p_Holm < 0.05 and sample mean < 0.
  - "unresolved" otherwise.
- Nominal 95% Student-t confidence intervals and unadjusted labels are reported alongside.

## Secondary outcomes (fixed; nominal 95% CIs)

1. **Non-private robustness benefit:** B = Q01_att − Q00_att per configuration ("trimming helps" / "trimming hurts" /
   "unresolved").
2. **Attack damage on each cell (clean − attacked):**
   - Q00 (plain mean, non-private): Q00_clean − Q00_att
   - Q01 (trimmed mean, non-private): Q01_clean − Q01_att
   - Q10 (plain mean, central DP): Q10_clean − Q10_att
   - Q11 (trimmed mean, central DP): Q11_clean − Q11_att
3. **Attack damage avoided under DP:** (Q10_clean − Q10_att) − (Q11_clean − Q11_att).
4. **Clean cost of trimming:**
   - Under DP: Q11_clean − Q10_clean
   - Non-private: Q01_clean − Q00_clean
5. **Accuracy levels:** cell means and 95% CIs for all 8 conditions (clean and attacked across Q00, Q01, Q10, Q11).
6. **Descriptive cross-study comparison with C15 Arm D:**
   - Descriptive comparison of Q00 attack damage between `c16_pgd_frac0.2_n80_eps1` (owned_pgd) and C15 Arm D clipped
     attacks (IPM ×4: ~0.29 pp, IPM ×10: ~0.30 pp, sign-flip ×10: ~0.73 pp).
   - Descriptive only (unpaired seeds, 240000 vs 234000); not a statistical hypothesis test.

## Predictions, stated so they can fail

1. **owned_pgd damages the clipped non-private plain mean:**
   - Predicted outcome: Q00_clean − Q00_att resolves > 0 at frac 0.2, eps 1 (nominal 95% CI lower bound > 0).
   - *Reason:* By performing projected gradient ascent on coalition data within the norm cap C = 0.4, the attack directs
     its perturbation to corrupt features predictive of the labels, inflicting damage where the norm-capped
     attacks of C15 did little.
2. **The non-private benefit B resolves > 0 at both fractions (eps 1 configs):**
   - Predicted outcome: Nominal 95% CI lower bound for B = Q01_att − Q00_att is strictly > 0 for both
     `c16_pgd_frac0.2_n80_eps1` and `c16_pgd_frac0.3_n80_eps1`.
   - *Reason:* Coordinate-wise trimming filters out extreme coordinate perturbations. Even at frac 0.3 (where 24
     attackers exceed k = 16), partial trimming blunts the coalition's shared ascent upload.
3. **D at frac 0.2, eps 1 does NOT resolve as paying after Holm:**
   - Predicted outcome: For `c16_pgd_frac0.2_n80_eps1`, the Holm-adjusted outcome does not label as "trimming pays"
     (i.e., resolves as "trimming costs" or "unresolved").
   - *Reason:* Under central DP with replace-one adjacency, trimmed mean has a sensitivity penalty of 1 / (1 − 2β) = 1.667×
     compared to plain mean. At N = 80, ε = 1, this extra noise outweighed the attack damage avoided in every earlier registered study.
4. **No directional prediction for frac 0.3 eps 1 or frac 0.2 eps 4:**
   - Reported exactly as labelled after Holm adjustment.
   - At frac 0.3, the coalition exceeds the trimming threshold k = 16; at eps 4 the accountant's noise multiplier is 3.67 instead of 13.86 (about 3.8× less noise), testing
     whether reduced privacy noise allows trimming to become beneficial.

## Known limits

- **Single task and scale:** Evaluates Kermany pneumonia classification at cohort size N = 80 only.
- **Heuristic search budget:** 20 ascent steps, 3 random restarts, step ratio 0.25; it is a heuristic search, not an
  optimal attack or theoretical upper bound on damage.
- **Surrogate objective:** The attack optimizes against an unweighted mean surrogate, forecasting honest contribution
  using the previous round's released delta; it is not aware of trimming or noise addition.
- **Information boundary:** Attacker knowledge is strictly limited to coalition-owned data and public history; honest
  updates and honest data are not known to the attacker.
- **Fixed hyperparameters:** Local epochs (5), learning rate (0.5), rounds (8), and clipping threshold (0.4) are fixed
  without per-attack tuning.
- **Scope:** In the ε = 1 setting, findings characterize this specific clip-respecting attack, not every possible
  clip-respecting attack.

## Pre-run checks

- Configuration generators verified deterministic and idempotent.
- Field-by-field equality against `c4_ipm_n80_eps1.json` verified for all invariant fields.
- Complete suite of unit tests passing in `tests/test_c16.py`, `tests/test_c15.py`, and `tests/test_c14.py`.
- **Smoke runs (2026-11-20, scratch directory, not part of the study):** copies of the configuration with reps 2 and
  seed base outside the study's range; all exit 0, 16 runs each, no non-finite value. Mean final test accuracy (%),
  attacked / clean, 2 seeds (far too few for any comparison; recorded only to show the configurations run and the
  regimes behave as described):
  | Configuration | Q00 | Q01 | Q10 | Q11 |
  |---|---|---|---|---|
  | frac 0.2, eps 1, clip 0.4 (owned_pgd) | 72.0 / 81.9 | 77.9 / 82.3 | 59.7 / 67.4 | 57.5 / 61.6 |

## Estimated time

The smoke run took 22.9 s for 16 runs (about 1.4 s per run, serially):
- Total runs: 3 configurations × 40 seeds × 8 runs/seed = 960 runs.
- Total runtime: about 23 minutes serially, about 8–10 minutes with the three configurations in parallel.

## Seed-range check result

Scanning `benchmarks/configs/*.json` reveals a maximum previously used seed of 236039 (from C15 Arm D).
Study C16 allocates:
- Model and partition stream: 240000–240039 (`seed_base` = 240000).
- Attack stream: 241000–241039 (`attack_seed_base` = 241000).
- Noise stream: 242000–242039 (`noise_seed_base` = 242000).
All C16 seed ranges are strictly disjoint from all previous studies in the repository (240000 > 236039).
