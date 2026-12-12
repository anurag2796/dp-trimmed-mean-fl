# Pre-registration: confirmatory repeat of adaptive clip-respecting attack vs differential privacy (C17)

**Status:** Registered 2026-11-20, committed with the configurations and scripts before any run.
**Date:** 2026-11-20.

This note, the 3 configurations `benchmarks/configs/c17_pgd_frac0.2_n80_eps1.json`,
`benchmarks/configs/c17_pgd_frac0.3_n80_eps1.json`, and `benchmarks/configs/c17_pgd_frac0.2_n80_eps4.json`, the
configuration generator `benchmarks/make_c17_configs.py`, and the analysis script `benchmarks/analyze_c17.py` are
prepared prior to any run of study C17. Evaluation records will be placed in
`results/capstone/2026-11-20-c17-adaptive-attack-repeat/`.

## Why

Study C16 evaluated the adaptive clip-respecting attack (`owned_pgd`) at cohort size N = 80, clip norm C = 0.4 across
three configurations with 40 seeds (960 runs). The primary contrast D = Q11_att − Q10_att resulted in:
- 20 % attackers, ε = 1.0: D = −2.01 [−3.97, −0.05], raw p = 0.044, p_Holm = 0.062 (nominally costs, unresolved after Holm).
- 30 % attackers, ε = 1.0: D = +2.90 [+0.47, +5.33], raw p = 0.021, p_Holm = 0.062 (nominally pays, unresolved after Holm).
- 20 % attackers, ε = 4.0: D = +3.48 [+0.48, +6.47], raw p = 0.024, p_Holm = 0.062 (nominally pays, unresolved after Holm).

All three Holm-adjusted p-values were 0.062, leaving all three configurations short of the confirmatory significance
threshold (p_Holm < 0.05). Study C17 is the registered confirmatory repeat with 80 fresh seeds per configuration (1,920 runs),
doubling the statistical power to resolve these three contrasts, just as study C10 served as the registered confirmatory
repeat for the earlier sign-flip and CIFAR-10 studies.

## Data (no harness change)

The simulation harness `benchmarks/run_c3_signflip.py` is used unchanged (sha256
`a515c65c0a1765757e5fa71ab3f06002614553ae8b2cab8e355fa6d33dc9f8c5`). Attacks are applied before server-side clipping.
The configurations are byte-for-byte identical to C16's configurations except for name, seeds, and reps.
The dataset is Kermany pneumonia classification using precomputed frozen ResNet-18 features:
- Features path: `features/kermany_resnet18.pt` (sha256 `31ff0447…`, verified against C4/C6/C15/C16).
- Class balancing: balanced per run, 2,682 training images and 468 test images.
- Model: Linear classification head on frozen features (512 inputs, 2 classes).

## Design (fixed)

- **Setting:** Cohort size N = 80, trim ratio β = 0.2 (k = 16 trimmed per dimension), T = 8 rounds, 5 local epochs,
  client learning rate 0.5, IID partitioning, replace-one adjacency, delta δ = 1e-5, server clip norm C = 0.4.
- **Attack:** `{"type": "owned_pgd", "fraction": f, "params": {"steps": 20, "restarts": 3, "step_ratio": 0.25}}`.
- **Configurations (3):**
  1. `c17_pgd_frac0.2_n80_eps1`: Primary setting (f = 0.2, 16 attackers; ε = 1.0).
  2. `c17_pgd_frac0.3_n80_eps1`: Attackers exceed trimming quota (f = 0.3, 24 attackers > k = 16; ε = 1.0).
  3. `c17_pgd_frac0.2_n80_eps4`: Weaker privacy regime (f = 0.2, 16 attackers; ε = 4.0).
  Byte-for-byte identical to the corresponding C16 configurations in every field except name, seeds, and reps.
- **Replications and seeds:**
  - 3 configurations, 80 seeds each, 8 runs per seed (4 cells × 2 attack conditions), totaling 1,920 runs.
  - Common random numbers across all 3 configurations:
    - `seed_base` = 250000 (seeds 250000–250079).
    - `attack_seed_base` = 251000 (seeds 251000–251079).
    - `noise_seed_base` = 252000 (seeds 252000–252079).
  - Strictly disjoint from every prior study in the repository (highest previously used seed: 242039 from C16).

## Primary outcomes and decision rules (fixed)

One family of hypothesis tests, with Holm step-down adjustment applied across the 3 configurations. Paired by seed over
80 seeds, evaluated with two-sided 95% Student-t confidence intervals:

- **Contrast:** D = Q11_att − Q10_att per configuration.
- **Decision rule:**
  - "trimming pays" if p_Holm < 0.05 and sample mean > 0.
  - "trimming costs" if p_Holm < 0.05 and sample mean < 0.
  - "unresolved" otherwise.
- Nominal 95% Student-t confidence intervals and unadjusted labels are reported alongside.
- **The C17 data alone decide the labels** (C16 is not pooled into the registered test).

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
6. **Descriptive pooled C16 + C17 estimate:**
   - A pooled C16 + C17 estimate per configuration (120 seeds: 40 from C16 + 80 from C17; disjoint seeds) with its 95% Student-t CI.
   - Descriptive only: clearly labelled as not a registered test.

## Predictions, stated so they can fail

1. **D at 20 %, eps 1 does NOT resolve as paying:**
   - Predicted outcome: For `c17_pgd_frac0.2_n80_eps1`, the Holm-adjusted outcome does not label as "trimming pays"
     (i.e., resolves as "trimming costs" or "unresolved").
   - *Reason:* Under central DP with replace-one adjacency, trimming has a sensitivity penalty of 1.667× compared to plain mean.
     In C16, clean cost (−5.2 pp) exceeded damage avoided (+3.2 pp), yielding D = −2.01 pp.
2. **D at 20 %, eps 4 resolves as "trimming pays" (C16's estimate +3.48):**
   - Predicted outcome: For `c17_pgd_frac0.2_n80_eps4`, the Holm-adjusted outcome resolves as "trimming pays"
     (sample mean > 0 and p_Holm < 0.05).
   - *Reason:* With weaker privacy (ε = 4.0), DP noise is reduced ~3.8×, dropping the clean cost of trimming to under 1 point
     while trimming blunts the coalition attack, confirming C16's nominal gain (+3.48 [+0.48, +6.47]).
3. **At 30 %, eps 1 no directional prediction:**
   - Reported exactly as labelled after Holm adjustment.
   - *Reason:* C16 showed both private models near chance (54.6 % vs 57.5 %), and non-private models near chance (50.1 % vs 50.6 %),
     so a difference there may reflect noise between collapsed models rather than a robust benefit.

## Decision text to register

- If (2) resolves as paying, the paper reports that against this adaptive attack trimming pays at N = 80 with ε = 4.
- If any ε = 1 configuration resolves as paying, the paper's statement "at ε = 1 no registered test resolves a gain"
  must be withdrawn and replaced.

## Known limits

- **As C16:** single task (Kermany pneumonia, N = 80); heuristic attack search budget (20 steps, 3 restarts, step ratio 0.25);
  mean surrogate objective forecasting from previous round release delta (not trim-aware or noise-aware);
  attacker knowledge limited to coalition-owned data and public history; fixed hyperparameters without per-attack tuning.
- **Repeat scope:** C17 confirms C16's settings only.
- **Low utility regime:** The 30 % attacker comparison is between near-chance models.

## Pre-run checks

- Configuration generators verified deterministic and idempotent.
- Field-by-field equality against C16 verified for all invariant fields.
- Complete suite of unit tests passing in `tests/test_c17.py`, `tests/test_c16.py`, and `tests/test_c15.py`.
- **Smoke runs:** No smoke runs are needed: the configurations are C16's, already run.

## Estimated time

- Total runs: 3 configurations × 80 seeds × 8 runs/seed = 1,920 runs.
- Total runtime: about 45 minutes serially (~1.4 s per run), about 15–20 minutes with the three configurations in parallel.

## Seed-range check result

Scanning `benchmarks/configs/*.json` reveals a maximum previously used seed of 242039 (from C16).
Study C17 allocates:
- Model and partition stream: 250000–250079 (`seed_base` = 250000).
- Attack stream: 251000–251079 (`attack_seed_base` = 251000).
- Noise stream: 252000–252079 (`noise_seed_base` = 252000).
All C17 seed ranges are strictly disjoint from all previous studies in the repository (250000 > 242039).
