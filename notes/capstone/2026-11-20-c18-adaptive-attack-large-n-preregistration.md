# Pre-registration: adaptive clip-respecting attack at larger cohort sizes N = 160, 320, 640 (C18)

**Status:** Registered 2026-11-20, committed with the configurations and scripts before any run.

**Review note:** the automated design review and mutation-test rounds for this package did not run (tool quota exhausted). Checks done by the lead before registration: every configuration diffed field by field against its template; seed ranges checked for overlap; the package's tests pass; the primary contrast will be recomputed independently from the raw records after the run.
**Date:** 2026-11-20.

This note, the 3 configurations `benchmarks/configs/c18_pgd_frac0.2_n160_eps1.json`,
`benchmarks/configs/c18_pgd_frac0.2_n320_eps1.json`, and `benchmarks/configs/c18_pgd_frac0.2_n640_eps1.json`, the
configuration generator `benchmarks/make_c18_configs.py`, and the analysis script `benchmarks/analyze_c18.py` are
prepared prior to any run of study C18. Evaluation records will be placed in
`results/capstone/2026-11-20-c18-adaptive-attack-large-n/`.

## Why

Against the adaptive clip-respecting attack `owned_pgd`, study C17 (registered, 80 seeds, N = 80) found trimming pays
at ε = 4 (+6.21 [+4.54, +7.88]) but found no resolved gain at ε = 1 (+0.04 at 20 % attackers). Every prior
adaptive-attack study in this project evaluated cohort size N = 80 only.

Trimming's noise penalty shrinks with N: under central DP with replace-one adjacency, the coordinate sensitivity is
2C / (N − 2k). For fixed trim ratio β = 0.2 (where k = βN), the sensitivity penalty relative to plain mean
(sensitivity 2C / N) is N / (N − 2k) = 1 / (1 − 2β) = 1.667×, but the absolute noise standard deviation per coordinate
falls as 1 / N. Trimming's defensive protection against attack need not diminish with N. Therefore, at ε = 1 trimming
may start to pay at larger cohort sizes.

If trimming pays at any tested N with ε = 1, the paper's headline "at ε = 1 no registered test resolves a gain" fails
and must be revised. Study C18 directly tests this hypothesis by evaluating ε = 1 at N = 160, 320, and 640.

## Data (no harness change)

The simulation harness `benchmarks/run_c3_signflip.py` is used unchanged (sha256
`a515c65c0a1765757e5fa71ab3f06002614553ae8b2cab8e355fa6d33dc9f8c5`). Attacks are applied before server-side clipping.
The configurations are byte-for-byte identical to C16's primary template `benchmarks/configs/c16_pgd_frac0.2_n80_eps1.json`
except for `name`, `federation.num_clients`, seeds (`seed_base`, `attack_seed_base`, `noise_seed_base`), and `reps`.
The dataset is Kermany pneumonia classification using precomputed frozen ResNet-18 features:
- Features path: `features/kermany_resnet18.pt` (sha256 `31ff0447c90a68e59e1c1f5de8ef9d7d25bf7729320cc4f5fb4a9d4071d46dcd`, verified against C4/C6/C15/C16/C17).
- Class balancing: balanced per run, 2,682 training images and 468 test images.
- Model: Linear classification head on frozen features (512 inputs, 2 classes).

## Design (fixed)

- **Setting:** Trim ratio β = 0.2, T = 8 rounds, 5 local epochs, client learning rate 0.5, IID partitioning,
  replace-one adjacency, delta δ = 1e-5, server clip norm C = 0.4, epsilon ε = 1.0.
- **Attack:** `{"type": "owned_pgd", "fraction": 0.2, "params": {"steps": 20, "restarts": 3, "step_ratio": 0.25}}`.
- **Configurations (3):**
  1. `c18_pgd_frac0.2_n160_eps1`: N = 160 clients, 32 attackers, k = 32 trimmed.
  2. `c18_pgd_frac0.2_n320_eps1`: N = 320 clients, 64 attackers, k = 64 trimmed.
  3. `c18_pgd_frac0.2_n640_eps1`: N = 640 clients, 128 attackers, k = 128 trimmed.
  Byte-for-byte identical to the template `c16_pgd_frac0.2_n80_eps1.json` in every field except `name`,
  `federation.num_clients`, seeds, and `reps`.
- **Split design confound disclosure:** As in study C4, the 2,682 training images are divided among N clients.
  Clients hold approximately 16.8 images at N = 160, 8.4 images at N = 320, and 4.2 images at N = 640.
  Consequently, local sample sizes shrink as cohort size N grows, and the absolute number of attackers and trimmed
  clients scales proportionally with N (20 % attackers = 32, 64, 128 clients).
- **Replications and seeds:**
  - 3 configurations, 80 seeds each, 8 runs per seed (4 cells × 2 attack conditions), totaling 1,920 runs.
  - Common random numbers shared across all 3 configurations:
    - `seed_base` = 260000 (seeds 260000–260079 for model and partition stream).
    - `attack_seed_base` = 261000 (seeds 261000–261079 for attack stream).
    - `noise_seed_base` = 262000 (seeds 262000–262079 for noise stream).
  - Seed overlap check: verified strictly disjoint from every prior configuration in `benchmarks/configs/`
    (overlap is empty set, 0 overlapping seeds; highest prior seed was 252079 from C17).

## Primary outcomes and decision rules (fixed)

One family of hypothesis tests, with Holm step-down adjustment applied across the 3 configurations (N = 160, 320, 640).
Paired by seed over 80 seeds, evaluated with two-sided 95% Student-t confidence intervals:

- **Contrast:** D = Q11_att − Q10_att per configuration N.
- **Decision rule:**
  - "trimming pays" if p_Holm < 0.05 and sample mean > 0.
  - "trimming costs" if p_Holm < 0.05 and sample mean < 0.
  - "unresolved" otherwise.
- Nominal 95% Student-t confidence intervals and unadjusted labels are reported alongside.
- **The C18 data alone decide the labels** for these cohort sizes.

## Secondary outcomes (fixed; nominal 95% CIs)

1. **Registered trend:** Ordinary least squares (OLS) regression of per-seed D on log2(N / 160) pooled over the
   three configurations (240 observations when complete) with HC3 heteroskedasticity-robust standard errors:
   - Model: D = b0 + b1 · log2(N / 160) + error.
   - Evaluated for slope b1 estimate, HC3 standard error, nominal 95% Student-t confidence interval, and p-value.
2. **Non-private robustness benefit:** B = Q01_att − Q00_att per configuration ("trimming helps" / "trimming hurts" /
   "unresolved").
3. **Attack damage on each cell (clean − attacked):**
   - Q00 (plain mean, non-private): Q00_clean − Q00_att
   - Q01 (trimmed mean, non-private): Q01_clean − Q01_att
   - Q10 (plain mean, central DP): Q10_clean − Q10_att
   - Q11 (trimmed mean, central DP): Q11_clean − Q11_att
4. **Attack damage avoided under DP:** (Q10_clean − Q10_att) − (Q11_clean − Q11_att).
5. **Clean cost of trimming:**
   - Under DP: Q11_clean − Q10_clean
   - Non-private: Q01_clean − Q00_clean
6. **Accuracy levels:** cell means and 95% CIs for all 8 conditions (clean and attacked across Q00, Q01, Q10, Q11).
7. **Descriptive context only:** C17's N = 80, ε = 1, 20 % estimate (D = +0.04 [−1.50, +1.58], 80 seeds) shown next
   to C18's results for context (read from `results/capstone/2026-11-20-c17-adaptive-attack-repeat/analysis.json`).
   Different seeds; descriptive only, not a test.

## Predictions, stated so they can fail

1. **The trend slope of D in log2 N is positive:**
   - Predicted outcome: For the HC3 OLS regression of D on log2(N / 160), the slope b1 resolves strictly positive
     (nominal 95% confidence interval lies entirely above 0, b1_ci[0] > 0).
   - *Reason:* Trimming's DP coordinate noise falls as 1 / N (C17 measured a 5.5-point clean cost at N = 80; the
     noise std falls roughly as 1/N), while defensive coalition-capping remains effective across cohort sizes.
2. **No directional prediction for the three labels:**
   - Reported exactly as labelled after Holm adjustment across the 3 configurations.
   - *Reason:* While the noise penalty falls with N, images per client also fall under the split design (to ~4.2 images
     at N = 640), and the coalition size scales with N (128 attackers at N = 640), which may alter attack efficacy in ways
     not captured by the noise-scaling mechanism alone.

## Decision text to register

- If any N resolves as "trimming pays", the statement "at ε = 1 no registered test resolves a gain" is withdrawn
  and replaced by an N-qualified statement.
- If none does, the statement "at ε = 1 no registered test resolves a gain" stands for this attack up to N = 640.

## Known limits

- **Single task:** Kermany pneumonia classification with frozen ResNet-18 features and linear head.
- **Split design confound:** As N increases, images per client fall (from ~16.8 at N = 160 to ~4.2 at N = 640),
  while the absolute number of attackers and trimmed coordinates scales proportionally (32, 64, 128).
- **Heuristic attack search:** Fixed optimization budget (20 steps, 3 restarts, step ratio 0.25) against a mean surrogate
  forecasting from prior round release delta (not trim-aware or noise-aware), with knowledge limited to coalition-owned
  data and public model history.
- **Epsilon scope:** Evaluates ε = 1.0 only.
- **Fixed hyperparameters:** No per-cohort-size or per-attack learning rate tuning.

## Pre-run checks

- Configuration generators verified deterministic and idempotent.
- Field-by-field equality against C16 template verified for all invariant fields.
- Complete suite of unit tests passing in `tests/test_c18.py`, `tests/test_c17.py`, and `tests/test_c16.py`.
- **Lead's smoke run (2 seeds, outside the study, N = 640):**
  - Run facts: exit 0, 16 runs, no non-finite value, 4–5 images per client, 128 attackers, 137.6 s total runtime (~8.6 s per run).
  - Mean final accuracy (%), attacked / clean:
    - Q00 (plain mean, NP): 65.7 attacked / 78.7 clean
    - Q01 (trimmed mean, NP): 60.9 attacked / 78.7 clean
    - Q10 (plain mean, DP): 59.9 attacked / 79.6 clean
    - Q11 (trimmed mean, DP): 58.3 attacked / 81.0 clean
  - (Note: 2 seeds is far too few for statistical comparison; verified solely for execution integrity and feasibility).

## Estimated time

- Total runs: 3 configurations × 80 seeds × 8 runs/seed = 1,920 runs.
- At N = 640, smoke run runtime was ~8.6 s per run, giving about 92 minutes for 640 runs.
- Across the three configurations running in parallel, total wall-clock runtime is estimated at approximately 1.5–2 hours.

## Seed-range check result

Scanning `benchmarks/configs/*.json` shows a total of 6,880 previously allocated seeds across all prior studies,
with a maximum prior seed of 252079 (from study C17).
Study C18 allocates:
- Model and partition stream: 260000–260079 (`seed_base` = 260000).
- Attack stream: 261000–261079 (`attack_seed_base` = 261000).
- Noise stream: 262000–262079 (`noise_seed_base` = 262000).
All C18 seed ranges are strictly disjoint from all previous studies in the repository (0 overlapping seeds).
