# Pre-registration: robustness under DP at larger cohort sizes across all five attacks (C19)

**Status:** Registered 2026-11-20, committed with the configurations and scripts before any run.

**Review note:** the automated design review and mutation-test rounds for this package did not run (tool quota exhausted). Checks done by the lead before registration: every configuration diffed field by field against its template; seed ranges checked for overlap; the package's tests pass; the primary contrast will be recomputed independently from the raw records after the run.
**Date:** 2026-11-20.

This note, the 15 configurations `benchmarks/configs/c19_{ipm,signflip,alie,minmax,fangtrim}_n{160,320,640}_eps1.json`,
the configuration generator `benchmarks/make_c19_configs.py`, and the analysis script `benchmarks/analyze_c19.py` are
prepared prior to any run of study C19. Evaluation records will be placed in
`results/capstone/2026-11-20-c19-all-attacks-large-n/`.

## Why

Every attack except IPM was registered at cohort size N = 80 only. At $\varepsilon = 1.0$, the paper claims that no
registered test resolves a gain for trimming under differential privacy. Under central DP with replace-one adjacency,
coordinate-wise trimmed mean ($\beta = 0.2$) has a sensitivity penalty of $N / (N - 2k) = 1 / (1 - 2\beta) = 1.67\times$
compared to plain mean. However, because coordinate noise scales inversely with cohort size ($1/N$), the absolute noise
penalty that trimming pays shrinks with N. Therefore, the paper's claim must be rigorously tested at larger cohort sizes
($N \in \{160, 320, 640\}$) for every attack the paper uses.

## Data (no harness change)

The simulation harness `benchmarks/run_c3_signflip.py` is used unchanged (sha256
`a515c65c0a1765757e5fa71ab3f06002614553ae8b2cab8e355fa6d33dc9f8c5`). Attacks are applied before server-side clipping.
The configurations are byte-for-byte identical to their committed templates except for name, federation.num_clients,
seeds, reps, and for ALIE the z parameter.

The dataset is Kermany pneumonia classification using precomputed frozen ResNet-18 features:
- Features path: `features/kermany_resnet18.pt` (sha256 `31ff0447…`, verified against C4/C6/C15/C16/C17).
- Class balancing: balanced per run, 2,682 training images and 468 test images.
- Model: Linear classification head on frozen features (512 inputs, 2 classes).
- Split design: Fixed volume of 2,682 training images divided equally among N clients: 16.8 images per client at N = 160,
  8.4 at N = 320, and 4.2 at N = 640.

## Design (fixed)

- **Setting:** Cohort sizes N in {160, 320, 640}, trim ratio $\beta = 0.2$ ($k = 32, 64, 128$ trimmed per dimension),
  T = 8 rounds, 5 local epochs, client learning rate 0.5, IID partitioning, replace-one adjacency, delta $\delta = 1\times 10^{-5}$,
  server clip norm $C = 0.4$, privacy level $\varepsilon = 1.0$.
- **Attacks (5), with exact committed template settings:**
  1. **IPM scale 4:** `benchmarks/configs/c4_ipm_n80_eps1.json` (`{"type": "ipm", "fraction": 0.2, "scale": 4.0}`).
  2. **sign_flip_scale -4:** `benchmarks/configs/c10_signflip_repeat_n80_eps1.json` (`{"type": "sign_flip_scale", "fraction": 0.2, "scale": -4.0}`).
  3. **ALIE:** `benchmarks/configs/c5_alie_n80_eps1.json` (`{"type": "alie", "fraction": 0.2, "params": {"z": z}}`), with $z$
     recomputed per N via the Baruch et al. (2019) rule:
     $s = \lfloor N/2 + 1 \rfloor - f$ (where $f = 0.2 N$), $z = \Phi^{-1}((N - s)/N)$ rounded to 4 decimals:
     - N = 80, f = 16: s = 25, z = 0.4888 (reproduces C5 template exactly).
     - N = 160, f = 32: s = 49, z = 0.5065.
     - N = 320, f = 64: s = 97, z = 0.5154.
     - N = 640, f = 128: s = 193, z = 0.5199.
  4. **Min-Max perturbation "std":** `benchmarks/configs/c5_minmax_n80_eps1.json` (`{"type": "min_max", "fraction": 0.2, "params": {"perturbation": "std"}}`).
  5. **Fang b = 2:** `benchmarks/configs/c5_fangtrim_n80_eps1.json` (`{"type": "fang_trim", "fraction": 0.2, "params": {"b": 2.0}}`).
- **Configurations (15):** `c19_<attack>_n<N>_eps1` with attack in {ipm, signflip, alie, minmax, fangtrim} and N in {160, 320, 640}.
- **Replications and seeds:**
  - 15 configurations, 40 seeds each, 8 runs per seed (4 cells × 2 attack conditions), totaling 4,800 runs.
  - Common random numbers across all 15 configurations:
    - `seed_base` = 270000 (seeds 270000–270039).
    - `attack_seed_base` = 271000 (seeds 271000–271039).
    - `noise_seed_base` = 272000 (seeds 272000–272039).
  - All 15 configurations share the same seeds (assert overlap only across configurations).
  - Strictly disjoint from every prior study in the repository (highest previously allocated seed: 262079 from C18; 270000 > 262079).

## Primary outcomes and decision rules (fixed)

One family of hypothesis tests, with Holm step-down adjustment applied across **ALL 15 configurations**. Paired by seed over
40 seeds, evaluated with two-sided 95% Student-t confidence intervals:

- **Contrast:** D = Q11_att − Q10_att per configuration.
- **Decision rule:**
  - "trimming pays" if p_Holm < 0.05 and sample mean > 0.
  - "trimming costs" if p_Holm < 0.05 and sample mean < 0.
  - "unresolved" otherwise.
- Nominal 95% Student-t confidence intervals and unadjusted labels are reported alongside.
- Per-attack Holm (3) labels across each attack's three cohort sizes (N = 160, 320, 640) are reported as secondary.

## Secondary outcomes (fixed; nominal 95% CIs)

1. **Per-attack OLS trend with HC3 SEs:**
   For each attack, fit an ordinary least squares regression over all 120 per-seed values of D across N in {160, 320, 640}:
   $$D = b_0 + b_1 \cdot \log_2(N / 160) + \text{error}$$
   with HC3 heteroskedasticity-robust standard errors. Slope $b_1$ represents the change in D per doubling of cohort size N.
   Verdict: "positive" if the two-sided 95% CI of $b_1$ is strictly above 0, "negative" if strictly below 0, and "unresolved" otherwise.
2. **Non-private robustness benefit:** B = Q01_att − Q00_att per configuration ("trimming helps" / "trimming hurts" / "unresolved").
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
7. **Descriptive context rows (N = 80):**
   The N = 80 estimates from C4 (IPM repeat), C10 (sign-flip), C5 (ALIE, Min-Max, Fang) read from their committed
   records/summaries as context rows (different seeds; not tests).

## Predictions, stated so they can fail

1. **No configuration resolves as "trimming pays" after Holm across 15:**
   - Predicted outcome: For all 15 configurations, `holm_label != "trimming pays"` (i.e., resolves as "trimming costs" or "unresolved").
   - *Reason:* Under central DP with replace-one adjacency, trimming pays a 1.67× sensitivity inflation. Across all prior registered
     tests at $\varepsilon = 1.0$ (N = 80), the clean cost of trimming exceeded or cancelled the damage avoided. While trimming noise shrinks
     with N, the split design keeps per-client sample size small and attacker fraction constant at 20 %, so trimming is predicted not to
     achieve a statistically resolved net positive contrast after family-wise error rate control across 15 tests.
2. **IPM's trend slope is positive (C4 found +0.47 per doubling of N):**
   - Predicted outcome: For IPM, the OLS trend slope $b_1$ resolves strictly positive ($b_1 > 0$ and its two-sided 95% HC3 CI lies above 0).
   - *Reason:* Trimming's excess noise over plain mean falls as $O(1/N)$, while IPM pushes updates outside the coordinate distribution where
     trimming successfully cuts it. In study C4, the trend slope with N was estimated as $b_2 = +0.4734$ ($\text{SE}_{\text{HC3}} = 0.1614$, $p = 0.0035$).
3. **No directional prediction for other trends:**
   - Reported exactly as fitted.
   - *Reason:* Stealthy attacks (ALIE, Min-Max, Fang) were designed specifically to stay within the honest spread, where coordinate trimming
     cuts little; their scaling with N under split sample volume may differ qualitatively from IPM.

## Decision text to register

If any configuration resolves as paying after Holm across 15, the paper's statement "at $\varepsilon = 1$ no registered test
resolves a gain" is withdrawn and replaced by an attack- and N-qualified statement; otherwise it stands for these five attacks up to N = 640.

## Known limits

- **One task:** Kermany pneumonia classification using frozen ResNet-18 features.
- **Split design:** Fixed total pool of 2,682 images divided among N clients (images per client: 16.8 at N = 160, 8.4 at N = 320, 4.2 at N = 640);
  attacker count ($0.2 N$) and trimming quota ($0.2 N$) scale proportionally with N.
- **Power:** 40 seeds per configuration (C18 uses 80 seeds), so small effects may stay unresolved after Holm control across 15 tests.
- **Privacy regime:** Tested at $\varepsilon = 1.0$ only.
- **No per-attack tuning:** Attack parameters are fixed at their standard literature or committed template values without per-N tuning.

## Pre-run checks

- Configuration generators verified deterministic and idempotent.
- Field-by-field equality against committed templates verified for all invariant fields.
- Unit tests in `tests/test_c19.py` passing:
  - Config invariance field-by-field.
  - ALIE z values verified (0.4888 at N = 80, 0.5065 at N = 160, 0.5154 at N = 320, 0.5199 at N = 640).
  - Outcome calculations matching independent closed-form derivations.
  - Family-wise Holm adjustment across exactly 15 tests.
  - HC3 robust standard error calculations matching closed-form expressions.
  - Prediction evaluation and decision text logic.
- **Smoke runs:** To be done by the lead.

## Estimated time

- Total runs: 15 configurations × 40 seeds × 8 runs/seed = 4,800 runs.
- Estimated execution speed: about 2.5 s / 4.5 s / 8.6 s per run at N = 160 / 320 / 640 (8.6 s measured with owned_pgd at N = 640).
- Total runtime: about 7 hours serially, about 2–3 hours with five configurations running in parallel.

## Seed-range check result

Scanning `benchmarks/configs/*.json` reveals a maximum previously allocated seed of 262079 (from C18).
Study C19 allocates:
- Model and partition stream: 270000–270039 (`seed_base` = 270000).
- Attack stream: 271000–271039 (`attack_seed_base` = 271000).
- Noise stream: 272000–272039 (`noise_seed_base` = 272000).
All 15 C19 configurations share these common random numbers. All seed ranges are strictly disjoint from all previous studies in the repository (270000 > 262079).
