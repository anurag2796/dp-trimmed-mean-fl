# Pre-registration: does the ε = 1 conclusion survive an extended hyperparameter grid? (C14)

**Status:** Registered 2026-11-19, committed with the configurations and scripts before any phase-A run.
**Date:** 2026-11-19.

This note, the 9 phase-A configurations, and the scripts `benchmarks/make_c14_configs.py`, `benchmarks/select_c14.py`,
and `benchmarks/analyze_c14.py` are prepared prior to any run. Phase-A records will go to
`results/capstone/2026-11-19-c14a-tuning/n80_eps1/` and phase-B records to
`results/capstone/2026-11-19-c14b-eval/n80_eps1/`.

## Why
In study C13, tuning clip norm C ∈ {0.1, 0.2, 0.4, 0.8} × client learning rate lr ∈ {0.125, 0.5, 2.0} resulted in both
private rules (Q10 clipped mean and Q11 trimmed mean) selecting the corner point C = 0.8, lr = 0.125 under attack in
every setting. At the headline setting N = 80, ε = 1, the tuned difference was D = −2.04 [−2.92, −1.17] ("costs").
Because every attacked selection hit the boundary of C13's grid, the optimum might lie at C > 0.8 or lr < 0.125.

A reviewer can argue that C13 failed to bracket the optimum for either rule, leaving open whether the finding that
trimming provides no benefit at ε = 1 is an artifact of truncation by the hyperparameter boundary. This study (C14)
extends the grid outward from C13's selection at the headline setting (N = 80, ε = 1) to test whether bracketing the
optimum alters the conclusion.

## Data (no harness change)
The simulation harness `benchmarks/run_c3_signflip.py` is used unchanged (sha256 `a515c65c…`). The split structure is
identical to C13, using the features files documented in `results/capstone/2026-11-19-tuning-features/manifest.json`:
- **tune:** `features/kermany_resnet18_val200_tune.pt` (test arrays are 200 + 200 held-out
  validation images);
- **eval:** `features/kermany_resnet18_val200_eval.pt` (source test set, 468 images).

The training set is balanced per run to 1,141 + 1,141 = 2,282 images. The anchor point (C = 0.8, lr = 0.125) is
re-evaluated in phase B on fresh seeds as the within-study reference.

## Design (fixed)
- **Setting:** N = 80, ε = 1 only (name `n80_eps1`).
- **Fixed hyperparameters:** IPM attack, fraction 0.2, scale 4.0; trim ratio 0.2; T = 8 rounds; 5 local epochs;
  IID partitioning; replace-one adjacency; δ = 1e−5; balanced Kermany ResNet-18 features.
- **Grid:** C ∈ {0.8, 1.6, 3.2} × client lr ∈ {0.03125, 0.0625, 0.125} (9 points).
- **Anchor point:** (C = 0.8, lr = 0.125), C13's selection. The anchor plays the role that DEFAULT played in C13: it
  receives tie-break preference and is guaranteed evaluation in phase B.
- **Phase A, tuning** (configs `c14a_n80_eps1_C<tag>_lr<tag>.json`, written by `benchmarks/make_c14_configs.py`):
  - All 9 grid points, 20 seeds (reps = 20), role "tuning", on the tune file.
  - Common random numbers: seed base 220000, attack stream base 221000 (+1000), noise stream base 222000 (+2000).
  - 9 configurations, 1,440 runs.
- **Phase B, evaluation** (configs `c14b_*`, written by `benchmarks/select_c14.py --write-configs`):
  - Evaluates the union of selected points and the anchor (at most 5 configurations).
  - 40 fresh seeds (reps = 40), role "confirmatory", on the eval file.
  - Common random numbers: seed base 223000, attack stream base 224000 (+1000), noise stream base 225000 (+2000).
  - At most 5 configurations (at most 5 × 320 = 1,600 runs; at most 4 × 320 = 1,280 runs if the anchor is selected).
  - `selection.json` and phase-B configurations are committed before any phase-B run.

## Selection rule
Applied by `benchmarks/select_c14.py` identically to C13:
- For private rules Q10 (clipped mean) and Q11 (trimmed mean), under attacked (primary) and clean (secondary)
  conditions, select the (C, lr) point with the highest mean final validation accuracy over the 20 tuning seeds.
- Non-finite accuracy counts as 0.5 (chance).
- Exact ties go to the anchor (0.8, 0.125), then smaller C, then smaller lr.
- Selection stability is measured as the fraction of 1,000 bootstrap resamples of tuning seeds (RNG seed 7) that pick
  the same point.
- Boundary check: points with C ∈ {0.8, 3.2} or lr ∈ {0.03125, 0.125} are flagged as edge selections. Only (1.6, 0.0625)
  is an interior point.
- The grid is not extended again: an edge selection will be reported plainly as a study limitation.

## Primary outcome and decision rule (fixed)
**Primary contrast:** D_tuned14 = Q11_att(θ₁₁) − Q10_att(θ₁₀), evaluated on phase-B fresh seeds paired by seed.
- θ₁₁ and θ₁₀ are the points selected under attack for Q11 and Q10, respectively.
- Evaluated with a two-sided 95% Student-t confidence interval on 40 paired seeds (single test, no family adjustment).
- Labels follow the project convention:
  - "trimming pays" if CI lower bound > 0;
  - "trimming costs" if CI upper bound < 0;
  - "unresolved" if CI includes 0.

**Headline decision:**
- If D_tuned14 resolves as "trimming pays", the claim "at ε = 1 trimming does not resolve a benefit" **does not survive
  the extended grid**, and the paper and poster must say so.
- Otherwise, the claim **survives the extended grid**, reported as "costs" or "unresolved" exactly as labelled.

## Secondary outcomes (fixed; nominal 95% CIs)
1. **D_anchor:** D at the anchor point (C = 0.8, lr = 0.125) on phase-B seeds, serving as a fresh-seed replicate of
   C13's −2.04 result.
2. **Per-rule gain from extension:** Q10_att(θ₁₀) − Q10_att(anchor) and Q11_att(θ₁₁) − Q11_att(anchor), and the net
   extension effect (D_tuned14 − D_anchor), paired by seed.
3. **D_clean_selection:** D with each rule evaluated under attack at its clean-selected point,
   Q11_att(θ₁₁c) − Q10_att(θ₁₀c).
4. **Descriptive clean contrasts:** Clean D at the attacked selections, Q11_clean(θ₁₁) − Q10_clean(θ₁₀), and clean D at
   the anchor, Q11_clean(anchor) − Q10_clean(anchor).
5. **Selection geometry and stability:** Full validation grid means, per-rule stability across 1,000 bootstrap
   resamples, and edge vs interior flags for all selections.

## Predictions, stated so they can fail
1. **Both rules' attacked selections have C ≤ 1.6.**
   *Reason:* At lr = 0.125, honest client update norms are about 2–2.5 (from the C13 registration), and they shrink
   roughly in proportion to lr. Once C exceeds the honest norms, clipping stops binding for honest updates, while the
   noise std σ = z · 2C / N keeps growing with C, so the signal-to-noise ratio falls. On this grid only C = 3.2 is
   above the honest norms at every lr, so the prediction is that neither rule selects C = 3.2.
2. **D_tuned14 does not resolve as paying.**
   *Reason:* the trimmed mean's noise std is 1.67× the mean's at every C (the sensitivity ratio at β = 0.2), and in
   C13 its attack-damage reduction did not outweigh that at N = 80, ε = 1 at any grid point.

## Known limits
- **Single setting:** Evaluates N = 80, ε = 1 only; other parameter regimes are unaddressed in this extension.
- **Attacker update scaling:** Increasing C also lets the attacker's clipped update grow (IPM is computed and then
  clipped like every update). Both rules face the same attacker at each grid point, but the attack's relative strength
  changes across the grid: once C exceeds the attacker's norm (about 4× an honest norm), it is not clipped at all.
  The smoke runs show this for the non-private mean (below).
- **Unaccounted privacy cost of tuning:** Hyperparameters are selected using validation accuracy on private models
  without applying DP tuning mechanisms (e.g., Papernot & Steinke, ICLR 2022). This makes both rules' tuned results
  optimistic; the selection rule is the same for both, so it does not favour either by design.
- **Validation-to-test distribution shift:** Validation data are drawn from the training distribution, whereas
  Kermany test data exhibit shift; the validation-optimal point is not guaranteed to maximize test accuracy
  (C13 found the validation-selected point worse on test at N = 320).
- **Norm estimates:** Update norm estimates cited in the hypothesis are based on C13 pre-registration observations
  and are not logged dynamically per step.

## Pre-run checks
- Script and configuration generators verified deterministic.
- Configuration equality against C13 verified across all invariant fields.
- Complete suite of unit tests passing in `tests/test_c14.py`.
- **Smoke runs (2026-11-19, scratch directory, not part of the study):** 2 seeds each at three new corners, from
  copies of `c14a_n80_eps1_C0p8_lr0p125.json` with reps 2 and seed base 990000 (outside the study's range); all exit 0,
  16 runs each, no non-finite values, about 1.25 s per run serially. Mean final validation accuracy (%, tune file),
  attacked / clean:
  | C, lr | Q00 | Q01 | Q10 | Q11 |
  |---|---|---|---|---|
  | 3.2, 0.125 | 91.3 / 93.0 | 92.5 / 93.3 | 59.5 / 68.5 | 60.1 / 62.7 |
  | 0.8, 0.03125 | 91.5 / 93.4 | 92.9 / 92.8 | 59.5 / 68.8 | 60.4 / 62.9 |
  | 3.2, 0.03125 | 41.8 / 93.4 | 92.2 / 92.8 | 48.5 / 56.9 | 52.4 / 53.9 |
  Two seeds are far too few for any comparison; the table is recorded for two observations that shape how the
  results should be read:
  - **Points with the same C / lr ratio behave almost identically** (first two rows, which share the seeds). With a
    linear head on frozen features and C above the honest norms, the honest updates scale with lr and the noise with
    C, so the run is close to a rescaled copy. The 9 grid points therefore cover 5 distinct C / lr ratios, from 6.4
    (the anchor) to 102.4, and points on the same anti-diagonal are near-replicates rather than independent
    alternatives. Selection among near-replicates is decided by small differences; the stability measure reports
    this.
  - **With C far above the attacker's norm the attack is no longer clipped:** at C = 3.2, lr = 0.03125 the
    non-private mean under attack falls to 41.8 % (93.4 % clean).

## Estimated time
Estimated from C13 phase B (about 1.5 s per N = 80 run with three settings in parallel) and the smoke runs (about
1.25 s per run serially):
- Phase A: 9 configs × 160 runs = 1,440 runs (~36 minutes).
- Phase B: At most 5 configs × 320 runs = at most 1,600 runs (~40 minutes; at most 1,280 runs, ~32 minutes, if the
  anchor is selected).
Total runtime estimated at ~68–76 minutes.

## Seed-range check result
Scanning `benchmarks/configs/*.json` reveals a maximum previously used seed of 218039 (from C13 phase B).
Study C14 allocates seeds 220000–225039:
- Phase A: 220000–222019 (seeds 220000–220019, attack 221000–221019, noise 222000–222019).
- Phase B: 223000–225039 (seeds 223000–223039, attack 224000–224039, noise 225000–225039).
All C14 seeds are strictly disjoint from every earlier study in the repository.
