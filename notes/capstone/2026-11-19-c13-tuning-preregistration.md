# Pre-registration: does the ε = 1 conclusion survive tuning each rule's hyperparameters? (C13)

**Registered:** 2026-11-19, before any phase-A run. This file, the 36 phase-A configurations, the feature manifest and
the scripts listed below are committed together. Phase-A records go to `results/capstone/2026-11-19-c13a-tuning/<setting>/`
(one folder per setting, so the three settings can run in parallel without sharing a summary file).

## Why
Every study since the October pilot fixes the client learning rate (0.5) and the clip norm (C = 0.4), and none tunes
anything. A reviewer can say: the trimmed mean receives 1.67× the mean's noise, so it may prefer a different step size;
comparing both rules at one setting chosen for neither is unfair, and the "no gain at ε = 1" conclusion may be an
artifact of it. Two facts make the right knobs concrete:
- **C acts as the server step size.** Honest update norms are 8–10, far above C, so every update is clipped to norm C
  and the server applies the noisy aggregate with step 1. Signal and noise both scale with C.
- **The client learning rate changes the clipped update's direction**, not its size, while norms stay above C. At
  lr 0.125 they are about 2–2.5, still clipped.
This study tunes both, separately for each rule, on held-out validation data. It then evaluates the chosen settings on
fresh seeds and the untouched test set.

## Data (no harness change)
The harness `benchmarks/run_c3_signflip.py` is used unchanged (sha256 `a515c65c…`, as in C6–C12). It evaluates on the
features file's test arrays, so the split is made in the data. `benchmarks/make_validation_split_features.py`
(seed 525252) writes two files with byte-identical training sets:
- **tune:** the test arrays are a validation set of 200 + 200 images held out from the source training set;
- **eval:** the test arrays are the source test set, unchanged.

Details:
- Validation images are drawn only from training rows whose feature vector occurs once. The source training set has
  26 duplicate rows, and a copy in each split would leak.
- No source test row also appears in training (checked; recorded in the manifest).
- The remaining training set is 1,141 normal and 3,675 pneumonia images. The workload balances it per run to
  1,141 + 1,141 = 2,282, against 2,682 in C4, so absolute numbers are not comparable with C4. The default grid point
  is re-run in phase B as the within-study reference.
- Manifest, with source, script and output sha256: `results/capstone/2026-11-19-tuning-features/manifest.json`. Tests:
  `tests/test_make_validation_split_features.py`.

## Design (fixed)
Three settings, chosen to cover the price map's three regions:
| Setting | N | ε | Why |
|---|---|---|---|
| n80_eps1 | 80 | 1 | the headline (primary configuration of every earlier study) |
| n160_eps1 | 160 | 1 | the noise level of the dip (σ ≈ 0.07; C12) |
| n320_eps4 | 320 | 4 | where trimming pays at fixed hyperparameters (C4, C9) |

Fixed everywhere:
- IPM, scale 4, 20 % attackers, trim ratio 0.2;
- T = 8, 5 local epochs, IID, q = 1, replace-one, δ = 1e−5;
- noise from the platform accountant for the target ε; the noise std scales with each run's C.

Grid: C ∈ {0.1, 0.2, 0.4, 0.8} × client lr ∈ {0.125, 0.5, 2.0} (12 points; the default is C = 0.4, lr = 0.5).

**Phase A, tuning** (configs `c13a_*`, written by `benchmarks/make_c13_configs.py`):
- every grid point × setting, 20 seeds, on the tune file;
- all 12 points in a setting share seed bases (common random numbers): seed base 200000 / 203000 / 206000, attack
  stream +1000, noise stream +2000;
- 36 configurations, 5,760 runs.

**Selection rule** (`benchmarks/select_c13.py`; tests in `tests/test_make_validation_split_features.py`):
- For each setting, private rule (Q10 mean, Q11 trimmed mean) and selection condition, pick the grid point with the
  highest mean final *validation* accuracy over the 20 tuning seeds.
- Primary condition: attacked. Secondary condition: clean, the defender who tunes without knowing about the attack.
- A non-finite accuracy counts as 0.5.
- Exact ties go to the default, then the smaller C, then the smaller lr.
- The grid is not extended after seeing results. A selection on the grid's edge is reported as a limitation.

**Phase B, evaluation** (configs `c13b_*`, written by `select_c13.py --write-configs`):
- per setting, the union of the selected points and the default, at most 5 configurations;
- 40 fresh seeds on the eval file; every configuration in a setting shares seed base 210000 / 213000 / 216000 (attack
  +1000, noise +2000), so rules evaluated at different grid points remain paired by seed;
- at most 4,800 runs.
- `selection.json` and the phase-B configurations are committed before any phase-B run.

All seed bases (200000–218039) are disjoint from every earlier study (up to 192039).

## Primary outcome and decision rule (fixed)
For each setting: **D_tuned = Q11_att(θ₁₁) − Q10_att(θ₁₀)**.
- θ₁₁ and θ₁₀ are each rule's points selected under attack.
- Accuracy is final-round test accuracy on the phase-B seeds, paired by seed.
- Student-t 95 % CI; Holm across the 3 settings; labels "pays", "costs", "unresolved" as in C4.

**Headline decision (n80_eps1):**
- If D_tuned resolves as paying after Holm, the claim "at ε = 1 trimming does not resolve a benefit" **does not
  survive tuning**. The paper and poster must say so.
- Otherwise the claim **survives tuning**, reported as "costs" or "unresolved" exactly as labelled.

## Secondary outcomes (fixed; nominal 95 % CIs)
1. D_default: D at the default point on the phase-B seeds (the reference on this training set). Also the tuning
   effect D_tuned − D_default, paired by seed.
2. D_tuned,clean: D with each rule at its point selected without attack.
3. Per-rule gain from tuning: Q10_att(θ₁₀) − Q10_att(default) and Q11_att(θ₁₁) − Q11_att(default).
4. Selected points, the full validation grid, and selection stability: the share of 1,000 bootstrap resamples of the
   tuning seeds selecting the same point.

**Predictions, stated so they can fail:**
- Tuning helps the trimmed mean more than the mean, because its larger noise favours a smaller C. So
  D_tuned > D_default at n80_eps1 and n160_eps1.
- Even so, D_tuned at n80_eps1 does not resolve as paying.
- At n320_eps4, D_tuned still resolves as paying.

## Known limits, stated before the run
- **Selection uses the private models' validation accuracy.** A real deployment would have to account for the privacy
  cost of tuning (e.g. Papernot and Steinke, ICLR 2022); we do not. This makes both rules' tuned results optimistic
  equally; it does not favour either.
- **Validation and test differ.** Validation comes from the training distribution, and Kermany's test set is shifted:
  validation accuracy is about 90 % against about 79 % test in a smoke run. A point that is best on validation need
  not be best on test, which is the realistic situation.
- **Only C and the client lr are tuned.** Rounds (C11 varied them), local epochs and the server optimizer are fixed.
- **One attack (IPM), one dataset.**

All runs are reported, including failed, diverged or non-finite ones. Configurations, seeds, grid, selection rule
and outcomes are not changed after seeing results.

## Pre-run checks done (2026-11-19)
- The feature files rebuild byte-identically (deterministic).
- The 7 tests pass (split, duplicate handling, workload loading, tie-break order, phase A/B config equality).
- The default point's settings equal C4's `c4_ipm_n80_eps1` except for the features file and seeds.
- **Smoke runs** (1 seed, scratch directory, not part of the study) of the grid's extreme corners finished:
  - C = 0.1, lr 2 at N = 80: 8 runs, 1.2 s each;
  - C = 0.8, lr 0.125 at N = 320: 8 runs, 4.3 s each.
  - The harness's post-run summary errors with a single seed (it needs ≥ 2 for a CI); the records are written
    before it, and 20 or 40 seeds are unaffected.
- Estimated time: about 4 h for phase A run serially (about 2.3 h with the three settings in parallel); about 2 h
  for phase B.
