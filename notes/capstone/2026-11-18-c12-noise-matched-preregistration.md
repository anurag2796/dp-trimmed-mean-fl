# Pre-registration: noise-matched test of the ε = 1, N = 160 dip (C12)

**Registered:** 2026-11-18, before any run of this study. This file and the configuration
`benchmarks/configs/c12_fixedvol_ipm_n320_eps0p5.json` are committed before the run.

## Where the hypothesis comes from (it was formed after seeing data)
In both price maps, C4 (fixed total images) and C9 (8 images per client), trimming costs most at N = 160, ε = 1:
C9 −3.28, C4 −2.35. That is more than at N = 80 or N = 320 with the same ε. An exploratory analysis of the existing
records (`benchmarks/diag_noise_level_dip.py`; the C9 results note, section "Exploratory diagnosis") proposed that the
dip belongs to a noise level, not to 160 clients:
- the noise std on the mean's aggregate, z·2C/N, is the same at (N = 80, ε = 2) and (N = 160, ε = 1) (0.0707,
  0.0693); those two are the most costly cells in both designs (C9 −2.82, −3.28; C4 −1.66, −2.35);
- at that noise level the trimmed model, whose noise is 1.67× larger, ends below 60 % accuracy under attack more often
  than the mean (C9 8 vs 2 and 14 vs 9 of 40 runs).
The hypothesis was formed from these same records, so they cannot confirm it. This study tests it on a new cell with
fresh seeds.

## Design (fixed)
One configuration, identical to C9's `c9_fixedvol_ipm_n320_eps1` except for ε and the seeds:
- N = 320 clients, 8 training images each: features `kermany_resnet18_fixedvol_m8_n320.pt`, sha256 as in
  `results/capstone/2026-11-18-fixed-volume-features/manifest.json`;
- **ε = 0.5**, δ = 1e−5, T = 8, q = 1, replace-one. The platform accountant gives z = 27.437, so the noise std is
  0.0686 on the mean and 0.1143 on the trimmed mean, against 0.0693 and 0.1155 at C9's N = 160, ε = 1;
- IPM scale 4, 20 % attackers (64), trim ratio 0.2 (k = 64), C = 0.4, lr 0.5, 5 local epochs, IID;
- 40 seeds; seed base 190000, attack stream 191000, noise stream 192000, disjoint from every earlier study
  (5000–72039 and 100000–186039);
- harness `benchmarks/run_c3_signflip.py`, unchanged since rev16 (sha256 `a515c65c…`); the same four cells × clean
  and attacked as every price-map configuration (320 runs).
Results go to `results/capstone/2026-11-18-c12-noise-matched/` and are reported whatever they show.

## Primary outcome and decision rule (fixed)
Outcome: D = Q11 − Q10 under attack at the final round, the mean over 40 paired seeds, with a Student-t 95 % CI. There
is a single primary test, so no multiplicity adjustment.

Two predictions, computed before the run:
- **Noise-level dip (the hypothesis):** D ≈ **−3.05**, the mean of C9's two cells at this noise level (−2.82, −3.28).
- **Smooth trend (the alternative):** D ≈ **−1.53**, the registered C9 trend
  D = b0 + b1·log2 ε + b2·log2(N/80) evaluated here (−2.55 − 0.90 + 1.92). A fit of D on log2(noise std) gives −1.60.
  Either way, the alternative says nothing special happens at this noise level.

With CI [L, U]:
| Condition | Verdict |
|---|---|
| U < −1.53 and L ≤ −3.05 | **supports** the noise-level dip |
| L > −3.05 and U ≥ −1.53 | **refutes** it (the cost follows the smooth trend, or is smaller) |
| U < −1.53 and L > −3.05 | **partial**: costlier than the trend, less than the matched cells |
| U ≥ −1.53 and L ≤ −3.05 | **inconclusive** (CI too wide) |

## Secondary outcomes (fixed; descriptive, nominal)
- **Failure asymmetry (the proposed mechanism):** attacked private runs ending below 60 % accuracy, trimmed (Q11)
  against mean (Q10), over the same 40 seeds. Prediction: more trimmed failures than mean failures. Reported as two
  counts, with an exact two-sided McNemar test on the discordant seeds.
- **Clean cost** of trimming under DP (Q11 − Q10 without attack). Prediction: its CI lies below −1.0 (matched cells
  −2.59 and −4.28).
- **Damage avoided** under DP. Prediction: a point estimate of at most +1.0 (matched cells −0.69, +1.46).
- Also reported: all cell means, the median D and the count of seeds with D < 0, and attack damage per cell.

If the run fails or produces non-finite values, those runs are reported as they are; seeds are not replaced.

## What a result does and does not show
Support would show the dip follows the noise level at a third N. It would not show why attacked training fails at that
noise level; that stays untested. A refutation would leave the N = 160 dip unexplained, and the C9 note would say so.
