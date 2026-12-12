# Pre-registration: does the result hold against attacks built to evade trimming? (study C5)

**Registered:** 2026-11-16, before any C5 run. This file and the three configurations
`benchmarks/configs/c5_{alie,minmax,fangtrim}_n80_eps1.json` are committed before the harness
change that lets a configuration pass attack-specific parameters, and before any run. Results go
to `results/capstone/2026-11-16-c5-attacks/`.

## Why

The registered suites test IPM and sign-flip, two attacks that trimming can see: they push far
from the honest updates. A reviewer will ask about attacks designed to stay inside the honest
spread, where coordinate trimming has little to cut. If trimming catches less, the private trimmed
mean still pays its 1.67x noise cost but buys less protection, so the paper's conclusion should
hold or strengthen. That is a prediction; this study measures it.

Earlier evidence (exploratory, no DP, reused only as motivation): in the attack suite without
noise, ALIE did not degrade the mean or the trimmed mean by more than a few points after clipping.
No ALIE, Min-Max or Fang run exists with DP.

## Design (fixed)

Identical to the registered IPM study except the attack: balanced Kermany, frozen ResNet-18
features, linear head, N = 80, all clients every round (q = 1), replace-one adjacency, ε = 1,
δ = 1e-5, 8 rounds, 5 local epochs, lr 0.5, clip C = 0.4, trimmed-mean β = 0.2 (k = 16),
20 % attackers (16), applied before clipping. Cells Q00, Q10, Q01, Q11, each with and without
attack, 40 seeds per attack: 3 × 40 × 8 = 960 runs.

Attacks, each with the strength its paper prescribes (not tuned here):

- **ALIE** (Baruch et al., NeurIPS 2019), primary: upload mean − z · std of the honest updates per
  coordinate, with the paper's z_max for N = 80, f = 16: s = ⌊N/2 + 1⌋ − f = 25,
  z = Φ⁻¹((N − s)/N) = Φ⁻¹(0.6875) = 0.4888.
- **Min-Max** (Shejwalkar and Houmansadr, NDSS 2021), secondary: mean + γ · p with p the
  per-coordinate standard deviation ("std"), γ the largest value keeping the upload no farther
  from any honest update than the largest honest pairwise distance.
- **Fang trim** (Fang et al., USENIX Security 2020), secondary: the full-knowledge attack on the
  trimmed mean, b = 2.

Seeds: ALIE base 60000, Min-Max 63000, Fang 66000; attack stream base + 1000, noise stream
base + 2000. All disjoint from every earlier study, including C4 (20000–55039).

## Outcome and decision rules (fixed)

D = accuracy(Q11) − accuracy(Q10) under attack, final round, percentage points, paired per seed.

- **Primary (ALIE):** the two-sided 95 % Student-t CI of D over 40 seeds. Above 0: trimming pays
  under DP against ALIE. Below 0: trimming costs. Containing 0: unresolved (not equivalence).
- **Secondary (Min-Max, Fang):** the same CI and label for each, plus Holm-adjusted labels across
  these two from their two-sided paired-t p-values.
- **Descriptive, every attack:** Q01 − Q00 under attack (does trimming help without noise),
  the clean cost of trimming under DP (Q11 − Q10 without attack), and the attack damage avoided
  under DP, each with its 95 % CI.

Analysis: `benchmarks/analyze_c4_price_map.py --results-dir results/capstone/2026-11-16-c5-attacks`
(its per-configuration D, clean-cost and damage-avoided outputs; its trend fit is not used here);
Holm for the two secondaries is applied to its nominal p-values.

All runs are reported, including failed or non-finite ones. Not changed after seeing results: the
attacks, their strengths, the seeds, the outcome and the rules.
