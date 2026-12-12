# Pre-registration: where does trimming start to pay under client-level DP? (study C4, "price map")

**Registered:** 2026-11-16, before any C4 run. This file, the 12 configurations
`benchmarks/configs/c4_ipm_n{80,160,320}_eps{1,2,4,8}.json` and the harness change that lets a
configuration set its own attack and noise seed bases are committed together, and no C4 record
exists at that commit. Results go to `results/capstone/2026-11-16-c4-price-map/`.

## Why this study, and what was already seen

The three registered suites answer one point: at N = 80 and ε = 1 the private trimmed mean does
not beat the private clipped mean (IPM −0.73 [−1.76, +0.30]; sign-flip −0.94 [−2.14, +0.26];
CIFAR-10 −1.40, significant). The mechanism explains why: the trimmed mean's noise is
N/(N − 2k) = 1.67× the mean's, and that cost (6.4 points with no attack) roughly cancels what
trimming saves under attack (5.7 points).

The mechanism also predicts where the answer changes. Noise per coordinate is
z · 2C/(N − 2k): it falls with N (fixed β) and with ε (through z), while the damage a fixed
20 % of attackers does is roughly independent of N. So the extra noise trimming pays should
shrink with N and ε while its protection stays, and the paired difference should grow.

**Already observed (exploratory, N = 80 only, not reused here):** ε = 4: +0.89 [−0.37, +2.14];
ε = 8: +0.81 [−0.08, +1.71]; N = 40, ε = 1: −0.40 [−1.35, +0.56]. These motivated the ε axis.
No result exists for N > 80 under the trimmed mean at full participation. This study uses new
seeds for every random stream, so none of its observations overlap the exploratory ones.

## Design (fixed)

- Grid: ε ∈ {1, 2, 4, 8} × N ∈ {80, 160, 320}, 12 configurations, all at full participation
  (q = 1), replace-one adjacency, δ = 1e-5, the scope in which Theorem 1 holds.
- Everything else is the registered IPM study unchanged: balanced Kermany, frozen ResNet-18
  features, linear head, IID partition, 8 rounds, 5 local epochs, lr 0.5, common clip C = 0.4,
  trimmed-mean β = 0.2 (k = 16, 32, 64), IPM scale 4 at 20 % attackers applied before clipping,
  noise multiplier z from the RDP accountant for (ε, δ, T = 8, q = 1).
- Cells per seed and attack condition: Q00 (mean, no DP), Q10 (mean, DP), Q01 (trimmed, no DP),
  Q11 (trimmed, DP); with and without attack. 40 seeds per configuration: 12 × 40 × 8 = 3,840 runs.
- Seeds: configuration i (in ε-major, N-minor order) uses seed_base 20000 + 3000 i for partition,
  initialisation and client streams, seed_base + 1000 for attack and seed_base + 2000 for noise,
  so every configuration's streams are disjoint from each other and from all earlier studies
  (bases 1234, 5000, 8000, 9000, 10000, 12000).
- Harness: `benchmarks/run_c3_signflip.py --config <file> --results-dir results/capstone/2026-11-16-c4-price-map`,
  run from a clean main repository.

## Outcome

D = accuracy(Q11) − accuracy(Q10) under attack, final round, in percentage points, one value
per seed (paired within seed).

## Hypotheses and decision rules (fixed)

**Primary, H1 (trend).** Fit by ordinary least squares over all 480 per-seed values of D:

  D = b0 + b1 · log2(ε) + b2 · log2(N / 80) + error,

with HC3 heteroskedasticity-robust standard errors (configurations are independent: disjoint
seeds). H1a: b1 > 0. H1b: b2 > 0. Each slope is claimed positive only if its two-sided 95 % CI,
Holm-adjusted across the two slopes, lies above zero; a CI containing zero is reported as
unresolved, and a CI below zero is reported as the opposite direction.

**Secondary, H2 (the map).** For each of the 12 configurations, the two-sided 95 % Student-t CI
of the 40 values of D. Label: "trimming pays" if the CI is above 0, "trimming costs" if below,
otherwise "unresolved". Report nominal labels and, as the confirmatory version, labels after
Holm adjustment across the 12 configurations (from the paired t-test p-values).

**Secondary, H3 (mechanism).** In each configuration, report the clean-condition cost of
trimming under DP, accuracy(Q11) − accuracy(Q10) without attack, and the attack damage
avoided, [Q10 clean − Q10 attacked] − [Q11 clean − Q11 attacked], each with its 95 % CI. These
are descriptive and carry no claim beyond their intervals.

**Reported regardless of outcome:** every configuration, every cell mean, the fitted slopes,
and the number of runs that failed or produced non-finite accuracy (these count as failures
and are listed, never dropped silently).

## What would count against the mechanism

b1 or b2 unresolved or negative, or "trimming costs" persisting at N = 320, ε = 8. Either is
reported as found.

## Not changed after seeing results

The grid, the outcome, the model, the decision rules and the seeds. If a run must be repeated
because of an infrastructure failure, the same seeds are used and the repeat is logged.
