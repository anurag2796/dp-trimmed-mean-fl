# Pre-registration: do the conclusions survive the limits we stated? (studies C6–C11)

**Registered:** 2026-11-18, before any run of these studies. This file and the 29 configurations
`benchmarks/configs/c{6,7,8,9,10,11}_*.json` are committed before any run. The feature files that C9 needs were built
just before this commit by `benchmarks/make_fixed_volume_features.py` exactly as specified below (no training run has
used them); their sha256 is in `results/capstone/2026-11-18-fixed-volume-features/manifest.json`, committed with this
note.

**Where the results go, whatever they show:** the capstone report, and the paper's next revision (a "Robustness of the
conclusions" appendix). No study or configuration is dropped after seeing results.

## Why

The paper's Limitations section and the poster state limits that a reviewer can turn into objections:

1. Server clipping C = 0.4 sits 20–25x below honest update norms (8.0–10.1), so clipping alone blunts the attacks and
   the attack-strength parameters are inert. Trimming may look useless because clipping already did its job.
2. In every Kermany study the number of attackers equals the trim count k, the best case for trimming.
3. Every Kermany study uses an IID partition; real sites differ, and trimming may then cut honest updates.
4. The sign-flip study and the CIFAR-10 replication were not registered before running.
5. Every study runs T = 8 rounds.
6. In the price map, cohort size N grows by splitting a fixed 2,682 images, so N is confounded with images per client.

Each study below changes one of these and keeps everything else as in the registered IPM configuration
(`c4_ipm_n80_eps1.json`): balanced Kermany, frozen ResNet-18 features, linear head, N = 80, all clients every round
(q = 1), replace-one adjacency, epsilon = 1, delta = 1e-5, T = 8, 5 local epochs, lr 0.5, C = 0.4, trimmed-mean
beta = 0.2 (k = 16), 20 % attackers applied before clipping, IPM scale 4.0, 40 seeds per configuration, cells Q00, Q10,
Q01, Q11 each with and without attack. Harness: `benchmarks/run_c3_signflip.py` (`run_c3_cifar.py` for CIFAR-10).
Learning rate and every other hyperparameter are fixed; nothing is tuned on these seeds.

## Studies (fixed)

| Study | Changes | Configurations |
|---|---|---|
| C6 clipping | C in {0.4, 2, 8} (8 is near the median honest norm) × attack in {IPM scale 4, Fang trim b = 2} | 6 |
| C7 attacker count | attack fraction 0.1 (8 attackers < k) and 0.3 (24 > k), trim fixed at beta = 0.2, × {IPM, sign-flip scale −4} | 4 |
| C8 non-IID | Dirichlet partition, alpha in {1.0, 0.5, 0.1}, IPM | 3 |
| C9 fixed volume | the C4 price map (N in {80, 160, 320} × epsilon in {1, 2, 4, 8}, IPM) with exactly m = 8 training images per client at every N | 12 |
| C10 repeats | registered repeats with fresh seeds: sign-flip (scale −4) on Kermany; CIFAR-10 IPM (its original design: lr 0.05) | 2 |
| C11 rounds | T in {16, 32} (the accountant recomputes the noise multiplier for T), IPM | 2 |

C9 feature files: from the class-balanced Kermany training features, draw (seed 424242, class by class) nested subsets
of 4N images per class, so each file has exactly 8N training images and the IID partition gives every client 8. The
test set is the source test set, unchanged. One further difference from C4: C4's balancing drew a different
pneumonia subsample for each seed, while C9's training subset is the same for all seeds (balancing a file that is
already exactly balanced keeps every image and only reorders them). C9 holds images per client fixed, so total images grow with N (640, 1,280,
2,560). C4 held total images fixed. Neither design separates N from data volume on its own; together they bracket it.

Seeds: each configuration has its own base, 100000–184000 in steps of 3000 (listed in the configs), attack stream
base + 1000, noise stream base + 2000; disjoint from every earlier study (5000–72039).

## Harness changes made before this registration (audited 2026-11-18)

An audit of the harnesses for these settings found three defects, fixed in the same commit as this note:

1. `run_c3_signflip.py` ignored the configuration's `workload.features_path` and always loaded the `--features` CLI
   value, and its records named `kermany_resnet18.pt` whatever was loaded. C9 would have trained on the wrong data
   while its configurations said otherwise. Fixed: the configuration's path is used (CLI value only as fallback) and
   each record stores the path and the file's sha256.
2. `run_c3_signflip.py` recorded equal client sizes for every partition. For Dirichlet splits that was false; it now
   records sizes only for IID splits (Dirichlet sizes follow from the partition seed).
3. `run_c3_cifar.py` hard-coded the attack and noise seed streams (13000 + rep, 14000 + rep), so the CIFAR repeat
   would have reused the original replication's attack and noise draws. It now reads the configuration's bases
   (defaults 13000/14000).

Regression check after the fixes: rep 0 of `c5x_alie_neurips_z_n80_eps1` and of `c3_cifar_main_n80_eps1`, rerun with
the patched harnesses, matched the stored records in all 8 runs each (final model digest and per-round accuracy).
Also checked: the private mean and trimmed mean are unweighted over clients (`composed_strategy.reduce_deltas`,
`dp_robust_aggregate`), so the replace-one bounds hold for unequal Dirichlet client sizes; the Dirichlet partitioner
gives every client at least one sample (`workloads.py`, `min_partition_size=1`); the noise multiplier is recomputed for
T by `required_noise_multiplier(epsilon, 1.0, T, delta)`; the noise std is z times the sensitivity, which scales with C;
the attacker count is round(fraction × N) and the trim count floor(beta × N) are independent; Fang's attack does not
use k.

Run plan: studies run in parallel, configurations within a study sequentially (each study writes its own results
folder; the per-folder summary file is regenerated after every configuration).

## Outcome and decision rules (fixed)

D = accuracy(Q11) − accuracy(Q10) under attack, final round, percentage points, paired per seed: the net effect of
trimming under DP.

- **Per configuration:** two-sided 95 % Student-t CI of D over 40 seeds; above 0 = trimming pays, below 0 = trimming
  costs, containing 0 = unresolved (never "equivalent"). Holm adjustment within each study across its
  configurations (C6: 6, C7: 4, C8: 3, C11: 2) from two-sided paired-t p-values. C10's two repeats are separate
  replications, each judged on its own CI (no adjustment), against the original verdicts.
- **C6 key secondary:** the non-private benefit of trimming under attack, Q01 − Q00, per configuration, with the same
  CI and Holm rule across the 6. This asks whether trimming protects anything once clipping is loose.
- **C9:** the C4 rules: per-configuration labels with Holm across 12, and the OLS trend
  D = b0 + b1 log2(epsilon) + b2 log2(N/80) with HC3 errors, Holm across the two slopes. Compared descriptively with C4.
- **Descriptive, every configuration:** attack damage to each private and non-private rule (clean − attacked), the
  clean cost of trimming under DP (Q11 − Q10 without attack), and the attack damage avoided under DP, each with its CI.

Predictions, stated so they can fail: with looser clipping (C6) attacks become active, the non-private benefit of
trimming becomes positive, and the noise needed under DP grows in proportion to C, so D may stay negative or grow more
negative at epsilon = 1. Under-trimming (C7, 30 %) lets attackers through and should not help trimming. Non-IID data
(C8) should raise the clean cost of trimming. These are predictions only.

All runs are reported, including failed, diverged or non-finite ones. Not changed after seeing results: the
configurations, seeds, outcome and rules. Analysis code that computes these quantities from the records is written
after this registration and committed with the results.
