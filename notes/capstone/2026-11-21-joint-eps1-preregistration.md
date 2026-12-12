# Pre-registration: Joint Re-Analysis of All Registered $\epsilon = 1$ Studies (S1)

**Date:** 2026-11-21

**Status:** Registered 2026-11-21, committed prior to executing the analysis script on real records.

**Scope:** All 55 registered tests evaluated at target privacy $\epsilon = 1.0$ across Studies C1, C4, C5, C6, C7, C8, C9, C10, C11, C13, C14, C15 arm D, C16, C17, C18, and C19.

---

## 1. Why

The project synthesis (`notes/capstone/2026-11-20-research-gaps.md`, Gap 1) identified a critical methodological defect in the headline claim:
> Across 19 registered studies at target privacy $\epsilon = 1$, coordinate-wise trimming never resolves a gain against standard attacks (2 pay, 38 cost, 15 unresolved across 55 registered tests).

This tally was constructed as an omnibus vote count across heterogeneous studies where each study applied Holm-Bonferroni correction only within its own local family (family sizes $m \in \{1, 2, 3, 4, 6, 12, 15\}$). Tallying binary verdicts ("pays", "costs", "unresolved") pooled across differing multiplicity adjustments obscures true effect size distributions, conflates statistical power with defensive efficacy, and ignores repeated evaluations of identical configurations under different random seed draws.

This registration defines a rigorous, unified re-analysis of all 55 registered $\epsilon = 1.0$ tests to replace the omnibus vote count with valid joint multiple-testing corrections, pre-registered repeat pooling, and hierarchical meta-analysis.

---

## 2. Canonical Test Scope (55 Tests)

The 55 tests correspond exactly to the canonical enumeration selected across Studies C1, C4–C11, and C13–C19 in `paper/generate_limits_macros.py` (lines 358–359) and are explicitly registered in `benchmarks/analyze_joint_eps1.py`:

| Study | Setting Description | Epsilon | Attack | Cohort Size $N$ | Replicate Seeds $n$ | Number of Tests |
|---|---|---|---|---|---|---|
| **C1** | Baseline benchmark under IPM | 1.0 | IPM | 80 | 20 | 1 |
| **C4** | Cohort scale sweep under IPM | 1.0 | IPM | 80, 160, 320 | 40 each | 3 |
| **C5** | Attack portfolio (ALIE, Min-Max, Fang) | 1.0 | ALIE, Min-Max, Fang | 80 | 40 each | 3 |
| **C6** | Looser server clipping ($C \in \{0.4, 2.0, 8.0\}$) | 1.0 | IPM, Fang | 80 | 40 each | 6 |
| **C7** | Attacker fraction $\ne$ trim fraction (10%, 30%) | 1.0 | IPM, Sign-flip | 80 | 40 each | 4 |
| **C8** | Dirichlet non-IID partition ($\alpha \in \{0.1, 0.5, 1.0\}$) | 1.0 | IPM | 80 | 40 each | 3 |
| **C9** | Fixed training volume per client (16 img/client) | 1.0 | IPM | 80, 160, 320 | 40 each | 3 |
| **C10** | Registered repeats of Sign-flip and CIFAR-10 | 1.0 | Sign-flip, IPM | 80 | 40 each | 2 |
| **C11** | Communication horizon ($T \in \{16, 32\}$ rounds) | 1.0 | IPM | 80 | 40 each | 2 |
| **C13** | Tuned hyperparameters Phase B evaluations | 1.0 | IPM | 80, 160 | 40 each | 2 |
| **C14** | Extended grid tuning Phase B evaluation | 1.0 | IPM | 80 | 40 | 1 |
| **C15** | Unclipped attacks arm D ($C = 0.4$, multipliers) | 1.0 | IPM $\times 4$, IPM $\times 10$, Sign-flip $\times 10$ | 80 | 40 each | 3 |
| **C16** | Adaptive clip-respecting attack (`owned_pgd`) | 1.0 | Adaptive PGD (20%, 30%) | 80 | 40 each | 2 |
| **C17** | Adaptive attack replication (80 fresh seeds) | 1.0 | Adaptive PGD (20%, 30%) | 80 | 80 each | 2 |
| **C18** | Adaptive attack cohort scaling | 1.0 | Adaptive PGD (20%) | 160, 320, 640 | 80 each | 3 |
| **C19** | Standard attack portfolio scaling | 1.0 | IPM, Sign-flip, ALIE, Min-Max, Fang | 160, 320, 640 | 40 each | 15 |
| **Total** | | | | | **2,380 paired diffs** | **55** |

- **Standard attacks ($k = 48$ tests):** C1 (1), C4 (3), C5 (3), C6 (6), C7 (4), C8 (3), C9 (3), C10 (2), C11 (2), C13 (2), C14 (1), C15 arm D (3), C19 (15).
- **Adaptive attack ($k = 7$ tests):** C16 (2), C17 (2), C18 (3).
- **C10 Repeat Status:** C10 contains registered repeats of exploratory C3 runs (which are unregistered and not part of the 55 canonical tests). Therefore, C10 has no matching original within the 55 canonical tests and is not pooled into any repeat group.
- **Specification Synchronization:** Rather than an artificial import of `paper/generate_limits_macros.py` (which exposes macro-formatting logic over study summary files rather than a programmatic registry), the canonical 55-test list is explicitly defined in `benchmarks/analyze_joint_eps1.py` and validated by automated tests to ensure exact group and count synchronization with the paper's study breakdown.

---

## 3. Plan (Fixed)

The analysis script `benchmarks/analyze_joint_eps1.py` executes the following fixed sequence:

### Step 1: Raw Difference Recomputation (No SciPy)
For each test $i \in \{1, \dots, 55\}$, load the raw JSON record and extract per-replicate paired accuracy differences under attack:
$$D_{\text{rep}} = 100.0 \times \text{acc}(Q_{11}^{\text{att}}) - 100.0 \times \text{acc}(Q_{10}^{\text{att}})$$
Compute:
- Sample mean $\bar{D} = \frac{1}{n} \sum D_{\text{rep}}$
- Sample standard deviation $s = \sqrt{\frac{1}{n-1} \sum (D_{\text{rep}} - \bar{D})^2}$
- Standard error $SE = s / \sqrt{n}$
- Degrees of freedom $df = n - 1$
- Paired Student-$t$ statistic $t = \bar{D} / SE$
- Two-sided $p$-value $p = 2 \times (1 - F_t(|t|, df))$
- Two-sided 95% Student-$t$ confidence interval $[\bar{D} - t_{0.975, df} SE, \bar{D} + t_{0.975, df} SE]$

The Student-$t$ cumulative distribution function $F_t(t, df)$ is evaluated via the regularised incomplete beta function $I_x(a, b)$ with continued fraction evaluation (Lentz's method). It is strictly verified against published critical values ($df \in \{19, 39, 79, 477\}$) and exact Cauchy integrals.

### Step 2: Joint Multiplicity Adjustments (Across all 55 Tests)
Two family-wide corrections are computed across all $m = 55$ raw $p$-values:

1. **Joint Holm-Bonferroni Step-Down (FWER $\le 0.05$):**
   - Sort $p$-values $p_{(1)} \le \dots \le p_{(m)}$.
   - Adjusted $p_{(k)} = \min\left(1.0, \max_{j \le k} \left((m - j + 1) p_{(j)}\right)\right)$.
   - Verdict: "trimming pays" if $p_{(k)}^{\text{adj}} < 0.05$ and $\bar{D} > 0$; "trimming costs" if $p_{(k)}^{\text{adj}} < 0.05$ and $\bar{D} < 0$; "unresolved" otherwise.
   - Report tally of pays / costs / unresolved.

2. **Joint Benjamini-Hochberg (FDR $\le 0.05$):**
   - Sort $p$-values $p_{(1)} \le \dots \le p_{(m)}$.
   - Adjusted $q_{(k)} = \min_{j \ge k} \left( \min\left(1.0, \frac{m}{j} p_{(j)}\right) \right)$.
   - Verdict: "trimming pays" if $q_i \le 0.05$ and $\bar{D} > 0$; "trimming costs" if $q_i \le 0.05$ and $\bar{D} < 0$; "unresolved" otherwise.
   - Report tally of pays / costs / unresolved.

### Step 3: Sensitivity Analysis with Inverse-Variance Merging
Certain tests evaluate identical experimental configurations under disjoint random seed streams. In this pre-registered sensitivity analysis, matching configurations are pooled by fixed-effect inverse variance before multiple-testing correction:

- **Weighting:** $w_j = 1 / SE_j^2$
- **Pooled mean:** $\bar{D}_{\text{pool}} = \frac{\sum w_j \bar{D}_j}{\sum w_j}$
- **Pooled standard error:** $SE_{\text{pool}} = \sqrt{\frac{1}{\sum w_j}}$
- **Pooled degrees of freedom:** $df_{\text{pool}} = \sum (n_j - 1)$
- **Pooled $t$-statistic:** $t_{\text{pool}} = \bar{D}_{\text{pool}} / SE_{\text{pool}}$
- **Pooled $p$-value:** $p_{\text{pool}} = 2 \times (1 - F_t(|t_{\text{pool}}|, df_{\text{pool}}))$

#### Verified Candidate Repeat Groups (15 tests merged into 7 units):
1. **Kermany IPM $N=80$, $C=0.4$ (`ipm_kermany_n80_clip0.4_eps1`):**
   - Tests: `c4_ipm_n80_eps1` (40 seeds, `seed_base: 20000`, partition range 20000..20039), `c6_clip0.4_ipm_n80_eps1` (40 seeds, `seed_base: 100000`, partition range 100000..100039), `c15d_ipm4_n80_eps1` (40 seeds, `seed_base: 234000`, partition range 234000..234039).
   - Provenance: The configs identify the same Kermany ResNet-18 cache, IPM multiplier 4.0, server clip $C=0.4$, client learning rate $\eta = 0.5$, and trim ratio $\beta = 0.2$. C4 and C5 records lack a feature checksum, so the repeat groups involving them rely on the registered cache identity. The seed streams are disjoint (20000..20039, 100000..100039, 234000..234039).
   - Merged sample size: 120 seeds.
2. **Kermany IPM $N=160$, $C=0.4$ (`ipm_kermany_n160_clip0.4_eps1`):**
   - Tests: `c4_ipm_n160_eps1` (40 seeds, `seed_base: 23000`, partition range 23000..23039), `c19_ipm_n160_eps1` (40 seeds, `seed_base: 270000`, partition range 270000..270039).
   - Disjoint seed streams. Merged sample size: 80 seeds.
3. **Kermany IPM $N=320$, $C=0.4$ (`ipm_kermany_n320_clip0.4_eps1`):**
   - Tests: `c4_ipm_n320_eps1` (40 seeds, `seed_base: 26000`, partition range 26000..26039), `c19_ipm_n320_eps1` (40 seeds, `seed_base: 270000`, partition range 270000..270039).
   - Disjoint seed streams. Merged sample size: 80 seeds.
4. **Kermany Fang $N=80$, $C=0.4$ (`fang_kermany_n80_clip0.4_eps1`):**
   - Tests: `c5_fangtrim_n80_eps1` (40 seeds, `seed_base: 66000`, partition range 66000..66039), `c6_clip0.4_fang_n80_eps1` (40 seeds, `seed_base: 103000`, partition range 103000..103039).
   - Disjoint seed streams. Merged sample size: 80 seeds.
5. **Kermany Tuned IPM $N=80$, $C=0.8$, $lr=0.125$ (`tuned_ipm_kermany_n80_clip0.8_eps1`):**
   - Tests: `c13_n80_eps1` (40 seeds, `seed_base: 210000`, partition range 210000..210039), `c14_n80_eps1` (40 seeds, `seed_base: 223000`, partition range 223000..223039).
   - Provenance: Identical tuned parameters ($C=0.8, lr=0.125$) and matching feature cache SHA256 `c9c6e2dad0a84aa08b23ccff745a30e50d06cd4173b77c7ddd768973d0547a73`. Disjoint seed streams (210000..210039 vs 223000..223039). Merged sample size: 80 seeds.
6. **Adaptive PGD $N=80$, 20% attackers (`adaptive_pgd_frac0.2_n80_eps1`):**
   - Tests: `c16_pgd_frac0.2_n80_eps1` (40 seeds, `seed_base: 240000`, partition range 240000..240039), `c17_pgd_frac0.2_n80_eps1` (80 seeds, `seed_base: 250000`, partition range 250000..250079).
   - Disjoint seed streams. Merged sample size: 120 seeds.
7. **Adaptive PGD $N=80$, 30% attackers (`adaptive_pgd_frac0.3_n80_eps1`):**
   - Tests: `c16_pgd_frac0.3_n80_eps1` (40 seeds, `seed_base: 240000`, partition range 240000..240039), `c17_pgd_frac0.3_n80_eps1` (80 seeds, `seed_base: 250000`, partition range 250000..250079).
   - Disjoint seed streams. Merged sample size: 120 seeds.

#### Documented Exclusions:
- **C1 (`main_n80_eps1`):** Excluded from pooling with C4/C6/C15d. Provenance audit revealed that C1 used the legacy harness (`capstone_matched_study.py`), an older seed schema (`seed_base: 5000`, 20 replicates), omitted the `attack_scale` metadata field (recording `ipm_epsilon: 4.0`), and used unhashed feature paths.
- **C10 (`c10_signflip_repeat_n80_eps1`, `c10_cifar_repeat_n80_eps1`):** Excluded from pooling within the 55 canonical tests because they repeat exploratory C3 runs which are unregistered and outside the 55 canonical tests.

Merging the 7 repeat groups pools 15 tests into 7 comparison units, reducing the total hypothesis family from 55 to **47 comparison units (correlated across studies)** ($55 - 8 = 47$). Joint Holm and Benjamini-Hochberg are recomputed over the 47 merged units.

### Step 4: Random-Effects Meta-Analysis (DerSimonian-Laird)
Hierarchical random-effects meta-analysis is performed separately for standard attacks ($k = 48$) and adaptive attacks ($k = 7$):

- **Within-study variances:** $v_i = SE_i^2$, fixed weights $w_i = 1 / v_i$.
- **Fixed-effect estimate:** $\hat{\mu}_{\text{FE}} = \frac{\sum w_i y_i}{\sum w_i}$.
- **Cochran's $Q$:** $Q = \sum w_i (y_i - \hat{\mu}_{\text{FE}})^2$, with $df_Q = k - 1$.
- **Higgins & Thompson $I^2$:** $I^2 = \max\left(0.0, \frac{Q - (k - 1)}{Q}\right) \times 100\%$.
- **Between-study variance ($\tau^2$):**
  $$C = \sum w_i - \frac{\sum w_i^2}{\sum w_i}, \quad \tau^2 = \max\left(0.0, \frac{Q - (k - 1)}{C}\right)$$
- **Random-effects weights:** $w_i^* = \frac{1}{v_i + \tau^2}$.
- **Pooled effect:** $\hat{\mu}_{\text{RE}} = \frac{\sum w_i^* y_i}{\sum w_i^*}$.
- **Pooled standard error:** $SE(\hat{\mu}_{\text{RE}}) = \sqrt{\frac{1}{\sum w_i^*}}$.
- **95% Confidence Interval:** $[\hat{\mu}_{\text{RE}} - 1.959964 \cdot SE(\hat{\mu}_{\text{RE}}), \hat{\mu}_{\text{RE}} + 1.959964 \cdot SE(\hat{\mu}_{\text{RE}})]$.

---

## 4. Multi-Arm Shared Seeds, Correlation Structure, and Statistical Assumptions

### Multi-Arm Shared Seeds Across Arms
Several registered studies evaluate multiple experimental arms across identical client seeds:
1. **C19 (15 tests):** All 15 tests across all 3 cohort sizes ($N \in \{160, 320, 640\}$) and all 5 standard attack types (IPM, Sign-flip, ALIE, Min-Max, Fang) share the exact identical `seed_base: 270000` and identical first full seed vector `{'partition': 270000, 'init': 270000, 'client': 270000, 'attack': 271000, 'noise': 272000}`.
2. **C18 (3 tests):** Cohort scaling runs share `seed_base: 260000` and identical first seed vector `{'partition': 260000, 'init': 260000, 'client': 260000, 'attack': 261000, 'noise': 262000}` across cohort sizes $N \in \{160, 320, 640\}$.
3. **C15 arm D (3 tests):** Attack variations (`ipm4`, `ipm10`, `signflip10`) share `seed_base: 234000` and identical first seed vector `{'partition': 234000, 'init': 234000, 'client': 234000, 'attack': 235000, 'noise': 236000}`.
4. **C16 and C17 (4 tests):** Within C16, attacker fractions 0.2 and 0.3 share `seed_base: 240000`; within C17, attacker fractions 0.2 and 0.3 share `seed_base: 250000`.
5. **C6 (6 tests):** The clipping arms use distinct seed bases (100000, 103000, 106000, 109000, 112000, 115000).

Because of this shared seed structure across arms and studies, the pooled evaluation units are **correlated comparison units across studies**, not independent units.

### Statistical Assumptions Assessment
1. **Holm-Bonferroni FWER:**
   - *Validity:* Holm's step-down procedure is valid under **arbitrary dependence** across test statistics (derived from the union bound / Bonferroni inequality, which holds unconditionally).
   - *Implication:* Shared random seeds across arms within or across studies do not compromise the nominal FWER $\le 0.05$ guarantee.
2. **Benjamini-Hochberg FDR:**
   - *Validity:* Standard Benjamini-Hochberg controls FDR at $\le 0.05$ under independence or positive regression dependency on the subset of true nulls (PRDS, Benjamini and Yekutieli 2001).
   - *Implication:* Shared seeds can induce dependence in either direction. PRDS has not been established for these two-sided tests, so the BH results are a sensitivity analysis.
3. **DerSimonian-Laird Random-Effects Meta-Analysis:**
   - *Validity:* The standard DerSimonian-Laird model strictly assumes **independent effect estimates** ($Cov(y_i, y_j) = 0$ for $i \ne j$).
   - *Violation & Consequence:* Shared random seeds and data partitions can correlate effect estimates across arms. The nominal variance formula omits those covariances, so its confidence interval can be miscalibrated. Cochran's $Q$ and $I^2$ are also sensitive to correlated errors.
   - *Role in Analysis:* DerSimonian-Laird estimates $\hat{\mu}_{\text{RE}}$ and $I^2$ are pre-registered strictly as **exploratory descriptive summaries** of central tendency and heterogeneity across the test portfolio, rather than formal confirmatory inferential statistics.
4. **HC3 Heteroskedasticity-Consistent Covariance:**
   - *Validity:* HC3 jackknife/sandwich estimators correct for heteroskedastic variances but strictly assume **independent residuals** ($Cov(e_i, e_j) = 0$).
   - *Violation & Consequence:* Matched seeds create residual clustering by replicate seed index. HC3 does not adjust for clustered correlation; cluster-robust variance estimators or linear mixed models would be required if fitting meta-regressions.

---

## 5. Pre-registered Predictions (Stated so they can fail)

These predictions are committed before running the analysis on the real records:

1. **C18 $N = 320$ under joint Holm:**
   - *Prediction:* Resolves as "trimming pays" ($p_{\text{Holm}} < 0.05$ and $\bar{D} > 0$).
   - *Rationale:* In C18, the nominal $p$-value at $N=320$ was $9.29 \times 10^{-5}$ ($\bar{D} \approx +2.38$ percentage points). A 55-fold Holm multiplier keeps that value below 0.05.
2. **C18 $N = 160$ under joint Holm:**
   - *Prediction:* Does not resolve as paying ($p_{\text{Holm}} \ge 0.05$).
   - *Rationale:* In C18, the nominal $p$-value at $N=160$ was approximately 0.00193 ($\bar{D} \approx +2.93$ percentage points). The family of 55 makes an adjusted value above 0.05 plausible. The joint analysis determines that value from the ordering of all tests.
3. **Standard-attack pooled $D$:**
   - *Prediction:* The DerSimonian-Laird pooled estimate $\hat{\mu}_{\text{RE}}$ across standard attacks ($k=48$) is strictly negative, with two-sided 95% confidence interval lying entirely below zero ($\hat{\mu}_{\text{RE}} < 0$ and $\text{CI}_{95}[1] < 0$).
   - *Rationale:* Across all standard poisoning attacks up to $N=640$, trimming imposes a sensitivity noise multiplier of $1.67\times$ while update clipping neutralizes the attack on the plain mean, resulting in consistent net utility loss.
4. **Adaptive-attack pooled $D$:**
   - *Prediction:* No directional prediction.
   - *Rationale:* Trimming resolves small gains at intermediate cohort sizes ($N=160, 320$) under adaptive PGD attack but resolves a significant cost at $N=640$ ($-1.26$ points) and near zero at $N=80$ (+0.04 points). Heterogeneity across cohort sizes prevents a directional omnibus prediction.

---

## 6. Decision Text to Register

> The paper's "2 of 55" tally is replaced by the joint-Holm count: $X$ pay, $Y$ cost, $Z$ unresolved across 55 registered tests at target privacy $\epsilon = 1.0$.

---

## 7. Implementation, Record Validation, and Computational Rules

- **Analysis script:** `benchmarks/analyze_joint_eps1.py`
- **Verification tests:** `tests/test_joint_eps1.py`
- **Environment:** Python 3.12, strict exclusion of `scipy`.
- **Strict Record Validation Rules:**
  1. Input must be a valid non-empty list of dictionary objects.
  2. No duplicate records: `(rep, cell, is_attacked)` tuples must be strictly unique.
  3. Replicate indices `rep` must be non-negative integers.
  4. Accuracy metrics `final_accuracy` must be finite numeric floats in the valid range $[0.0, 1.0]$.
  5. Complete paired arms: each replicate index under attack must contain both $Q_{10}$ and $Q_{11}$ evaluations. Mismatched singletons are rejected.
  6. Non-empty matching seed dicts: attacked records must contain a non-empty dictionary of seeds (`seeds` or `seed`), and for each replicate index, the seed dictionary in $Q_{10}$ must match $Q_{11}$ exactly. Mismatched seeds or missing/empty seed dictionaries are rejected with ValueError.
  7. Exact registered replicate index range: when `expected_reps` is specified, the set of replicate indices must match `range(expected_reps)` exactly ($0 \dots \text{expected\_reps} - 1$). Any missing or out-of-range replicate index is rejected with ValueError.
  8. Incomplete runs rejected: the number of complete paired replicate differences must strictly equal `expected_reps` (20 for C1, 80 for C17/C18, 40 for all others).
  9. Deterministic sorting: paired differences are extracted in replicate index order, ensuring exact invariance under arbitrary input row permutation.
- **Integrity requirement:** Verification tests run strictly on synthetic data in `tmp_path`. Real evaluation records under `results/` are not computed or modified during registration. The lead reviews, commits, and executes the script against the live data.
