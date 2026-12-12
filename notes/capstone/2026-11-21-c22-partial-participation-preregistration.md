# Pre-registration: Poisson client sampling and privacy amplification at N = 320 (C22)

**Status:** Registered 2026-11-21, committed with the configurations and scripts before any run.  
**Date:** 2026-11-21.  
**Scope:** Study C22 evaluating coordinate-wise trimmed mean under Poisson client sampling ($q < 1.0$) with add/remove adjacency and privacy amplification by sampling.

---

> [!IMPORTANT]
> **CONDITIONAL REGISTRATION & BOUND STATUS:**  
> This study registration is strictly **CONDITIONAL**: C22 runs only if the independent check of the $\sqrt{2}$ add/remove sensitivity bound reports no breach, and every C22 claim is conditional on that unreviewed bound (`notes/privacy-dp/2026-11-18-addremove-trimmed-mean-bound.md`).
>
> An independent adversarial theoretical and empirical audit (`notes/privacy-dp/2026-11-21-addremove-bound-check.md`) evaluated 1,980 parameter configurations spanning $N_{\text{pub}} \in [4..12]$, $k \in [1..\lfloor N_{\text{pub}}/2 \rfloor - 1]$, $d \in [1..6]$, and $n \in [0..N_{\text{pub}}+3]$ and reported **NO BREACH FOUND** (0 finite-bound violations, 0 global violations, 0 Lemma 1 clamp mismatches). This satisfies the operational precondition for registering study C22.
>
> **Human Review Caveat:** The $\sqrt{2}$ bound proof in `notes/privacy-dp/2026-11-18-addremove-trimmed-mean-bound.md` is an unreviewed working draft. While extensively stress-tested numerically and adversarially, it has **NOT been human peer-reviewed**. All differential privacy guarantees, calibrated noise parameters, and empirical conclusions in C22 remain explicitly conditional on the mathematical validity of the $\frac{\sqrt{2} C}{q N - 2k}$ sensitivity bound. If a future critique or counterexample breaches this bound, all DP calibrations in C22 are invalidated.

---

## 1. Why

Across 19 prior registered studies (C1–C19, totaling 39,360 runs), all experiments evaluated full cohort participation ($q = 1.0$) under replace-one adjacency. Under full participation at $\epsilon = 1.0$, $T = 8$ communication rounds, and $\delta = 10^{-5}$, the Gaussian mechanism requires a large noise multiplier:
$$z = 13.863576$$

This high baseline noise imposes severe accuracy degradation. At $N = 80$, the coordinate noise standard deviation under trimming is $\sigma = 0.231$, incurring a 5.5-point clean penalty and preventing trimming from resolving a positive gain ($D = Q11_{\text{att}} - Q10_{\text{att}} \le 0$) across virtually all registered $\epsilon = 1$ tests.

In realistic cross-device or cross-silo federated deployments, client participation is partial ($q \ll 1$): in each round, each client joins the cohort independently with probability $q$ (Poisson sampling). Poisson subsampling provides **privacy amplification by sampling**: the effective privacy guarantee per round improves from $(\epsilon_0, \delta_0)$ to approximately $(q \epsilon_0, q \delta_0)$ in the small-$\epsilon$ regime. As a result, the required Gaussian noise multiplier $z$ solved by the Rényi Differential Privacy (RDP) accountant drops dramatically:
- At $q = 0.50$: $z = 7.337769$ ($1.89\times$ smaller than $q = 1.0$).
- At $q = 0.25$: $z = 4.078144$ ($3.40\times$ smaller than $q = 1.0$).

However, Poisson client sampling fundamentally alters the adjacency geometry:
1. Because the realised cohort size $n \sim \text{Binomial}(N, q)$ is data-dependent and stochastic, privacy must be accounted under **add/remove adjacency** (neighboring datasets differ by the presence or absence of one client's entire dataset).
2. Under add/remove adjacency, inserting an update can shift the trimming boundaries independently across coordinates. To prevent unbounded sensitivity, the aggregator must employ **fixed-denominator estimators**:
   - Plain mean: denominator $D_{\text{mean}} = q N$, with $\ell_2$ sensitivity $C / (q N)$.
   - Trimmed mean: fixed trim rank count $k = \lfloor \beta q N \rfloor$ and fixed denominator $D_{\text{trim}} = q N - 2k$, with $\ell_2$ sensitivity bounded by $\frac{\sqrt{2} C}{q N - 2k}$ (`notes/privacy-dp/2026-11-18-addremove-trimmed-mean-bound.md`).

> [!WARNING]
> **No Causal Amplification Claim from Observational Baseline Comparison:**  
> Any comparison between C22 ($q < 1.0$) and prior full-participation results (such as C18 at $q = 1.0$) is purely observational and descriptive. Because partial participation simultaneously introduces fixed-denominator scaling, add/remove adjacency, stochastic cohort size variance $\text{Var}(n) = N q (1 - q)$, and an inflated sensitivity ratio $\text{sens}_{\text{trim}}/\text{sens}_{\text{mean}} = \sqrt{2} q N / (q N - 2k)$, observed empirical differences cannot be causally attributed to privacy amplification alone.

Study C22 asks the core research question (G3):
> **Question (G3):** With Poisson client sampling ($q < 1$, add/remove adjacency, $\sqrt{2}$ trimmed-mean bound, and privacy amplification by sampling), does coordinate-wise trimming pay at $\epsilon = 1$?

---

## 2. Setting and Configurations (Fixed)

The evaluation uses harness v2 (`benchmarks/run_v2.py`) with the participation block enabled, pinned to the committed bytes in the registered revision and checked by both harness and configuration verification:

- **Workload:** Kermany pneumonia classification using frozen ResNet-18 features (`features/kermany_resnet18.pt`, sha256 `31ff0447c90a68e59e1c1f5de8ef9d7d25bf7729320cc4f5fb4a9d4071d46dcd`).
  - Balanced binary classification per run (2,682 train, 468 test).
  - Linear classification head (512 inputs, 2 classes).
- **Federation:**
  - Population $N = 320$ clients.
  - Split design: 2,682 training examples divided among 320 clients ($\approx 8.4$ images per client).
  - Partition: IID (`{"type": "iid", "alpha": 0.5}`).
  - Communication horizon: $T = 8$ rounds.
- **Client Training:**
  - FedAvg, 5 local epochs, learning rate $\eta = 0.5$.
- **Server Aggregation & Clipping:**
  - Joint $\ell_2$ clipping norm $C = 0.4$.
  - Trim ratio $\beta = 0.2$.
- **Privacy Calibration:**
  - Target $\epsilon = 1.0$, $\delta = 10^{-5}$, add/remove adjacency.
- **Threat Model (Sampled owned-PGD):**
  - Adaptive clip-respecting attack `owned_pgd` at 20% fraction (64 malicious clients out of population $N=320$).
  - Parameters: `{"steps": 20, "restarts": 3, "step_ratio": 0.25}`.
  - Attack update computation: Malicious clients form a fixed coalition of 64 clients. The adversarial update upload is computed using only the fixed public population $N=320$, public fraction $\alpha=0.2$, the malicious coalition's own data shards and local updates, and the prior round's released noisy server model.
  - Transmission under Poisson sampling: In each round, each malicious client joins the active cohort independently with probability $q$, identically to honest clients. Only sampled malicious clients transmit the computed adversarial update.
  - Information isolation: Neither current honest client data nor the realized total cohort size $n$ enters the adversarial optimization.
- **Scope of Protection:**
  - Differential privacy protection is strictly scoped to honest client datasets conditional on the fixed malicious coalition, secure internal diagnostics, fixed existing client shards, and fixed public parameters ($N, k$, denominators).

### Configurations (2)

1. `c22_pgd_frac0.2_n320_q0.25_eps1`:
   - Sampling rate $q = 0.25$.
   - Expected cohort size $\mathbb{E}[n] = 320 \times 0.25 = 80$.
   - Fixed trim count: $k = \lfloor 0.2 \times 80 \rfloor = 16$.
   - Fixed denominator: $D = 80 - 2(16) = 48$.
   - Plain mean sensitivity: $C / (q N) = 0.4 / 80 = 0.005000$.
   - Trimmed mean sensitivity: $\sqrt{2} C / D = \sqrt{2} \times 0.4 / 48 \approx 0.01178511$.
   - Accountant noise multiplier: $z = 4.078144$.

2. `c22_pgd_frac0.2_n320_q0.5_eps1`:
   - Sampling rate $q = 0.50$.
   - Expected cohort size $\mathbb{E}[n] = 320 \times 0.50 = 160$.
   - Fixed trim count: $k = \lfloor 0.2 \times 160 \rfloor = 32$.
   - Fixed denominator: $D = 160 - 2(32) = 96$.
   - Plain mean sensitivity: $C / (q N) = 0.4 / 160 = 0.002500$.
   - Trimmed mean sensitivity: $\sqrt{2} C / D = \sqrt{2} \times 0.4 / 96 \approx 0.00589256$.
   - Accountant noise multiplier: $z = 7.337769$.

### Replications and Seeds

- 80 seeds per configuration, evaluating 2 attack conditions (clean, attacked) $\times$ 4 cells (Q00, Q10, Q01, Q11) = 8 runs per seed.
- Total runs across the study: $2 \times 80 \times 8 = 1,280$ runs.
- Common random numbers:
  - `seed_base` = 320000 (seeds 320000–320079 for partition, client initialization, client training).
  - `attack_seed_base` = 321000 (seeds 321000–321079 for adversarial optimization).
  - `noise_seed_base` = 322000 (seeds 322000–322079 for Gaussian mechanism noise draws).
  - `sampling_seed_base` = 323000 (seeds 323000–323079 for Poisson client participation sampling stream).
- Disjointness: Verified strictly disjoint from all prior studies in `benchmarks/configs/` (highest prior seed was in the 272000 range).

---

## 3. Primary Outcome and Decision Rules (Fixed)

One family of hypothesis tests ($m = 2$), evaluated with Holm step-down adjustment across the two participation rates $q \in \{0.25, 0.50\}$:

- **Primary contrast:**
  $$D = 100.0 \times \text{acc}(Q11_{\text{att}}) - 100.0 \times \text{acc}(Q10_{\text{att}})$$
  evaluated per seed over 80 paired seeds.
- **Test statistic:** Two-sided paired Student-$t$ test ($df = 79$) with nominal 95% confidence intervals $[\bar{D} \pm t_{0.975, 79} \cdot SE]$.
- **Multiple testing correction:** Holm step-down adjustment across $m = 2$ tests:
  - Sort $p_{(1)} \le p_{(2)}$.
  - Adjusted $p_{(1)}^{\text{Holm}} = \min(1.0, 2 \times p_{(1)})$.
  - Adjusted $p_{(2)}^{\text{Holm}} = \min(1.0, \max(p_{(1)}^{\text{Holm}}, 1 \times p_{(2)}))$.
- **Decision rules:**
  - "trimming pays" if $p^{\text{Holm}} < 0.05$ and $\bar{D} > 0$.
  - "trimming costs" if $p^{\text{Holm}} < 0.05$ and $\bar{D} < 0$.
  - "unresolved" otherwise.
- Nominal $p$-values and unadjusted labels are reported alongside. Complete-case analysis is supplemented by sensitivity analysis imputing chance accuracy (50.0 pp) for non-finite runs.

---

## 4. Secondary Outcomes (Fixed)

1. **Realised Cohort Sizes:**
   - Distribution of realised sample sizes $n_r \sim \text{Binomial}(N, q)$ across rounds $r \in \{1..8\}$ and seeds $s \in \{1..80\}$.
   - Summary statistics: empirical mean, standard deviation, min, max, and Binomial variance check $\text{Var}(n) \approx N q (1 - q)$.
2. **Noise Multipliers and Standard Deviations vs Full Participation ($q = 1.0$ replace-one):**
   - Descriptive comparison against C18's $N = 320$ baseline ($z = 13.863576$ from the committed record, where primary contrast resolved positive with trimming paying, $\bar{D} > 0$):
     - For plain mean: coordinate noise std falls under Poisson sampling relative to C18 ($q=1.0$ replace-one): $\sigma_{\text{mean}}(q=0.25) < \sigma_{\text{mean}}(q=1.0)$ and $\sigma_{\text{mean}}(q=0.50) < \sigma_{\text{mean}}(q=1.0)$.
     - For trimmed mean: coordinate noise std falls under Poisson sampling relative to C18 ($q=1.0$ replace-one): $\sigma_{\text{trim}}(q=0.25) < \sigma_{\text{trim}}(q=1.0)$ and $\sigma_{\text{trim}}(q=0.50) < \sigma_{\text{trim}}(q=1.0)$.
3. **New Diagnostic Metrics:**
   - Harness v2 records clinical test metrics on the test split:
     - Sensitivity (pneumonia recall: $\text{TP} / (\text{TP} + \text{FN})$).
     - Specificity (normal recall: $\text{TN} / (\text{TN} + \text{FP})$).
     - Balanced accuracy: $(\text{sensitivity} + \text{specificity}) / 2$.
     - AUROC: Exact rank-based area under the ROC curve.
   - For each metric, compute cell means and paired differences $D_{\text{metric}} = Q11_{\text{att}} - Q10_{\text{att}}$.
4. **Cell Means and Standard Contrasts:**
   - Cell means and nominal 95% CIs for all 8 conditions (clean and attacked across Q00, Q01, Q10, Q11).
   - Non-private robustness benefit: $B = Q01_{\text{att}} - Q00_{\text{att}}$.
   - Attack damage to each cell: $\text{clean} - \text{attacked}$ for Q00, Q01, Q10, Q11.
   - Clean cost of trimming under DP: $Q11_{\text{clean}} - Q10_{\text{clean}}$.
   - Clean cost of trimming non-private: $Q01_{\text{clean}} - Q00_{\text{clean}}$.
   - Damage avoided under DP: $(Q10_{\text{clean}} - Q10_{\text{att}}) - (Q11_{\text{clean}} - Q11_{\text{att}})$.

---

## 5. Predictions (Stated so they can fail)

1. **Prediction 1 (Deterministic Accountant Comparison): The noise multiplier and coordinate noise standard deviation at $q = 0.25$ are smaller than at $q = 1.0$ for both rules:**
   - *Predicted outcome:*
     - The accountant noise multiplier $z(q=0.25) < z(q=1.0)$ ($4.078144 < 13.863576$, ratio $0.294 < 1$).
     - Plain mean noise std $\sigma_{\text{mean}}(q=0.25) < \sigma_{\text{mean}}(q=1.0)$.
     - Trimmed mean noise std $\sigma_{\text{trim}}(q=0.25) < \sigma_{\text{trim}}(q=1.0)$.
   - *Status:* Deterministic; holds by mathematical construction from the RDP accountant and sensitivity formulas, reported separately from empirical findings.
2. **Prediction 2 (Primary Outcome D): No directional prediction on $D$:**
   - *Predicted outcome:* Primary labels for $q = 0.25$ and $q = 0.50$ are reported strictly as observed after Holm adjustment across the two configurations.
   - *Reason:* While privacy amplification reduces the noise multiplier $z$ by $3.4\times$ at $q = 0.25$, two countervailing forces exist:
     - The $\sqrt{2}$ factor in the add/remove sensitivity bound inflates trimmed mean sensitivity relative to plain mean ($\text{sens}_{\text{trim}} / \text{sens}_{\text{mean}} = \sqrt{2} \times 80 / 48 \approx 2.357\times$, compared to $1.667\times$ under replace-one).
     - Trimming discards $2k = 32$ clients out of an expected cohort of 80, leaving only 48 effective clients to average.
     - Whether the net benefit of noise reduction overcomes sample shrinkage under adaptive attack across differing cohort scales is an empirical question.
   - *Note on Review Findings:* We explicitly reject the reviewer suggestion to assert a directional prediction that trimming pays or to attribute utility changes causally to subsampling amplification from observational comparisons against C18. Pre-registering an ungrounded directional assertion would violate protocol integrity; empirical results will be reported strictly as observed under Holm adjustment.

---

## 6. Decision text to register

- If either $q = 0.25$ or $q = 0.50$ resolves as "trimming pays", the paper states:
  "Trimming pays at eps = 1 under Poisson client sampling: coordinate-wise trimming resolves a gain at evaluated participation rates."
- If neither resolves as "trimming pays", the paper states:
  "Trimming does not pay at eps = 1 under Poisson client sampling: remains costs or unresolved across tested q."

---

## 7. Known Limits

1. **Unreviewed Bound Dependency:** All privacy guarantees rest on the unreviewed bound in `notes/privacy-dp/2026-11-18-addremove-trimmed-mean-bound.md`.
2. **Split Design Confound:** With population $N = 320$, clients hold $\approx 8.4$ images each.
3. **Fixed Hyperparameters:** No per-$q$ tuning of client learning rate or local epochs.
4. **Single Workload:** Kermany chest X-ray binary classification on frozen ResNet-18 features.
