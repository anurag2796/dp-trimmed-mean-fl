# Pre-Registration and Declared Design: Widening the Capstone Study (C3) by One Dimension

**Document:** `research/notes/capstone/2026-11-16-c3-extension-design.md`  
**Date:** 2026-11-16  
**Status:** Declared Design (Pre-Registration Draft) — **NO RUNS EXECUTED; PENDING LEAD REVIEW**  
**Predecessors:**  
- Pilot & Pre-Registration: [2026-10-05-pilot-and-preregistration.md](file://<repo-root>/research/notes/capstone/2026-10-05-pilot-and-preregistration.md)  
- Confirmatory Final Results: [2026-10-05-final-study-results.md](file://<repo-root>/research/notes/capstone/2026-10-05-final-study-results.md)  
- Engine Verification: [2026-10-06-engine-reproduces-capstone-records.md](file://<repo-root>/research/notes/capstone/2026-10-06-engine-reproduces-capstone-records.md)  
- Exploratory Engine Experiments: [2026-10-06-m2-exploratory-engine-experiments.md](file://<repo-root>/research/notes/capstone/2026-10-06-m2-exploratory-engine-experiments.md)  
- Paper Plan & Governance: [PLAN.md](file://<repo-root>/research/paper/PLAN.md) (Sections 11.1, 12.2, 13.4, 13.8)  
- Phase J Review Packet: [2026-11-15-phase-j-review-packet.md](file://<repo-root>/research/notes/2026-11-15-phase-j-review-packet.md)  
- Current Paper Manuscript: [main.tex](file://<repo-root>/research/paper/latex/main.tex) and [capstone.tex](file://<repo-root>/research/paper/latex/sections/capstone.tex)

---

## 1. Context and Motivation

Section 13.3 (Loophole L1) of [PLAN.md](file://<repo-root>/research/paper/PLAN.md#L618-L621) and Section 7 of the current manuscript draft ([capstone.tex](file://<repo-root>/research/paper/latex/sections/capstone.tex#L51-L58)) explicitly state the methodological boundaries of Contribution C3 (the 1,600-run capstone study):
1. **Single Attack:** Poisoning was evaluated exclusively under Inner Product Manipulation (IPM; Xie et al., 2020) at scale 4, applied prior to common clipping bound $C = 0.4$.
2. **Single Dataset:** Evaluated exclusively on balanced Kaggle Kermany chest X-ray images (2,682 train / 468 test examples across 2 classes; 1,026-parameter linear classification head on frozen ImageNet ResNet-18 features).

Under hostile peer review, the primary objection to Section 7 is:
> *"The conclusion that robust aggregation fails to provide a net accuracy benefit under central differential privacy ($Q_{11} - Q_{10} = -0.73$ points, 95% CI $[-1.76, +0.30]$, unresolved) is demonstrated on only a single attack and a single dataset. Is this finding an artifact of the specific attack geometry (IPM) or the specific feature/task distribution (Kermany)?"*

Per platform governance rules (Rule 13.8.3, Rule 14, Rule 15–19), **no new experiment may be run without a declared design reviewed and signed off by the lead**. This document provides that declared design. It formally compares two extension avenues—(a) a second attack vs. (b) a second dataset—selects one with explicit engineering and statistical rationale, and formalizes it as an airtight pre-registration.

---

## 2. Comparative Evaluation of Extension Dimensions

To address the reviewer objection "single attack / single dataset", we evaluate two candidate extensions:
- **Candidate (a): A second attack** (comparing ALIE vs. Sign-Flip, scaled matching IPM, before clipping) on the existing frozen Kermany feature representation.
- **Candidate (b): A second dataset** with frozen features (e.g., CIFAR-10 or NIH ChestX-ray14) under the original IPM attack.

### 2.1 The Case Against Candidate (b): Second Dataset with Frozen Features

While adding a second dataset appears superficially appealing, a rigorous examination reveals critical confounding factors that undermine the validity of a direct contrast:

1. **Dimensionality Confounding of Gaussian DP Noise:**
   - On Kermany binary classification, the linear head has dimension $d = 512 \times 2 + 2 = 1,026$ trainable parameters. Under Gaussian differential privacy with $\ell_2$ sensitivity $\Delta_2$ and noise multiplier $z$, spherical perturbation noise is added with covariance $\sigma^2 I_d$, where $\sigma = z \cdot \Delta_2$. The expected Euclidean norm of this noise is $\mathbb{E}[\|\xi\|_2] \approx \sigma \sqrt{d}$.
   - If we move to a canonical alternative like CIFAR-10 (10 classes), the linear classification head has dimension $d = 512 \times 10 + 10 = 5,130$ parameters—an expansion factor of $5.0\times$. The expected total Euclidean noise norm inflates by $\sqrt{5,130 / 1,026} = \sqrt{5} \approx 2.236\times$.
   - Consequently, at the target privacy budget ($\epsilon = 1.0, \delta = 10^{-5}$), the signal-to-noise ratio (SNR) is drastically reduced. Disentangling the effect of the data distribution from the $2.24\times$ noise magnitude inflation would require re-tuning cohort sizes or round counts, destroying the paired matched-study structure.
2. **Hyperparameter Mismatch and Optimization Divergence:**
   - The capstone study's hyperparameters (local learning rate $lr = 0.5$, server clipping bound $C = 0.4$, $E = 5$ local epochs, $T = 8$ communication rounds) were calibrated specifically to match the gradient scale of the Kermany ResNet-18 linear head (where honest client updates have median $\ell_2$ norm $8.0\text{--}10.1$, so $C = 0.4$ clips honest updates by roughly $20\text{--}25\times$).
   - Applying $lr = 0.5$ and $C = 0.4$ to CIFAR-10 or NIH features without re-tuning leads to severe mismatch: either degenerate under-clipping (if gradients are small) or destabilized updates (if gradients are large). Re-tuning hyperparameters across a grid violates strict pre-registration and introduces researcher degrees of freedom.
3. **Data Governance and Infrastructure Boundary:**
   - Per [PLAN.md](file://<repo-root>/research/paper/PLAN.md#L534) (Item I3: *"A naturally partitioned dataset... Needs a download: ask first"*) and Section 12.7 (*"downloading a dataset... not in this queue"*), fetching external datasets without prior approval is prohibited. The only feature cache currently qualified and bit-for-bit verified through the simulation engine and production coordinator is Kermany ResNet-18 (`features/kermany_resnet18.pt`).

### 2.2 The Case for Candidate (a): Second Attack on the Matched Setup

Candidate (a) isolates the core adversarial mechanism while keeping the data distribution, model architecture, signal-to-noise ratio, and optimization dynamics strictly controlled:

1. **Directly Tests the Mechanism Identified in C3:**
   - The fundamental mechanism uncovered in the capstone study ([2026-10-05-final-study-results.md](file://<repo-root>/research/notes/capstone/2026-10-05-final-study-results.md#L47-L61)) is that **common clipping ($C = 0.4$) caps the attack up front**. Because honest updates have norm $8.0\text{--}10.1$, common clipping truncates all updates to the identical $\ell_2$ sphere of radius $C$.
   - IPM crafts an upload $-\epsilon_{ipm} \cdot \mu_{\text{honest}}$. When clipped to radius $C$, it becomes a vector pointing precisely opposite the honest mean: $-C \cdot \frac{\mu_{\text{honest}}}{\|\mu_{\text{honest}}\|_2}$. In a cohort of $N = 80$ with $f = 16$ attackers, opposing votes merely shorten the effective descent step without steering its angle. That is why clean clipped mean resists 20% IPM ($+0.43$ points degradation, CI $[-0.5, +1.3]$).
   - Under differential privacy ($\epsilon = 1.0$), trimmed mean cuts attack degradation from 9.47 points (clipped mean) to 3.79 points (trimmed mean), but starts 6.40 points lower in the clean setting because its sensitivity ($2C / (N - 2k) = 0.01667$) is $1.67\times$ higher than the mean's ($2C / N = 0.01000$). The two effects approximately cancel, yielding the unresolved primary comparison ($-0.73$ points).
   - A second attack tests whether this cancellation is an artifact of IPM's collusive collinearity or a general property of robust aggregation under client DP.

### 2.3 Selecting the Second Attack: Sign-Flip vs. ALIE

Within Candidate (a), we compare two candidate attacks:
- **ALIE (A Little Is Enough; Baruch et al., 2019):** Perturbs coordinates within the honest variance: $\Delta_j^{\text{alie}} = \mu_j - z^{\text{alie}} \cdot \sigma_j$.
  - *Evaluation:* To remain unclipped and bypass coordinate trimming as designed, ALIE requires $z^{\text{alie}} \le z^{\max} \approx 0.49$ for $N = 80, f = 16$. At $z = 0.49$, the perturbation norm is minute and has virtually zero empirical impact on convergence. Conversely, setting an empirical multiplier such as $z = 20.0$ (as explored in Milestone 2, [2026-10-06-m2-exploratory-engine-experiments.md](file://<repo-root>/research/notes/capstone/2026-10-06-m2-exploratory-engine-experiments.md#L34)) creates updates with massive norm that are immediately truncated by $C = 0.4$ down to norm $C$, behaving essentially like a variant of clipped IPM.
- **Sign-Flip (Scaled matching IPM, before clipping):** Each Byzantine client flips the sign of its own honestly computed local gradient delta and scales it by factor $s = -4.0$:
  $$\Delta_i^{\text{signflip}} = -4.0 \cdot \Delta_i, \quad \forall i \in \mathcal{A}$$
  - *Evaluation:*
    1. **Scale Parity with IPM:** IPM was evaluated at scale $\epsilon_{ipm} = 4.0$ before common clipping $C = 0.4$. Sign-flip with $s = -4.0$ provides exact scale parity ($4\times$ honest scale before clipping).
    2. **Decentralized / Independent vs. Omniscient / Collusive:** IPM is omniscient and collusive: all 16 attackers know the honest mean and upload the *exact same* vector. In contrast, sign-flip is decentralized: each attacker inverts its *own* local gradient. Because clients hold disjoint data shards, local gradients are heterogeneous and angularly dispersed.
    3. **Impact on Coordinate Trimming:** In sign-flip, because attackers do not upload identical coordinates, they do not uniformly occupy the bottom order statistics across every coordinate. This directly challenges coordinate-wise trimmed mean's sorting assumption while maintaining equal adversarial energy.

### 2.4 Decision Taken

**We select Candidate (a) with Sign-Flip (scale $s = -4.0$, applied before clipping $C = 0.4$, 20% Byzantine fraction) on balanced Kermany ResNet-18 features.**

This proposal answers the reviewer objection with maximum scientific power, zero confounding dimensionality shifts, and zero uncalibrated hyperparameter transfers.

---

## 3. Formal Pre-Registration: C3 Extension Design

### 3.1 Hypotheses

- **Primary Null Hypothesis ($H_0$):** Under 20% Sign-Flip attack ($s = -4.0$ before clipping $C = 0.4$) at $N = 80$ clients, target privacy $\epsilon = 1.0, \delta = 10^{-5}$ ($q = 1.0$, replace-one adjacency), switching from clipped mean ($Q_{10}$) to coordinate-wise trimmed mean ($Q_{11}, \beta = 0.2$) yields no difference in final test accuracy:
  $$\mathbb{E}[Q_{11} - Q_{10} \mid \text{sign-flip}, \epsilon=1] = 0$$
- **Primary Alternative Hypothesis ($H_1$):** Switching from clipped mean to coordinate-wise trimmed mean yields a statistically detectable non-zero difference in final test accuracy under differential privacy:
  $$\mathbb{E}[Q_{11} - Q_{10} \mid \text{sign-flip}, \epsilon=1] \neq 0$$
- **Mechanistic Hypothesis M1 (Downstream Poisoning Mitigation):** Under $\epsilon = 1.0$ privacy, sign-flip attack degradation on trimmed mean is smaller than on clipped mean:
  $$\Delta_{\text{deg}}(Q_{11}) < \Delta_{\text{deg}}(Q_{10}), \quad \text{where } \Delta_{\text{deg}}(Q) = Q^{\text{clean}} - Q^{\text{attacked}}$$
- **Mechanistic Hypothesis M2 (Upfront Sensitivity Penalty):** In the absence of attack, trimmed mean pays a higher privacy degradation than clipped mean due to the $1.67\times$ replace-one sensitivity inflation:
  $$(Q_{00}^{\text{clean}} - Q_{10}^{\text{clean}}) < (Q_{01}^{\text{clean}} - Q_{11}^{\text{clean}})$$
- **Mechanistic Hypothesis M3 (Dispersed vs. Collinear Poisoning):** Because sign-flip attackers upload heterogeneous vectors rather than an identical omniscient vector, the non-private clipped mean ($Q_{00}$) will experience higher variance and potential degradation than under collinear IPM ($+0.43$ points degradation).

### 3.2 Primary Contrast and Decision Rule

- **Primary Contrast:** The paired per-seed difference:
  $$D_r = Q_{11}^{(r)} - Q_{10}^{(r)} \quad \text{under Sign-Flip attack at } \epsilon = 1.0, N = 80, f = 16$$
- **Evaluation Sample Size:** Exactly $R = 20$ independent repetitions on disjoint evaluation seeds.
- **Decision Rule:**
  1. Compute the two-sided 95% Student-$t$ confidence interval across the 20 paired differences:
     $$\bar{D} \pm t_{0.975, 19} \cdot \frac{s_D}{\sqrt{20}}, \quad \text{where } t_{0.975, 19} = 2.093024$$
  2. A directional claim of **robust benefit** under differential privacy is admitted if and only if the 95% confidence interval strictly excludes zero and lies above zero ($\text{CI}_{\text{lower}} > 0$).
  3. A directional claim of **robust penalty** is admitted if and only if the 95% confidence interval strictly excludes zero and lies below zero ($\text{CI}_{\text{upper}} < 0$).
  4. If the 95% confidence interval contains zero ($0 \in [\text{CI}_{\text{lower}}, \text{CI}_{\text{upper}}]$), the outcome is formally declared **UNRESOLVED**. Under no circumstances may an interval containing zero be reported as evidence of equivalence.

### 3.3 Secondary and Exploratory Contrasts

Within the same evaluation runs, we pre-register the following confirmatory secondary contrasts:
1. **Clean Interaction:** $(Q_{11} - Q_{01}) - (Q_{10} - Q_{00})$ in clean conditions.
2. **Attacked Interaction:** $(Q_{11} - Q_{01}) - (Q_{10} - Q_{00})$ under sign-flip attack.
3. **Non-Private Robust Benefit:** $Q_{01} - Q_{00}$ under sign-flip attack ($z = 0$).
4. **Per-Cell Degradation:** $Q_{ij}^{\text{clean}} - Q_{ij}^{\text{attacked}}$ for each cell $(i, j) \in \{0, 1\}^2$.

---

## 4. Evaluation Configurations and Seed Allocations

### 4.1 Evaluation Matrix (10 Configurations, 1,600 Total Runs)

To provide an exact 1-to-1 comparison with the original IPM capstone study, the study comprises 10 configurations across 4 quartets per seed ($Q_{00}, Q_{10}, Q_{01}, Q_{11}$):
- Each configuration evaluates $R = 20$ seeds $\times 2$ conditions ($\text{clean}, \text{attacked}$) $\times 4$ cells = **160 runs per configuration**.
- Total runs across all 10 configurations = **1,600 runs**.

| Config Identifier | Role | Clients $N$ | Byzantine $f$ (%) | Epsilon $\epsilon$ | Accountant $z$ | Partition | Local Epochs | Server Clip $C$ | Trim $\beta$ |
|---|---|---|---|---|---|---|---|---|---|
| `signflip_main_n80_eps1` | **Confirmatory (Primary)** | 80 | 16 (20%) | 1.0 | 13.864 | IID | 5 | 0.4 | 0.2 |
| `signflip_main_n80_eps4` | Exploratory (Budget) | 80 | 16 (20%) | 4.0 | 3.666 | IID | 5 | 0.4 | 0.2 |
| `signflip_main_n80_eps8` | Exploratory (Budget) | 80 | 16 (20%) | 8.0 | 1.953 | IID | 5 | 0.4 | 0.2 |
| `signflip_main_n40_eps1` | Exploratory (Cohort) | 40 | 8 (20%) | 1.0 | 13.864 | IID | 5 | 0.4 | 0.2 |
| `signflip_main_n40_eps4` | Exploratory (Cohort) | 40 | 8 (20%) | 4.0 | 3.666 | IID | 5 | 0.4 | 0.2 |
| `signflip_main_n40_eps8` | Exploratory (Cohort) | 40 | 8 (20%) | 8.0 | 1.953 | IID | 5 | 0.4 | 0.2 |
| `signflip_explore_frac0.15_n80_eps1` | Exploratory (Fraction) | 80 | 12 (15%) | 1.0 | 13.864 | IID | 5 | 0.4 | 0.2 |
| `signflip_explore_frac0.30_n80_eps1` | Exploratory (Fraction) | 80 | 24 (30%) | 1.0 | 13.864 | IID | 5 | 0.4 | 0.2 |
| `signflip_explore_dirichlet_n80_eps4` | Exploratory (Heterogeneity) | 80 | 16 (20%) | 4.0 | 3.666 | Dirichlet $\alpha=0.5$ | 5 | 0.4 | 0.2 |
| `signflip_explore_dirichlet_n80_eps8` | Exploratory (Heterogeneity) | 80 | 16 (20%) | 8.0 | 1.953 | Dirichlet $\alpha=0.5$ | 5 | 0.4 | 0.2 |

*If computational budget requires running strictly the primary confirmatory arm first, `signflip_main_n80_eps1` requires exactly 160 runs.*

### 4.2 Seed Allocations (Strictly Non-Overlapping)

To prevent data snooping, seed collisions, or cross-experiment dependencies, all random seeds are strictly disjoint from:
- Milestone 1 Pilot Seeds: 1234–1238
- Original Capstone Confirmatory & Exploratory Seeds: 5000–7019

For each repetition index $r \in \{0, 1, \dots, 19\}$:
- **Partition Seed:** $8000 + r$ (Range: `8000` to `8019`)
- **Model Initialisation Seed:** $8000 + r$ (Range: `8000` to `8019`; paired with partition per rep as in C3)
- **Attacker Selection Seed:** $9000 + r$ (Range: `9000` to `9019`)
- **Differential Privacy Noise Seed:** $10000 + r$ (Range: `10000` to `10019`)

```python
# Seed assignment contract for repetition r in 0..19:
seeds = {
    "partition": 8000 + r,
    "init": 8000 + r,
    "client": 8000 + r,
    "attack": 9000 + r,
    "noise": 10000 + r,
}
```

---

## 5. Harness Changes and Production-Engine Path

### 5.1 Harness Code Modifications

All changes required in `framework/` are localized to the matched study benchmark harness. The underlying attack implementation and production strategy already natively support this attack.

1. **`framework/benchmarks/capstone_matched_study.py`**:
   - **Line 177–180:** Currently, the attack invocation hardcodes `"ipm"`:
     ```python
     # CURRENT (framework/benchmarks/capstone_matched_study.py:177-180)
     overrides = raa._apply_attack_to_round(
         attack="ipm", attacker_ids=set(attacker_ids), client_records=records,
         global_params=global_head, attack_scale_signed=None, ipm_epsilon=ipm_epsilon, alie_z=None,
     ) if attacker_ids else {}
     ```
     **Required change:** Allow dynamic parameterization via an `attack_type` variable:
     ```python
     # PROPOSED (framework/benchmarks/capstone_matched_study.py:177-180)
     attack_scale_signed = -float(attack_scale) if attack == "sign_flip_scale" else None
     ipm_eps = float(attack_scale) if attack == "ipm" else None
     overrides = raa._apply_attack_to_round(
         attack=attack, attacker_ids=set(attacker_ids), client_records=records,
         global_params=global_head, attack_scale_signed=attack_scale_signed,
         ipm_epsilon=ipm_eps, alie_z=None,
     ) if attacker_ids else {}
     ```
   - **Line 204–205:** Result record serialization:
     ```python
     # CURRENT (framework/benchmarks/capstone_matched_study.py:204-205)
     "attack": attack, "attack_fraction": attack_fraction if attack else 0.0,
     "ipm_epsilon": ipm_epsilon if attack else None, "attacker_ids": attacker_ids,
     ```
     **Required change:** Add `"attack_scale": attack_scale` to capture sign-flip scale magnitude.
   - **Line 245–260:** CLI parser definition:
     Add `--attack` argument (`choices=["ipm", "sign_flip_scale"]`, default `"ipm"`) and `--attack-scale` argument (float, default `4.0`).
2. **`framework/benchmarks/robust_aggregation_attack.py`**:
   - **Lines 235–243:** Inspecting existing code confirms:
     ```python
     if attack in ("sign_flip_scale", "same_dir_scale"):
         overrides = {}
         for cid in attacker_ids:
             honest_delta = client_records[cid]["honest_delta"]
             overrides[cid] = OrderedDict(
                 (k, global_params[k].float() + attack_scale_signed * honest_delta[k])
                 for k in honest_delta
             )
         return overrides
     ```
     `robust_aggregation_attack.py` **already fully implements** sign-flip with signed scaling! No modifications are needed in this file.

### 5.2 Production-Engine Path (ComposedStrategy)

Per platform rule, benchmark results are acceptable as paper evidence only when executed through the production engine path, not through a script-local re-implementation.

The study will be driven by `fedlearn.simulation.engine.run` ([engine.py](file://<repo-root>/framework/src/fedlearn/simulation/engine.py#L1)), which instantiates:
1. **Production Coordinator:** `fedlearn.server.coordinator.FLCoordinator`.
2. **Production Strategy:** `fedlearn.server.composed_strategy.ComposedStrategy` ([composed_strategy.py](file://<repo-root>/framework/src/fedlearn/server/composed_strategy.py#L28)).
3. **Behavior Plan:** `fedlearn.simulation.behaviors.BehaviorPlan` ([behaviors.py](file://<repo-root>/framework/src/fedlearn/simulation/behaviors.py#L207-L209)), which already natively executes:
   ```python
   # framework/src/fedlearn/simulation/behaviors.py:207-209
   if t == "sign_flip_scale":
       s = float(b["scale"])
       out[c] = OrderedDict((k, global_params[k].float() + s * records[c]["honest_delta"][k]) for k in keys)
   ```

**Config Template for Production Engine:**
```json
{
  "seed": 8000,
  "seeds": {
    "partition": 8000,
    "init": 8000,
    "client": 8000,
    "attack": 9000,
    "noise": 10000
  },
  "workload": {
    "dataset": "kermany",
    "features_path": "features/kermany_resnet18.pt",
    "balance": true,
    "head": {"type": "linear", "classes": 2}
  },
  "federation": {
    "num_clients": 80,
    "clients_per_round": 80,
    "rounds": 8,
    "partition": {"type": "iid", "alpha": null}
  },
  "client": {
    "algorithm": "fedavg",
    "local_epochs": 5,
    "batch_size": null,
    "lr": 0.5
  },
  "server": {
    "clip_norm": 0.4,
    "rule": "trimmed_mean",
    "rule_params": {"trim_ratio": 0.2, "byzantine_fraction": 0.2},
    "optimizer": {"type": "sgd", "lr": 1.0}
  },
  "privacy": {
    "mode": "central",
    "epsilon": 1.0,
    "delta": 1e-5
  },
  "behaviors": [
    {
      "type": "sign_flip_scale",
      "fraction": 0.2,
      "scale": -4.0
    }
  ]
}
```

The bit-for-bit equivalence between this engine path and the capstone harness was verified across all 160 cells in [2026-10-06-engine-reproduces-capstone-records.md](file://<repo-root>/research/notes/capstone/2026-10-06-engine-reproduces-capstone-records.md) (digest matches on round-0 uploads, model weights, and 6-decimal accuracies; commit `rev40`; regression test: `framework/tests/test_engine_reproduces_capstone.py`).

---

## 6. Compute and Wall-Clock Estimates

The computational requirements are projected directly from the stored wall-clock records in `research/results/capstone/2026-10-05-final/final_summary.json` and `2026-10-06-engine-verification.json`.

### 6.1 Historical Baseline Records

From `final_summary.json` (measured on Apple M4 Max, CPU, macOS):
- **`main_n80_eps1` (160 runs total):**
  - Total configuration wall-clock time: **106.8 seconds** (`total_seconds: 106.8`).
  - Mean runtime per cell:
    - $Q_{00}$: 0.670 s
    - $Q_{10}$: 0.660 s
    - $Q_{01}$: 0.667 s
    - $Q_{11}$: 0.668 s
    - Overall mean across all cells at $N = 80$: **0.666 s / run**.
- **`main_n40_eps1` (160 runs total):**
  - Total configuration wall-clock time: **54.2 seconds** (`total_seconds: 54.2`).
  - Overall mean across all cells at $N = 40$: **0.338 s / run**.
- **Complete 10-Configuration Suite (1,600 runs total):**
  - Cumulative recorded wall-clock time: **884.9 seconds = 14.75 minutes**.

From `2026-10-06-engine-verification.json` (simulation engine with telemetry, FLOP counters, and digests):
- All 160 cells of `main_n80_eps1`: **173.0 seconds** (1.08 s / run).

### 6.2 Projected Compute Budget for Proposed Extension

1. **Confirmatory Arm Only (`signflip_main_n80_eps1`, 160 runs):**
   - Standalone harness runtime: $160 \times 0.666\text{ s} \approx \mathbf{107\text{ seconds}}$ ($\approx 1.8\text{ minutes}$).
   - Simulation engine runtime: $160 \times 1.081\text{ s} \approx \mathbf{173\text{ seconds}}$ ($\approx 2.9\text{ minutes}$).
2. **Full Comparative 10-Configuration Suite (1,600 runs):**
   - Standalone harness runtime: $\mathbf{885\text{ seconds}}$ ($\approx 14.8\text{ minutes}$).
   - Simulation engine runtime: $\approx \mathbf{1,440\text{ seconds}}$ ($\approx 24.0\text{ minutes}$).
3. **Data Communication and Memory Footprint:**
   - Communication per client per round: exactly 4,250 bytes (safetensors serialization of 1,026-parameter head).
   - Total network exchange: 5.44 MB per run at $N = 80$; 2.72 MB per run at $N = 40$.
   - Memory footprint: $< 400\text{ MB}$ RSS (features cached entirely in RAM from `kermany_resnet18.pt`).

---

## 7. Pre-Execution Checklist & Governance Sign-Off

Per Section 13.8.3 of [PLAN.md](file://<repo-root>/research/paper/PLAN.md#L721-L724), this design remains **PENDING LEAD REVIEW**.

- [x] Primary contrast strictly defined with directional decision rule.
- [x] New seeds strictly disjoint from 1234–1238 and 5000–7019.
- [x] Sizing and sensitivities verified against Theorem 1 ($2C/N = 0.0100$, $2C/(N-2k) = 0.01667$; Theorem 1 remains labeled "pending review").
- [x] Framework code changes pinpointed by file and line number.
- [x] Production engine path verified via `ComposedStrategy`.
- [x] Wall-clock estimate verified against `final_summary.json` records.
- [ ] Lead sign-off for execution.
