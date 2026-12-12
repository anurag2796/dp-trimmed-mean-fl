# Pre-Registration and Declared Design: Second-Dataset Replication of the Capstone Primary Configuration (CIFAR-10)

**Document:** `research/notes/capstone/2026-11-16-cifar-replication-design.md`  
**Date:** 2026-11-16  
**Status:** Pre-Registration Frozen — Pilot Executed and Parameterized; Ready for Confirmatory Execution  
**Predecessors:**  
- Capstone Pilot & Pre-Registration: [2026-10-05-pilot-and-preregistration.md](../../notes/capstone/2026-10-05-pilot-and-preregistration.md)  
- Capstone Final Results: [2026-10-05-final-study-results.md](../../notes/capstone/2026-10-05-final-study-results.md)  
- C3 Extension Design (Sign-Flip): [2026-11-16-c3-extension-design.md](../../notes/capstone/2026-11-16-c3-extension-design.md)  
- Platform Research Governance: [PLAN.md](../../paper/PLAN.md) (Sections 11.1, 12.2, 13.4, 13.8)  
- Trimmed-Mean Replace-One Derivation: [05-trimmed-mean-replace-one-derivation.md](../../notes/atlas/05-trimmed-mean-replace-one-derivation.md) (Pending Review)

---

## 1. Context and Objective

The primary capstone study (Contribution C3; Section 7 of the manuscript draft) evaluated the empirical interaction between Byzantine-robust aggregation and differential privacy in federated learning. That study was conducted on a single dataset: Kaggle Kermany chest X-ray images (binary classification; 1,026 trainable parameters on frozen ImageNet ResNet-18 features).

A central objection raised under peer review is whether the capstone findings—specifically that robust aggregation fails to provide a net accuracy benefit under central differential privacy ($Q_{11} - Q_{10} = -0.73$ points, 95% CI $[-1.76, +0.30]$, unresolved)—are an artifact of the single dataset/feature distribution evaluated.

The objective of this study is to directly address the "single dataset" objection by executing **ONE pre-registered replication** of the capstone primary configuration on a canonical second dataset: **CIFAR-10** (10-class image classification; 5,130 trainable parameters on frozen ResNet-18 features).

---

## 2. Dataset and Representation

### 2.1 Feature Cache Qualification
In accordance with Rule 11.1.1 and the constraint against arbitrary external downloads, we utilize the frozen ResNet-18 feature representations qualified during the population study:
- Base feature cache: `research/cache/cifar10_resnet18_imagenet112_features.pt`
- Engine-compatible wrapper cache: `research/cache/cifar10_resnet18_engine_features.pt`

The feature cache contains:
- `train_x`: Tensor of shape `[50000, 512]` (float32)
- `train_y`: Tensor of shape `[50000]` (int64, 10 balanced classes, 5,000 examples per class)
- `test_x`: Tensor of shape `[10000, 512]` (float32)
- `test_y`: Tensor of shape `[10000]` (int64, 10 balanced classes, 1,000 examples per class)
- Model: Zero-initialized linear head, 5,130 trainable parameters ($512 \times 10 + 10$).

### 2.2 Theoretical Impact of Higher Dimensionality
As documented in Section 2.1 of `2026-11-16-c3-extension-design.md`, expanding from binary Kermany ($d = 1,026$) to 10-class CIFAR-10 ($d = 5,130$) inflates parameter dimensionality by $5.0\times$. Under Gaussian central differential privacy with noise multiplier $z$ and sensitivity $\Delta_2$, spherical perturbation noise has expected Euclidean norm:
$$\mathbb{E}[\|\xi\|_2] \approx z \cdot \Delta_2 \sqrt{d}$$
This increases the expected perturbation norm by $\sqrt{5,130 / 1,026} \approx 2.236\times$. Because coordinate-wise trimmed mean pays a $1.67\times$ sensitivity penalty relative to clipped mean under replace-one adjacency ($2C / (N - 2k)$ vs. $2C / N$), the signal-to-noise penalty is magnified on CIFAR-10.

---

## 3. Pilot Study and Hyperparameter Calibration (Reserved Seeds 11000–11002)

To prevent data snooping and researcher degrees of freedom, hyperparameter calibration was conducted strictly on reserved pilot seeds (`11000`, `11001`, `11002`). **These seeds are strictly excluded from the confirmatory run.**

### 3.1 Learning Rate Selection
With the original Kermany learning rate ($lr = 0.5$) and server clipping bound ($C = 0.4$), the zero-initialized linear head on CIFAR-10 experienced gradient divergence and reached only $27.14\%$ accuracy at round 8 (loss $7.3373$).

We evaluated a learning rate sweep on pilot seed 11000 (8 rounds, 80 clients, 5 local epochs, $C = 0.4$):
- $lr = 0.50$: final accuracy $27.14\%$, loss $7.3373$
- $lr = 0.20$: final accuracy $48.32\%$, loss $2.4065$
- $lr = 0.10$: final accuracy $73.05\%$, loss $0.8327$
- $lr = 0.05$: final accuracy $77.25\%$, loss $0.7208$
- $lr = 0.02$: final accuracy $74.14 natural\%$, loss $0.9044$
- $lr = 0.01$: final accuracy $67.82\%$, loss $1.1691$

We then evaluated fine-grained learning rates across all three pilot seeds (11000–11002):
- $lr = 0.03$: mean accuracy $76.31\%$ (per-seed: $76.23\%$, $76.48\%$, $76.21\%$)
- $lr = 0.05$: mean accuracy $77.53\%$ (per-seed: $77.25\%$, $77.73\%$, $77.62\%$)
- $lr = 0.07$: mean accuracy $75.59\%$ (per-seed: $75.52\%$, $75.85\%$, $75.40\%$)

**Decision:** Fix $lr = 0.05$.

### 3.2 Server Clipping Bound ($C$) and Round Budget ($T$)
We evaluated clipping bound $C \in \{0.2, 0.4, 0.8\}$ with $lr = 0.05$ across pilot seeds 11000–11002 in both clean and central DP modes:
- $C = 0.2$: clean mean $73.97\%$, central DP mean $31.06\%$
- $C = 0.4$: clean mean $77.53\%$, central DP mean $29.39\%$
- $C = 0.8$: clean mean $77.71\%$, central DP mean $26.05\%$

$C = 0.4$ provides strong non-private convergence ($77.53\%$) while preserving exact structural parity with the capstone study.

**Decision:** Retain the original capstone values:
- Server clipping bound: $C = 0.4$
- Communication rounds: $T = 8$
- Local epochs: $E = 5$
- Number of clients: $N = 80$ (full participation, $q = 1.0$)
- Trimming fraction: $\beta = 0.2$ ($k = \lfloor 0.2 \times 80 \rfloor = 16$)

### 3.3 Full Quartet Pilot Results (Seeds 11000–11002)

With $lr = 0.05, C = 0.4, T = 8, E = 5, N = 80, \beta = 0.2$, the complete quartet under clean and 20% IPM attack ($s = 4.0$ before common clipping) on the pilot seeds produced:

| Seed | Condition | $Q_{00}$ (Mean) | $Q_{10}$ (DP Mean) | $Q_{01}$ (Trim) | $Q_{11}$ (DP Trim) | $Q_{11} - Q_{10}$ | $Q_{01} - Q_{00}$ |
|---|---|---|---|---|---|---|---|
| **11000** | Clean | $77.25\%$ | $29.37\%$ | $77.27\%$ | $20.39\%$ | $-8.98\%$ | $+0.02\%$ |
| | Attacked | $74.13\%$ | $20.77\%$ | $76.69\%$ | $19.15\%$ | **$-1.62\%$** | **$+2.56\%$** |
| **11001** | Clean | $77.73\%$ | $24.81\%$ | $77.75\%$ | $17.98\%$ | $-6.83\%$ | $+0.02\%$ |
| | Attacked | $74.42\%$ | $18.75\%$ | $77.17\%$ | $17.09\%$ | **$-1.66\%$** | **$+2.75\%$** |
| **11002** | Clean | $77.62\%$ | $20.01\%$ | $77.59\%$ | $12.49\%$ | $-7.52\%$ | $-0.03\%$ |
| | Attacked | $74.12\%$ | $12.84\%$ | $77.00\%$ | $11.52\%$ | **$-1.32\%$** | **$+2.88\%$** |
| **Mean** | Clean | $77.53\%$ | $24.73\%$ | $77.54\%$ | $16.95\%$ | $-7.78\%$ | $+0.00\%$ |
| | Attacked | $74.22\%$ | $17.45\%$ | $76.95\%$ | $15.92\%$ | **$-1.53\%$** | **$+2.73\%$** |

**Key Pilot Observations:**
1. **Non-Private Robust Benefit:** In the absence of DP ($z = 0$), trimmed mean protects against the 20% IPM attack, recovering $+2.73$ percentage points over clipped mean ($76.95\%$ vs $74.22\%$).
2. **Private Penalty:** Under central DP ($\epsilon = 1.0, \delta = 10^{-5}$), trimmed mean starts $7.78$ points lower than clipped mean in clean conditions due to the $1.67\times$ sensitivity inflation. Under attack, trimmed mean suffers a net deficit of $-1.53$ points relative to clipped mean ($15.92\%$ vs $17.45\%$).

---

## 4. Formal Pre-Registration: CIFAR-10 Confirmatory Replication

### 4.1 Confirmatory Configuration Specification
The confirmatory replication runs through the production simulation engine (`fedlearn.simulation.engine.run`) with the following locked configuration:

- **Configuration Identifier:** `c3_cifar_main_n80_eps1`
- **Dataset:** CIFAR-10 (`research/cache/cifar10_resnet18_engine_features.pt`)
- **Federation:** $N = 80$ clients, full participation ($q = 1.0$), IID partition
- **Communication Rounds:** $T = 8$
- **Client Training:** FedAvg, local epochs $E = 5$, batch size full-batch, local learning rate $lr = 0.05$
- **Server Aggregation:** Common server-side clipping $C = 0.4$, no server optimizer
- **Robust Rule:** Coordinate-wise trimmed mean, $\beta = 0.2$ ($k = 16$ trimmed per side out of 80)
- **Adjacency & Privacy:** Replace-one client adjacency; target $\epsilon = 1.0, \delta = 10^{-5}$ ($z = 13.864$, accounted $\epsilon = 0.9995$)
- **Byzantine Attack:** Inner Product Manipulation (IPM; Xie et al., 2020), attacker fraction $f = 16 / 80$ (20%), scale $\epsilon_{ipm} = 4.0$, applied before common server-side clipping bound $C = 0.4$

### 4.2 Seed Allocations (Confirmatory: Disjoint Range 12000–12019)
The confirmatory study evaluates exactly $R = 20$ independent repetitions across the complete quartet ($Q_{00}, Q_{10}, Q_{01}, Q_{11}$) under both clean and attacked conditions ($20 \times 2 \times 4 = 160$ runs).

For repetition index $r \in \{0, 1, \dots, 19\}$:
- `seed_base`: `12000`
- `partition`: `12000 + r` (Range: 12000 to 12019)
- `init`: `12000 + r` (Range: 12000 to 12019)
- `client`: `12000 + r` (Range: 12000 to 12019)
- `attack`: `13000 + r` (Range: 13000 to 13019)
- `noise`: `14000 + r` (Range: 14000 to 14019)

These seeds are strictly disjoint from all pilot runs (11000–11002), the original Kermany capstone runs (5000–7019), and the sign-flip extension runs (8000–10019).

### 4.3 Hypotheses

- **Primary Null Hypothesis ($H_0$):** Under 20% IPM attack at $N = 80$ clients, target privacy $\epsilon = 1.0, \delta = 10^{-5}$ ($q = 1.0$, replace-one adjacency) on CIFAR-10 features, switching from clipped mean ($Q_{10}$) to coordinate-wise trimmed mean ($Q_{11}, \beta = 0.2$) yields no difference in final test accuracy:
  $$\mathbb{E}[Q_{11} - Q_{10} \mid \text{IPM}, \epsilon=1] = 0$$
- **Primary Alternative Hypothesis ($H_1$):** Switching from clipped mean to coordinate-wise trimmed mean yields a statistically detectable non-zero difference in final test accuracy under differential privacy:
  $$\mathbb{E}[Q_{11} - Q_{10} \mid \text{IPM}, \epsilon=1] \neq 0$$

### 4.4 Primary Contrast and Decision Rule

- **Primary Contrast:** The paired per-seed accuracy difference:
  $$D_r = Q_{11}^{(r)} - Q_{10}^{(r)} \quad \text{under 20\% IPM attack at } \epsilon = 1.0, N = 80$$
- **Sample Size:** Exactly $R = 20$ paired repetitions.
- **Decision Rule:**
  1. Compute the two-sided 95% Student-$t$ confidence interval across the 20 paired differences:
     $$\bar{D} \pm t_{0.975, 19} \cdot \frac{s_D}{\sqrt{20}}, \quad \text{where } t_{0.975, 19} = 2.093024$$
  2. If the 95% confidence interval strictly excludes zero and lies above zero ($\text{CI}_{\text{lower}} > 0$), we conclude a statistically significant **net benefit** of robust aggregation under central differential privacy.
  3. If the 95% confidence interval strictly excludes zero and lies below zero ($\text{CI}_{\text{upper}} < 0$), we conclude a statistically significant **net penalty** of robust aggregation under central differential privacy.
  4. If the 95% confidence interval contains zero ($0 \in [\text{CI}_{\text{lower}}, \text{CI}_{\text{upper}}]$), the outcome is formally declared **UNRESOLVED**.

### 4.5 Secondary Contrasts
1. **Non-Private Robust Benefit:** $Q_{01} - Q_{00}$ under 20% IPM attack.
2. **Upfront Privacy Cost:** $Q_{00} - Q_{10}$ (clipped mean) vs. $Q_{01} - Q_{11}$ (trimmed mean) in clean conditions.
3. **Attack Degradation:** $Q_{ij}^{\text{clean}} - Q_{ij}^{\text{attacked}}$ for each cell $(i, j) \in \{0, 1\}^2$.
4. **Interaction Contrast:** $(Q_{11} - Q_{01}) - (Q_{10} - Q_{00})$ under clean and attacked conditions.

---

## 5. Execution Pipeline and Harness Design

The execution follows the production engine path established in `research/benchmarks/run_c3_signflip.py`:
1. **Harness:** `research/benchmarks/run_c3_cifar.py`
2. **Configuration File:** `research/benchmarks/configs/c3_cifar_main_n80_eps1.json`
3. **Results Directory:** `research/results/capstone/2026-11-16-cifar/`
4. **Analysis & Summary:** Automated generation of `final_summary.json` and `cifar_summary.json` containing per-cell statistics, paired contrasts, and confidence intervals.
5. **Results Note:** `research/notes/capstone/2026-11-16-cifar-results.md`
