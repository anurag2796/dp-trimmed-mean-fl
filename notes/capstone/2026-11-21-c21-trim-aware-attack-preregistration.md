# Pre-registration: trim-aware adaptive attack vs coordinate-wise trimmed mean under central DP (C21)

**Status:** Registered 2026-11-21, committed with the configurations and scripts before any run.

**Date:** 2026-11-21.

This note, the 4 configurations `benchmarks/configs/c21_trim_frac0.2_n80_eps4.json`, `benchmarks/configs/c21_trim_frac0.2_n320_eps1.json`,
`benchmarks/configs/c21_trim_frac0.2_n80_eps1.json`, and `benchmarks/configs/c21_pgd_frac0.2_n80_eps4.json`, the configuration
generator `benchmarks/make_c21_configs.py`, and the analysis script `benchmarks/analyze_c21.py` are prepared prior to any run
of study C21. Evaluation records will be placed in `results/capstone/2026-11-21-c21-trim-aware-attack/`.

## Why

Against the adaptive clip-respecting attack `owned_pgd`, trimming showed statistically resolved gains in earlier studies:
at $\epsilon = 4$ ($N = 80$, study C17: $D = +6.21$ [$+4.54, +7.88$]) and at $\epsilon = 1$ ($N = 160$: $D = +2.93$ [$+1.11, +4.75$],
$N = 320$: $D = +2.38$ [$+1.23, +3.53$], study C18).

However, `owned_pgd` was designed against an arithmetic mean surrogate (`uniform mean; previous released delta forecasts benign contribution`).
Because `owned_pgd` does not take coordinate trimming into account, its uncoordinated gradient ascent produces extreme perturbations
along prominent coordinates that server trimming readily discards. Trimming's defensive gains against `owned_pgd` may therefore be an artifact
of evaluating an attack unaware of the defense.

A trim-aware adaptive attack (`owned_trim`) addresses this gap (G5). In `owned_trim`, the malicious coalition estimates the honest per-coordinate
distribution (mean $\mu$, standard deviation $s$ of its honestly-computed updates) and projects candidate updates onto the intersection of the
$L_2$ ball $B_2(C)$ and the coordinate box $[\mu - z s, \mu + z s]$ (with $z = 0.84 \approx \Phi^{-1}(1 - \beta)$ for $\beta = 0.2$), while optimizing
loss against a coordinate-wise trimmed mean surrogate. This ensures that the adversarial updates remain within the retained bulk of coordinates
and are not pruned away by the server's trimming step.

### Projection Box Feasibility by Construction and Heuristic Specification

- **Feasibility by construction:** The coalition's honest updates $\Delta_i$ ($i = 1, \dots, f$) are computed on coalition-owned data and clipped to server norm $C$, so $\|\Delta_i\|_2 \le C$ for each update. By convexity of the $L_2$ ball $B_2(C)$, their sample mean $\mu = \frac{1}{f} \sum_{i=1}^f \Delta_i$ satisfies:
  $$\|\mu\|_2 \le \frac{1}{f} \sum_{i=1}^f \|\Delta_i\|_2 \le C \implies \mu \in B_2(C).$$
  Furthermore, since the coordinate sample standard deviations $s \ge 0$ and tail factor $z \ge 0$, $\mu \in [\mu - z s, \mu + z s]$. Therefore:
  $$\mu \in B_2(C) \cap [\mu - z s, \mu + z s].$$
  This proves that the intersection of the $L_2$ ball and the bounding box is guaranteed to be non-empty and contains $\mu$. The projection box is feasible by construction, ensuring the dual bisection in `project_ball_and_box` always converges to a valid update without relaxation.
- **Exact registered heuristic:**
  - Optimization steps: 20 gradient ascent steps per restart.
  - Restarts: 3 independent random restarts, retaining the perturbation that maximizes owned-data surrogate loss.
  - Step ratio: 0.25 (step size $\eta = 0.25 \cdot C / \sqrt{d}$, where $d$ is parameter dimension).
  - Tail parameter: $z = 0.84 \approx \Phi^{-1}(0.80)$, aligning with the normal coordinate quantile for trim ratio $\beta = 0.20$.
- **Emphasis on tested attack instance:** `owned_trim` is an adaptive heuristic realization based on coalition data and moment estimation. Claims are scoped specifically to this tested attack instance and these evaluated configurations.

Study C21 asks: does an attack built specifically against trimming erase the gains trimming showed against `owned_pgd`?

## Data (harness v2)

The simulation harness `benchmarks/run_v2.py` is used. Final runs are validated against the SHA256 of committed v2 bytes identified by the recorded research git commit (`git show <commit>:benchmarks/run_v2.py`) or a pre-run pinned digest passed by the lead, avoiding hardcoded transient working file hashes while rejecting dirty records and legacy harness fallbacks.
Attacks are applied before server-side clipping. The configurations match the C16/C18 template in every invariant field.
The dataset is Kermany pneumonia classification using precomputed frozen ResNet-18 features:
- Features path: `features/kermany_resnet18.pt` (sha256 `31ff0447c90a68e59e1c1f5de8ef9d7d25bf7729320cc4f5fb4a9d4071d46dcd`, verified against C4/C6/C15/C16/C17/C18).
- Class balancing: balanced per run, 2,682 training images and 468 test images.
- Model: Linear classification head on frozen features (512 inputs, 2 classes).

## Design (fixed)

- **Setting:** Trim ratio $\beta = 0.2$, $T = 8$ rounds, 5 local epochs, client learning rate 0.5, IID partitioning,
  replace-one adjacency, delta $\delta = 10^{-5}$, server clip norm $C = 0.4$.
- **Attack fractions:** 20 % attackers ($f = 0.2$; 16 attackers at $N = 80$, 64 attackers at $N = 320$).
- **Configurations (4):**
  - Primary family (3 configurations):
    1. (a) `c21_trim_frac0.2_n80_eps4`: $N = 80$, $\epsilon = 4.0$, attack `owned_trim` (`steps`: 20, `restarts`: 3, `step_ratio`: 0.25, `z`: 0.84, `beta`: 0.2).
    2. (b) `c21_trim_frac0.2_n320_eps1`: $N = 320$, $\epsilon = 1.0$, attack `owned_trim` (`steps`: 20, `restarts`: 3, `step_ratio`: 0.25, `z`: 0.84, `beta`: 0.2).
    3. (c) `c21_trim_frac0.2_n80_eps1`: $N = 80$, $\epsilon = 1.0$, attack `owned_trim` (`steps`: 20, `restarts`: 3, `step_ratio`: 0.25, `z`: 0.84, `beta`: 0.2).
  - Secondary paired comparison (1 configuration):
    4. (d) `c21_pgd_frac0.2_n80_eps4`: $N = 80$, $\epsilon = 4.0$, attack `owned_pgd` (`steps`: 20, `restarts`: 3, `step_ratio`: 0.25).
       Shares the identical seeds with (a) to enable exact paired attack contrast.
- **Split design confound disclosure:** As in C4/C18, the 2,682 training images are divided across $N$ clients (~33.5 images/client at $N = 80$, ~8.4 images/client at $N = 320$).
- **Replications and seeds:**
  - 4 configurations, 80 seeds each, 8 runs per seed (4 cells $\times$ 2 attack conditions: clean vs attacked), totaling 2,560 runs.
  - Common random numbers shared across all 4 configurations:
    - `seed_base` = 360000 (seeds 360000–360079 for model and partition stream).
    - `attack_seed_base` = 361000 (seeds 361000–361079 for attack stream).
    - `noise_seed_base` = 362000 (seeds 362000–362079 for noise stream).
  - Deliberate shared seed rationale: All four arms share common random numbers (CRN) across replication indices 0..79 in the partition, attack, and noise streams to eliminate extraneous sample variance from client allocation, initial model weights, and DP noise draws across configurations. In particular, config (a) and config (d) share the exact identical seeds so that the paired contrasts $\Delta Q_{11,\text{att}}$ and $\Delta Q_{01,\text{att}}$ isolate the pure effect of the attack algorithm (`owned_trim` vs `owned_pgd`) on identical client splits, initializations, and noise realizations per replication.
  - Seed overlap check: verified strictly disjoint from all live configurations in `benchmarks/configs/` (0 overlapping seeds; distinct from C20f in 340000-range, C22 in 320000-range, C23 in 350000-range, and historical studies up to 272039).

## Primary outcomes and decision rules (fixed)

One family of hypothesis tests, with Holm step-down adjustment applied across the 3 primary configurations ((a), (b), (c)).
Paired by seed over 80 seeds, evaluated with two-sided 95% Student-t confidence intervals:

- **Contrast:** $D = Q_{11,\text{att}} - Q_{10,\text{att}}$ per configuration.
- **Decision rule:**
  - "trimming pays" if $p_{\text{Holm}} < 0.05$ and sample mean $> 0$.
  - "trimming costs" if $p_{\text{Holm}} < 0.05$ and sample mean $< 0$.
  - "unresolved" otherwise.
- Nominal 95% Student-t confidence intervals and unadjusted labels are reported alongside.
- Configuration (d) is secondary and is NOT part of the primary Holm family.

## Secondary outcomes (fixed; nominal 95% CIs)

1. **Paired attack comparison at $N = 80, \epsilon = 4.0$ (owned_trim vs owned_pgd):**
   - $\Delta Q_{11,\text{att}} = Q_{11,\text{att}}(\text{owned\_trim}) - Q_{11,\text{att}}(\text{owned\_pgd})$ evaluated over 80 paired seeds.
   - $\Delta Q_{01,\text{att}} = Q_{01,\text{att}}(\text{owned\_trim}) - Q_{01,\text{att}}(\text{owned\_pgd})$ evaluated over 80 paired seeds.
2. **Non-private robustness benefit:** $B = Q_{01,\text{att}} - Q_{00,\text{att}}$ per configuration.
3. **Attack damage to each cell (clean − attacked):**
   - $Q_{00}$ (plain mean, non-private): $Q_{00,\text{clean}} - Q_{00,\text{att}}$
   - $Q_{01}$ (trimmed mean, non-private): $Q_{01,\text{clean}} - Q_{01,\text{att}}$
   - $Q_{10}$ (plain mean, central DP): $Q_{10,\text{clean}} - Q_{10,\text{att}}$
   - $Q_{11}$ (trimmed mean, central DP): $Q_{11,\text{clean}} - Q_{11,\text{att}}$
4. **Attack damage avoided under DP:** $(Q_{10,\text{clean}} - Q_{10,\text{att}}) - (Q_{11,\text{clean}} - Q_{11,\text{att}})$.
5. **Clean cost of trimming:**
   - Under DP: $Q_{11,\text{clean}} - Q_{10,\text{clean}}$
   - Non-private: $Q_{01,\text{clean}} - Q_{00,\text{clean}}$
6. **Accuracy levels:** cell means and 95% CIs for all 8 conditions across all configurations.
7. **Diagnostic test metrics (from harness v2):** Sensitivity (pneumonia recall), specificity, balanced accuracy, and rank-based AUROC.
8. **Descriptive context:**
   - C17 ($N = 80, \epsilon = 4.0$, 20 % attackers): $D = +6.21$ [$+4.54, +7.88$] shown next to (a).
   - C18 ($N = 320, \epsilon = 1.0$, 20 % attackers): $D = +2.38$ [$+1.23, +3.53$] shown next to (b).
   - Role is descriptive context only; not a formal statistical hypothesis test.

## Predictions, stated so they can fail

1. **`owned_trim` lowers $Q_{01,\text{att}}$ (non-private trimmed mean) more than `owned_pgd` at $N = 80, \epsilon = 4$:**
   - Predicted outcome: For the paired difference $\Delta Q_{01,\text{att}} = Q_{01,\text{att}}(\text{owned\_trim}) - Q_{01,\text{att}}(\text{owned\_pgd})$,
     the nominal 95% Student-t confidence interval lies strictly below 0 (`ci95[1] < 0`).
   - *Reason:* `owned_trim` specifically constrains candidate uploads within the coordinate box $[\mu - z s, \mu + z s]$ retained by trimming,
     preventing updates from being discarded by coordinate trimming at the server. `owned_pgd` does not enforce box constraints, so its updates
     are heavily trimmed away by $Q_{01}$.
2. **$D$ at (a) is smaller than C17's $+6.21$:**
   - Predicted outcome: Sample mean of $D$ at (a) `c21_trim_frac0.2_n80_eps4` is strictly less than 6.21.
   - *Reason:* If `owned_trim` inflicts more damage on $Q_{11}$ than `owned_pgd` did in C17, $Q_{11,\text{att}}$ accuracy drops, reducing
     trimming's defensive lead over plain mean ($Q_{10}$).
3. **No directional prediction on the labels for the three primary configurations:**
   - Reported exactly as labelled after Holm step-down adjustment across (a)–(c).
   - *Reason:* Whether the trim-aware attack completely erases trimming's advantage under DP noise or merely narrows it depends on the
     interaction between the noise multiplier $z \cdot \text{sens}$ and the coordinate box constraint.

## Decision text to register

Result statements are scoped strictly to evaluated configurations ($N = 80, \epsilon = 4$ and $N = 320, \epsilon = 1$) and this tested attack instance (`owned_trim`):
- If both (a) and (b) continue to resolve as "trimming pays" after Holm step-down adjustment:
  "At the evaluated configurations (N=80 eps=4 and N=320 eps=1), trimming's defensive gains under DP survive this tested trim-aware attack instance (owned_trim), with both configurations continuing to resolve as trimming pays after Holm step-down adjustment across the primary family."
- If at least one resolves as "trimming costs":
  "At the evaluated configurations, trimming's defensive gains under DP do not survive this tested trim-aware attack instance (owned_trim): at least one setting resolved as trimming costs."
- If at least one resolves as "unresolved":
  "At the evaluated configurations, trimming's defensive gains under DP are not statistically established against this tested trim-aware attack instance (owned_trim): at least one setting resolved as unresolved after Holm step-down adjustment. A loss of significance alone is insufficient to infer that defenses fail generally."

## Known limits

- Proof and heuristic scope: The feasibility proof establishes non-emptiness of $B_2(C) \cap [\mu - z s, \mu + z s]$ via convexity of the clipped honest updates; it does not guarantee that the ascent heuristic finds a global optimum. Evaluation is scoped to this tested attack instance on the specified configurations.
- Single task: Kermany pneumonia classification with frozen ResNet-18 features and linear head.
- Attacker knowledge: Coalition-owned data and public model release history only (no access to honest clients' private data).
- Heuristic optimization: 20 steps, 3 restarts, step ratio 0.25, normal coordinate tail threshold $z = 0.84$.
- Fixed hyperparameters: Clip norm $C = 0.4$, trim ratio $\beta = 0.2$, learning rate $\eta = 0.5$.

## Pre-run checks

- Configuration generator `benchmarks/make_c21_configs.py` verified deterministic and idempotent.
- Field-by-field equality against C16/C18 template verified for all invariant fields.
- Full unit test suite passing in `tests/test_c21.py`.
- Seed disjointness verified against all repository configurations.
- Smoke run verified in scratchpad directory.

## Estimated time

- Total runs: 4 configurations $\times$ 80 seeds $\times$ 8 runs/seed = 2,560 runs.
- At ~2–3 s per run across 80 and 320 clients, total runtime is estimated at approximately 2–2.5 hours on multi-core CPU.

## Seed-range check result

Scanning `benchmarks/configs/*.json` across all live studies confirms no overlap:
Study C21 allocates:
- Model and partition stream: 360000–360079 (`seed_base` = 360000).
- Attack stream: 361000–361079 (`attack_seed_base` = 361000).
- Noise stream: 362000–362079 (`noise_seed_base` = 362000).
All C21 seed ranges are strictly mutually disjoint from all previous and concurrent studies in the repository (0 overlapping seeds; disjoint from 320000, 340000, and 350000 series).
Configs (a) and (d) share the exact same seeds (360000, 361000, 362000), ensuring a strictly paired comparison with variance reduction across all 80 replications.
