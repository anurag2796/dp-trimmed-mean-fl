# Artifact Evaluation Package (Double-Blind Peer Review)

The frozen benchmark records, analysis scripts, and LaTeX sources reproduce the paper's numerical claims and figures. The bundle also includes evaluation code and study protocols.

To report a reproducibility problem or propose a change, see the [contribution guide](CONTRIBUTING.md).
See [Licensing](LICENSING.md) for the Apache 2.0 research code and its scope.

## 1. System Requirements & Environment Setup

- **Python**: Version 3.12 (with `torch`, `numpy`, `scipy`, `matplotlib`)
- **Execution Working Directory**: All reproduction commands are run from the root of this artifact directory.
- **Framework Source Path**: Point `PYTHONPATH` to the bundled framework source directory (`export PYTHONPATH=framework/src:$PYTHONPATH`).

## 2. Inputs

The checks read the frozen JSON records under `results/`. Reproducing the reported
numbers and figures requires neither training datasets nor precomputed feature tensors.
Fresh training runs require the public datasets and compatible feature caches.

## 3. Reproduce the Paper

From the bundle root:

```bash
export PYTHONPATH="$PWD/framework/src"
bash reproduce_all.sh
```

The pipeline verifies the generated numbers, figures, bibliography, and file hashes.
It compiles the PDF in a clean temporary directory using TeX Live with
`latexmk` and `pdflatex`, or Tectonic. The bundle includes a Dockerfile with
the analysis dependencies. To keep a standalone PDF with TeX Live, run
`(cd paper/latex && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex)`.

To regenerate Table 3 and Figures 4 and 7 from the archived records:

```bash
python3 paper/generate_capstone_macros.py
python3 paper/generate_c4_macros.py
python3 paper/generate_limits_macros.py
python3 paper/generate_family_tables.py
```

The C22 JSON files contain pseudonymous matching labels, public settings,
Gaussian calibration and final test accuracy on the public benchmark. Internal
round participation and training diagnostics are omitted. Registration
revisions in the review bundle use aliases. Their ordering comes from the
internal repository and does not constitute independent timestamping.

To regenerate C22 contrasts, paired robustness diagnostics, the matched C21 comparison, and the lower-trim sweep:

```bash
python3 verification/reanalyze_outcomes.py
python3 verification/check_beta_sweep.py
```

To recompute the joint historical analysis directly from the archived runs:

```bash
python3 benchmarks/analyze_joint_eps1.py
```

## 4. Package Directory Structure

- `benchmarks/`: Standalone evaluation harnesses, study configs, and analysis scripts.
- `framework/`: Anonymized snapshot of the `fedlearn` core library (`framework/src/`) and matched-study benchmarks (`framework/benchmarks/`).
- `results/`: Empirical JSON records backing every number in the paper.
  - `results/capstone/`: The 39,360 historical runs from C1–C19, the joint analysis, the separate C21 records and the C22 evaluation projection.
  - `results/atlas/`: Numerical boundary verification records for Theorem 1.
  - `results/audits/`: Claim checker and planted-defect suite audit records.
  - `results/practice/`: FedML state-of-practice composition audit records.
  - `results/subsampled-dp/`: Population DP scaling records (pass 2 and cohort curve).
  - `results/bibliography/`: Authoritative DOI/eprint resolution records.
- `notes/`: Pre-registration specifications and study designs (`notes/capstone/`).
- `paper/`: Macro generators, figure plotters, bibliography checker, and LaTeX sources.
- `third_party/fedml_03e11dfe/`: Pinned open-source defense code (with LICENSE) used for state-of-practice evaluation.

---

# Artifact Map: Paper Claims, Tables, Figures, and Macro Provenance

This document maps every claim, table, figure, and macro family in the paper to its backing JSON record(s), the executing harness, the exact reproduction command, and the paper sections that reference it.

---

## 1. Primary Empirical Evaluation (Section 5 / `capstone.tex`)

| Claim / Element / Macro Family | JSON Record(s) | Harness / Source | Exact Regeneration Command | Notes / Disposition |
|---|---|---|---|---|
| **Poisson participation (C22)**: Cell means, paired contrasts, collapse counts, trim-budget exceedances and accountant inputs | `results/capstone/2026-11-21-c22-partial-participation/c22_*.json` | `benchmarks/run_v2.py`, `verification/reanalyze_outcomes.py` | `python3 verification/reanalyze_outcomes.py` | The review bundle includes final benchmark accuracies and calibration fields. |
| **Robust inference and available adaptive attacks** | C1, C4, C16–C18, C21 and C22 result records listed in `verification/outcome_statistics.json` | `verification/reanalyze_outcomes.py` | `python3 verification/reanalyze_outcomes.py` | Includes paired bootstrap and sign-flip results, collapse rates and the same-protocol C21 comparison. |
| **Lower trim fractions** | `results/capstone/2026-11-24-audit-beta-sweep/audit_*.json` | `verification/check_beta_sweep.py` | `python3 verification/check_beta_sweep.py --check` | Registered follow-up with 40 paired seeds per setting. |
| **Matched C21 follow-up** | `results/capstone/2026-11-24-audit-c21/audit_*.json` | `verification/reanalyze_outcomes.py` | `python3 verification/reanalyze_outcomes.py` | Mean-surrogate comparator on the original C21 seeds. |
| **Figure 7 and historical test families** | `results/capstone/2026-11-21-joint-eps1/analysis.json` and the study-local records listed in `verification/family_membership.csv` | `paper/generate_limits_macros.py` and `paper/generate_family_tables.py` | `python3 paper/generate_limits_macros.py && python3 paper/generate_family_tables.py` | 49 plotted rows. The inventory lists 48 limits settings, 55 joint tests and 47 pooled units. |
| **Gaussian and sampled-Gaussian accounting** | Calibration inputs and records enumerated by the verifier | `paper/privacy_accounting.py`, `verification/check_accounting.py` | `python3 verification/check_accounting.py --csv verification/accounting.csv --macros paper/latex/macros_accounting.tex` | Full participation uses exact Gaussian accounting. Sampled PLD results are numerical upper bounds. |
| **Primary Contrast (IPM)**: Paired contrast $Q_{11} - Q_{10}$ unresolved ($\CapPrimaryDiffMean{}$ points, 95% CI $\CapPrimaryDiffCI{}$, $N=80, \epsilon=1.0$) | `results/capstone/2026-10-05-final/main_n80_eps1.json`, `final_summary.json` | `framework/benchmarks/capstone_matched_study.py` (engine check via `research/benchmarks/verify_engine_vs_capstone.py`) | `bash benchmarks/capstone_final.sh <framework_dir> <data_dir> results/capstone/2026-10-05-final` | C1 protocol fixed in a dated internal note ($m=1$) |
| **Secondary Contrast (Sign-Flip Replication)**: Paired contrast $Q_{11} - Q_{10}$ unresolved ($\CapSFPrimaryDiffMean{}$ points, 95% CI $\CapSFPrimaryDiffCI{}$, $N=80, \epsilon=1.0$) | `results/capstone/2026-11-16-signflip/signflip_main_n80_eps1.json`, `final_summary.json` | `research/benchmarks/run_c3_signflip.py` | `python3 benchmarks/run_c3_signflip.py --config benchmarks/configs/c3_signflip_main_n80_eps1.json` | Initial sign-flip replication |
| **Second-Dataset Replication (CIFAR-10)**: Paired contrast $Q_{11} - Q_{10}$ resolved negative/cost ($\CapCFPrimaryDiffMean{}$ points, 95% CI $\CapCFPrimaryDiffCI{}$, $N=80, \epsilon=1.0$) | `results/capstone/2026-11-16-cifar/c3_cifar_main_n80_eps1.json`, `final_summary.json` | `research/benchmarks/run_c3_cifar.py` | `python3 benchmarks/run_c3_cifar.py --config benchmarks/configs/c3_cifar_main_n80_eps1.json` | Near-chance second-dataset check |
| **Price-Map Factorial Grid (C4)**: 12 configurations ($\epsilon \in \{1, 2, 4, 8\} \times N \in \{80, 160, 320\}$), 3,840 runs, OLS regression slopes $b_1, b_2$, and Holm-adjusted cell contrasts | `results/capstone/2026-11-16-c4-price-map/c4_summary.json` | `research/benchmarks/run_c4_price_map.py` | `python3 benchmarks/run_c4_price_map.py` | Factorial price map |
| **Defense-Aware Poisoning Study (C5)**: 960 runs evaluating ALIE, Min-Max, and Fang poisoning attacks under differential privacy | `results/capstone/2026-11-16-c5-attacks/c5_summary.json`, `results/capstone/2026-11-16-c5-attacks/*.json` | `research/benchmarks/run_c5_evasion.py` | `python3 benchmarks/run_c5_evasion.py` | Three attack configurations |
| **Robustness & Degradation Metrics**: Degradation of private clipped mean vs private trimmed mean, clustered SEs, and round trajectories | `results/capstone/2026-11-16-c4-price-map/c4_summary.json`, `results/capstone/2026-10-05-final/main_n80_eps1.json`, `results/capstone/2026-11-16-signflip/signflip_main_n80_eps1.json`, `results/capstone/2026-11-16-c5-attacks/c5_summary.json` | `paper/generate_robustness_macros.py` | `python3 paper/generate_robustness_macros.py --check` | Robustness evaluation & Figure `\FigRounds` (`fig:rounds`) |
| **Table 3 and study-specific tables**: `Table: Capstone Contrasts` (`tab:capstone_contrasts`, macros `\CapWrapSecondaryTable`, `\CapMainContrastsTable`, `\CapExploreContrastsTable`), C4 Summary Table (`tab:c4_summary`), C5 Summary Table (`tab:c5_summary`) | `results/capstone/2026-10-05-final/final_summary.json`, `results/capstone/2026-11-16-signflip/final_summary.json`, `results/capstone/2026-11-16-cifar/final_summary.json`, `results/capstone/2026-11-16-c4-price-map/c4_summary.json`, `results/capstone/2026-11-16-c5-attacks/c5_summary.json` | `paper/generate_capstone_macros.py`, `paper/generate_c4_macros.py`, `paper/generate_c5_macros.py` | `python3 paper/generate_capstone_macros.py --check && python3 paper/generate_c4_macros.py --check && python3 paper/generate_c5_macros.py --check` | Confirmatory tables |
| **Per-cell accuracy (`fig:capstone`) and Figure 4 (`fig:c4`)**: Per-cell accuracy ($Q_{00}, Q_{10}, Q_{01}, Q_{11}$; clean vs attacked) with 95% CIs for IPM and Sign-Flip, and C4 Price Map heatmap (`c4_price_map.pdf`) | `results/capstone/2026-10-05-final/main_n80_eps1.json`, `results/capstone/2026-11-16-signflip/signflip_main_n80_eps1.json`, `results/capstone/2026-11-16-c4-price-map/c4_summary.json` | `paper/generate_figures.py`, `paper/generate_c4_macros.py` | `python3 paper/generate_figures.py --check && python3 paper/generate_c4_macros.py --check` | Vector PDF figures |
| **Engine Bit-for-Bit Verification**: Engine reproduces stored capstone cell with zero mismatches across evaluated cells | `results/capstone/2026-10-06-engine-verification.json` | `research/benchmarks/verify_engine_vs_capstone.py` | `python3 benchmarks/verify_engine_vs_capstone.py <framework_dir> <features.pt> results/capstone/2026-10-05-final/main_n80_eps1.json 20` | Bit-for-bit check |

---

## 2. Sensitivity Atlas and Derivations (Section 3 & Appendix A / `main.tex`, `appendix_trimmed_mean.tex`)

| Claim / Element / Macro Family | JSON Record(s) | Harness / Source | Exact Regeneration Command | Notes / Disposition |
|---|---|---|---|---|
| **Atlas Table 1 (`tab:atlas`)**: Mean under replace-one | Analytic derivation (folklore) | Analytic proof | N/A | Sensitivity $\Delta_2 = 2C/N$; admitted ($q=1$) |
| **Atlas Table 1 (`tab:atlas`)**: Mean under add/remove | Analytic derivation (folklore) | Analytic proof | N/A | Sensitivity $\Delta_2 = C/D_{\text{pub}}$; admitted ($q=1$, public $N$) |
| **Atlas Table 1 (`tab:atlas`)**: Centered clipping (1 iteration, delta mode) | Proposition (reduces to clipped mean) | Analytic proof | N/A | Sensitivity $\Delta_2 = 2\min(C,\tau)/N$; admitted |
| **Atlas Table 1 (`tab:atlas`)**: Coordinate-wise trimmed mean under replace-one | Known replace-one result / Proposition A.3; check across 81,648 cases | `results/atlas/trimmed_mean_bound_check.json` | `python3 benchmarks/verify_trimmed_mean_bound.py --out results/atlas/trimmed_mean_bound_check.json` | Sensitivity $\Delta_2 = 2C/(N-2k)$; admitted ($q=1$, public $N$) |
| **Atlas Table 1 (`tab:atlas`)**: Coordinate-wise trimmed sum under add/remove | Fixed-denominator bound $\sqrt{2}C/(N_{\text{pub}}-2k)$ | Proof in `appendix_trimmed_mean.tex` | `python3 verification/sensitivity_checks.py` (finite-cohort tightness check) | Sampled research harness only. The platform refuses this configuration. |
| **Atlas Table 1 (`tab:atlas`)**: Clipping around un-noised centre across rounds | Unbounded sensitivity drift (grows linearly in $T$) | `results/audits/dp_adfedadam_counterexamples_rev01.json` | `python3 benchmarks/audit_dp_adfedadam_counterexamples.py` | Refused |
| **Atlas Table 1 (`tab:atlas`)**: Coordinate median under replace-one | Proposition median: $\Delta_2 = 2C$ (odd $N$ and lower median); $C$ (even $N$, interpolated) | Analytic proof (Proposition median) | N/A | Refused |
| **Atlas Table 1 (`tab:atlas`)**: Krum under replace-one | Sensitivity $\Delta_2 = 2C$ | Analytic sketch and witness | N/A | Refused |
| **Trimmed Mean Bound Verification**: Replace-one sensitivity bound $2C/(N-2k)$ verified across 81,648 cases with max ratio $\le 1.0000$ (Replace-one theorem, rank lemma, Proposition A.3) | `results/atlas/trimmed_mean_bound_check.json` | `research/benchmarks/verify_trimmed_mean_bound.py` | `python3 benchmarks/verify_trimmed_mean_bound.py --out results/atlas/trimmed_mean_bound_check.json` | Ratio $\le 1.0000$ |
| **Add/Remove Falsification Witness**: Coordinate-wise trimmed sum under add/remove breached by $1.3413\times$ (mixed-owner) and $1.1180\times$ (zero-vector newcomer) | `results/audits/trimmed_sum_add_remove_witness_rev02.json` | `research/benchmarks/witness_trimmed_sum_add_remove.py` | `python3 benchmarks/witness_trimmed_sum_add_remove.py` | Falsification witness |
| **Replace-One Trimming Search**: Search over 128 boundary cases under replace-one confirms max breach factor $1.0000$ | `results/audits/trimmed_mean_replace_one_audit_rev03.json` | `research/benchmarks/audit_trimmed_mean_replace_one.py` | `python3 benchmarks/audit_trimmed_mean_replace_one.py` | Max ratio $1.0000$ |
| **Moving Centre Sensitivity Drift**: Moving anchor gap reaches $3\times$ with pre-clipping and $25\times$ without it over $25$ rounds | `results/audits/dp_adfedadam_counterexamples_rev01.json` | `research/benchmarks/audit_dp_adfedadam_counterexamples.py` | `python3 benchmarks/audit_dp_adfedadam_counterexamples.py` | Adversarial trajectory |
| **Figure 2 (`fig:atlas`)**: Sensitivity vs $N$ for mean ($2C/N$), trimmed mean ($2C/(N-2k)$), and median ($2C$ odd/lower, $C$ even interpolated) | Analytic curves from formulas derived in paper | `paper/generate_figures.py` | `python3 paper/generate_figures.py --check` | Vector PDF figure |
| **Figure 3 (`fig:moving`)**: Measured anchor gap by round vs per-round bound | `results/audits/dp_adfedadam_counterexamples_rev01.json` | `paper/generate_figures.py` | `python3 paper/generate_figures.py --check` | Vector PDF figure |

---

## 3. Claim Checker and Release Ledger (Section 4 & Appendix B / `main.tex`, `appendix_audit.tex`)

| Claim / Element / Macro Family | JSON Record(s) | Harness / Source | Exact Regeneration Command | Notes / Disposition |
|---|---|---|---|---|
| **Planted Defect Suite (Structured Mode)**: 5 of 5 planted defects detected ($1.67\times$ to $20.40\times$ breach); 0 false alarms on 4 sound paths | `results/audits/planted_defect_suite_rev04_structured.json` | `research/benchmarks/planted_defect_suite.py` | `python3 benchmarks/planted_defect_suite.py --out results/audits/planted_defect_suite_rev04_structured.json` | 5 of 5 detected |
| **Planted Defect Suite (Random Mode)**: Ad-hoc random candidate search finds 5 of 5 planted defects ($1.11\times$ to $6.55\times$ breach); 0 false alarms on 4 sound paths | `results/audits/planted_defect_suite_rev04_random.json` | `research/benchmarks/planted_defect_suite.py` | `python3 benchmarks/planted_defect_suite.py --no-structured --out results/audits/planted_defect_suite_rev04_random.json` | 5 of 5 detected |
| **Generic Sensitivity Search**: Unified defect-agnostic search across 5 distribution families finds 3 of 5 defects across 3 random seeds; 0 false alarms on 4 sound paths | `results/audits/generic_search_rev05.json` | `research/benchmarks/generic_witness_search.py` | `python3 benchmarks/generic_witness_search.py --out results/audits/generic_search_rev05.json` | Generic witness search |
| **Table 2 (`tab:planted`)**: Breach factor per defect, witness construction, and detection outcome | `results/audits/planted_defect_suite_rev04_structured.json`, `results/audits/planted_defect_suite_rev04_random.json` | `paper/generate_latex_macros.py` | `python3 paper/generate_latex_macros.py --check` | Summary table |
| **Defect figure (`fig:planted`)**: Breach factor per defect comparing structured vs random mode | `results/audits/planted_defect_suite_rev04_structured.json`, `results/audits/planted_defect_suite_rev04_random.json` | `paper/generate_figures.py` | `python3 paper/generate_figures.py --check` | Vector PDF figure |
| **Probe Noise Sizing**: Admitted robust rule evaluated with axis witness and mixed-owner witness ($\text{ratio} \le 1.00$) | `results/audits/composed_strategy_noise_sizing_rev04.json` | `research/benchmarks/probe_composed_strategy_noise_sizing.py` | `python3 benchmarks/probe_composed_strategy_noise_sizing.py` | Sound path check |

---

## 4. State of Practice Audit: FedML and Other Frameworks (Section 6 / `main.tex`)

| Claim / Element / Macro Family | JSON Record(s) | Harness / Source | Exact Regeneration Command | Notes / Disposition |
|---|---|---|---|---|
| **FedML Sensitivity Breach**: $1.67\times$ ($1.6667\times$) sensitivity breach under coordinate-wise trimmed mean defense with static noise sizing ($N=20, \beta=0.2, C=2.0$) | `results/practice/fedml_composition_check.json` | `research/benchmarks/fedml_composition_check.py` | `python3 benchmarks/fedml_composition_check.py --out results/practice/fedml_composition_check.json` | Composition check |
| **FedML Accounting at Nominal and Effective Sensitivity**: For the single-release reconstruction calibrated at target $\epsilon=0.5$, the improved RDP upper bound rises from $0.3651$ at nominal sensitivity to $0.6435$ at effective sensitivity, a ratio of $1.7626$. The classic bounds are $0.5007$ and $0.8418$. The exact Gaussian values are $0.3233$ and $0.5741$ | `results/practice/fedml_composition_check.json` | `paper/privacy_accounting.py`, `verification/check_accounting.py` | `python3 verification/check_accounting.py --macros /tmp/macros_accounting.tex` | Single round, full participation |
| **FedML Defense Implementation Finding**: `CoordinateWiseTrimmedMeanDefense` sorts whole client updates by reported sample count (`compute_a_score(local_sample_num)`) rather than coordinate-wise | `results/practice/fedml_composition_check.json`, source quotes in `notes/practice/2026-11-16-fedml-composition-result.md` | `research/benchmarks/fedml_composition_check.py` (inspecting `third_party/fedml_03e11dfe`) | `python3 benchmarks/fedml_composition_check.py` | Implementation finding |
| **FLSim Static Sizing**: FLSim sizes noise from clipping norm and total weight (\path{flsim/reducers/dp_round_reducer.py}, line 99); no robust rule | Pinned source review | Code inspection | N/A (Repository source reading) | Code inspection |
| **Flower Accountant Exclusion**: Flower restricts accounted DP to uniform FedAvg at full participation (`flwr/serverapp/strategy/dp_fixed_clipping.py`) | Pinned source review | Code inspection | N/A (Repository source reading) | Code inspection |
| **pfl-research, NVFlare, FATE Audit**: Frameworks contain no robust aggregation rules in aggregation packages | Pinned source review | Code inspection | N/A (Repository source reading) | Code inspection |

---

## 5. Appendices: Population Scaling, Canary Audit, and Exploratory Studies (Appendices B, C, D)

| Claim / Element / Macro Family | JSON Record(s) | Harness / Source | Exact Regeneration Command | Notes / Disposition |
|---|---|---|---|---|
| **Population DP Scaling Study**: DP-FedAvg scaling matrix over population $N \in \{1{,}000, 5{,}000, 10{,}000\}$, sampling rates $q \in \{0.01, 0.05\}$, rounds $T \in \{50, 200\}$, and $\epsilon \in \{1.0, 2.0, 4.0, 8.0, \infty\}$ on CIFAR-10 Dirichlet $\alpha=0.5$ | `results/subsampled-dp/cifar10_probe_poisson_rev06_pass2.json` | `research/benchmarks/run_poisson_population_dp.py` | `python3 benchmarks/run_poisson_population_dp.py --tuning-pass 2 --tune-reference` | Poisson population matrix |
| **Population table (`tab:population_dp_matrix`) & Reference Ceiling**: Matrix of CIFAR-10 test accuracies across population regimes; central non-private Adam ceiling $83.51\%$ | `results/subsampled-dp/cifar10_probe_poisson_rev06_pass2.json` | `paper/generate_latex_macros.py` | `python3 paper/generate_latex_macros.py --check` | Accuracy matrix & ceiling |
| **Canary Privacy Audit (Isotropic)**: Empirical privacy leakage estimates $\hat{\epsilon} \le \epsilon$ consistent with accounting on synthetic data ($N=1{,}000, q=0.05, T=20, 250$ canaries, 5 seeds) | `results/audits/gate_g3_poisson_audit_rev04.json` | `research/benchmarks/audit_gate_g3_sampled_regime.py` | `python3 benchmarks/audit_gate_g3_sampled_regime.py` | Empirical canary audit |
| **Canary table (`tab:isotropic_canary_audit`)**: Canary audit estimates and negative control verdicts ($\div 2, \div 4$ missed, $\div 8$ detected) | `results/audits/gate_g3_poisson_audit_rev04.json` | `paper/generate_latex_macros.py` | `python3 paper/generate_latex_macros.py --check` | Negative control verification |
| **Exploratory Studies (Appendix D / `appendix_exploratory.tex`)**: M2 attack suite without DP, Local vs Central DP comparisons, feature encoders, and distributed DP | `results/capstone/2026-10-06-m2-summary.json`, `results/capstone/2026-10-23-a22-encoders/**`, `results/capstone/2026-10-23-a23-distributed-dp/**` | `paper/generate_exploratory_macros.py` | `python3 paper/generate_exploratory_macros.py --check` | Exploratory appendix tables |

---

## 6. Macro Family Provenance Summary

The paper's numbers, tables, and figures are built from 7 generated LaTeX macro files under paper/latex/:

| Macro File | Generator Script | Macro Count | Paper Sections Using Macros |
|---|---|---|---|
| `paper/latex/macros.tex` | `paper/generate_latex_macros.py` | 101 | `appendix_audit.tex`, `appendix_population.tex`, `figures_defs.tex`, `main.tex` |
| `paper/latex/macros_capstone.tex` | `paper/generate_capstone_macros.py` | 467 | `appendix_exploratory.tex`, `appendix_limits.tex`, `capstone.tex`, `figures_defs.tex`, `main.tex` |
| `paper/latex/macros_c4.tex` | `paper/generate_c4_macros.py` | 461 | `appendix_exploratory.tex`, `appendix_limits.tex`, `appendix_population.tex`, `capstone.tex`, `main.tex` |
| `paper/latex/macros_c5.tex` | `paper/generate_c5_macros.py` | 64 | `appendix_limits.tex`, `capstone.tex` |
| `paper/latex/macros_robust.tex` | `paper/generate_robustness_macros.py` | 113 | `appendix_exploratory.tex`, `appendix_limits.tex`, `capstone.tex` |
| `paper/latex/macros_exploratory.tex` | `paper/generate_exploratory_macros.py` | 311 | `appendix_exploratory.tex` |
| `paper/latex/macros_limits.tex` | `paper/generate_limits_macros.py` | 1150 | `appendix_exploratory.tex`, `appendix_limits.tex`, `capstone.tex`, `main.tex` |

### Backing Records per Macro Family

1. **`paper/latex/macros.tex`** (101 macros): Generated by `paper/generate_latex_macros.py`.
   - Backed by: `results/subsampled-dp/cifar10_probe_poisson_rev06_pass2.json`, `results/audits/gate_g3_poisson_audit_rev04.json`, `results/audits/trimmed_sum_add_remove_witness_rev02.json`, `results/audits/trimmed_mean_replace_one_audit_rev03.json`, `results/audits/dp_adfedadam_counterexamples_rev01.json`, `results/audits/planted_defect_suite_rev04_{structured,random}.json`, `results/practice/fedml_composition_check.json`, `results/audits/generic_search_rev05.json`, `results/atlas/trimmed_mean_bound_check.json`.
2. **`paper/latex/macros_capstone.tex`** (467 macros): Generated by `paper/generate_capstone_macros.py`.
   - Backed by: `results/capstone/2026-10-05-final/final_summary.json`, `results/capstone/2026-10-05-final/main_n80_eps1.json`, `results/capstone/2026-10-05-final/main_n40_eps1.json`, `results/capstone/2026-10-06-engine-verification.json`, `results/capstone/2026-11-16-signflip/final_summary.json`, `results/capstone/2026-11-16-signflip/signflip_main_n80_eps1.json`, `results/capstone/2026-11-16-cifar/final_summary.json`, `results/capstone/2026-11-16-cifar/c3_cifar_main_n80_eps1.json`.
3. **`paper/latex/macros_c4.tex`** (461 macros): Generated by `paper/generate_c4_macros.py`.
   - Backed by: `results/capstone/2026-11-16-c4-price-map/c4_summary.json`.
4. **`paper/latex/macros_c5.tex`** (64 macros): Generated by `paper/generate_c5_macros.py`.
   - Backed by: `results/capstone/2026-11-16-c5-attacks/c5_summary.json`, `results/capstone/2026-11-16-c5-attacks/*.json`.
5. **`paper/latex/macros_robust.tex`** (113 macros): Generated by `paper/generate_robustness_macros.py`.
   - Backed by: `results/capstone/2026-11-16-c4-price-map/c4_summary.json`, `results/capstone/2026-10-05-final/main_n80_eps1.json`, `results/capstone/2026-11-16-signflip/signflip_main_n80_eps1.json`, `results/capstone/2026-11-16-c5-attacks/c5_summary.json`.
6. **`paper/latex/macros_exploratory.tex`** (311 macros): Generated by `paper/generate_exploratory_macros.py`.
   - Backed by: `results/capstone/2026-10-06-m2-summary.json`, `results/capstone/2026-10-23-a22-encoders/encoder-gate-v1/summary.json`, `results/capstone/2026-10-23-a22-encoders/encoder-dp-r2-v1/summary.json`, `results/capstone/2026-10-23-a23-distributed-dp/distributed-dp-r0-v1/summary.json`.
7. **`paper/latex/macros_limits.tex`** (1150 macros): Generated by `paper/generate_limits_macros.py`.
   - Backed by: `results/capstone/2026-11-18-c6-clip-sweep/*.json`, `results/capstone/2026-11-18-c7-attacker-count/*.json`, `results/capstone/2026-11-18-c8-noniid/*.json`, `results/capstone/2026-11-18-c9-fixed-volume/*.json`, `results/capstone/2026-11-18-c10-repeats/*.json`, `results/capstone/2026-11-18-c10-repeats-cifar/*.json`, `results/capstone/2026-11-18-c11-rounds/*.json`, `results/capstone/2026-11-18-c12-noise-matched/*.json`, `results/capstone/2026-11-19-c13b-eval/*/*.json`, `results/capstone/2026-11-19-c14b-eval/*/*.json`, `results/capstone/2026-11-20-c15-unclipped-attacks/*/*.json`, `results/capstone/2026-11-20-c16-adaptive-attack/*.json`, `results/capstone/2026-11-20-c17-adaptive-attack-repeat/*.json`, `results/capstone/2026-11-20-c18-adaptive-attack-large-n/*/*.json`, `results/capstone/2026-11-20-c19-all-attacks-large-n/*/*.json`, `results/capstone/2026-11-21-joint-eps1/analysis.json`, `results/capstone/2026-11-21-c21-trim-aware-attack/analysis.json`.
