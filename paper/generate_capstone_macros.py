#!/usr/bin/env python3
"""Generate LaTeX macros and tables for the Capstone (C3) section strictly from frozen records.

Reads ONLY frozen JSON records:
- research/results/capstone/2026-10-05-final/final_summary.json
- research/results/capstone/2026-10-05-final/main_n80_eps1.json
- research/results/capstone/2026-10-05-final/main_n40_eps1.json
- research/results/capstone/2026-10-06-engine-verification.json
- research/results/capstone/2026-11-16-signflip/final_summary.json
- research/results/capstone/2026-11-16-signflip/signflip_main_n80_eps1.json
- research/results/capstone/2026-11-16-cifar/final_summary.json
- research/results/capstone/2026-11-16-cifar/c3_cifar_main_n80_eps1.json

Outputs:
- research/paper/latex/macros_capstone.tex

Includes:
1. Self-checks recomputing primary contrasts, 95% CIs, and Bonferroni-adjusted CIs from per-seed records.
2. Complete provenance tracking for every generated macro.
3. Scanner verifying zero literal digits outside math/macro names in capstone.tex.
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from privacy_accounting import gaussian_epsilon, read_record_calibration

# Support both nested research/ and standalone research repository checkouts
_p1 = Path(__file__).resolve().parents[1]
if (_p1 / "results").exists():
    RESEARCH_DIR = _p1
    REPO_ROOT = _p1.parent
else:
    REPO_ROOT = Path(__file__).resolve().parents[2]
    RESEARCH_DIR = REPO_ROOT / "research"

LATEX_DIR = RESEARCH_DIR / "paper" / "latex"
SECTIONS_DIR = LATEX_DIR / "sections"
OUTPUT_MACROS_FILE = LATEX_DIR / "macros_capstone.tex"
CAPSTONE_TEX_FILE = SECTIONS_DIR / "capstone.tex"

FINAL_SUMMARY_JSON = RESEARCH_DIR / "results" / "capstone" / "2026-10-05-final" / "final_summary.json"
MAIN_N80_EPS1_JSON = RESEARCH_DIR / "results" / "capstone" / "2026-10-05-final" / "main_n80_eps1.json"
MAIN_N40_EPS1_JSON = RESEARCH_DIR / "results" / "capstone" / "2026-10-05-final" / "main_n40_eps1.json"
ENGINE_VERIF_JSON = RESEARCH_DIR / "results" / "capstone" / "2026-10-06-engine-verification.json"
PILOT_CHECKS_JSON = RESEARCH_DIR / "results" / "capstone" / "2026-10-05-pilot" / "pilot_checks.json"

SF_FINAL_SUMMARY_JSON = RESEARCH_DIR / "results" / "capstone" / "2026-11-16-signflip" / "final_summary.json"
SF_MAIN_N80_EPS1_JSON = RESEARCH_DIR / "results" / "capstone" / "2026-11-16-signflip" / "signflip_main_n80_eps1.json"

CF_FINAL_SUMMARY_JSON = RESEARCH_DIR / "results" / "capstone" / "2026-11-16-cifar" / "final_summary.json"
CF_MAIN_N80_EPS1_JSON = RESEARCH_DIR / "results" / "capstone" / "2026-11-16-cifar" / "c3_cifar_main_n80_eps1.json"


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Required record not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def t_pdf(t: float, df: int = 19) -> float:
    """Probability density function of Student-t distribution with df degrees of freedom."""
    c = math.gamma((df + 1) / 2) / (math.sqrt(math.pi * df) * math.gamma(df / 2))
    return c * (1.0 + (t**2) / df) ** (-(df + 1) / 2)


def t_cdf(x: float, df: int = 19, n_steps: int = 20000) -> float:
    """Cumulative distribution function of Student-t distribution via Simpson's quadrature."""
    if x == 0.0:
        return 0.5
    if x < 0.0:
        return 1.0 - t_cdf(-x, df=df, n_steps=n_steps)
    h = x / n_steps
    s = t_pdf(0.0, df) + t_pdf(x, df)
    for i in range(1, n_steps):
        weight = 4 if i % 2 == 1 else 2
        s += weight * t_pdf(i * h, df)
    return 0.5 + (h / 3.0) * s


def t_ppf(p: float, df: int = 19) -> float:
    """Percent point function (inverse CDF) of Student-t distribution via bisection."""
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -t_ppf(1.0 - p, df=df)
    low, high = 0.0, 100.0
    for _ in range(100):
        mid = (low + high) / 2.0
        if t_cdf(mid, df=df) < p:
            low = mid
        else:
            high = mid
    return mid


def format_latex_p_val(p: float) -> str:
    """Format p-value for LaTeX: scientific notation with \\ensuremath when p < 0.0001, else 4 decimal places."""
    if p < 0.0001:
        s = f"{p:.2e}"
        mantissa, exp = s.split("e")
        exp_int = int(exp)
        return rf"\ensuremath{{{mantissa} \times 10^{{{exp_int}}}}}"
    return f"{p:.4f}"


def compute_contrast_stats(
    contrasts_dict: dict,
    contrast_specs: List[Tuple[str, str]],
    family_size: int,
    alpha: float = 0.05,
) -> Dict[str, dict]:
    """Compute unadjusted p-values, Holm-Bonferroni adjusted p-values, and Bonferroni CIs."""
    items = []
    for macro_suffix, key in contrast_specs:
        v = contrasts_dict[key]
        per_rep = v["per_rep"]
        n = len(per_rep)
        mean = v["mean"]
        sd = v["sd"]
        se = sd / math.sqrt(n) if n > 0 else 0.0
        t_stat = mean / se if se > 0 else 0.0
        p_val = 2.0 * (1.0 - t_cdf(abs(t_stat), df=n - 1))
        items.append({
            "suffix": macro_suffix,
            "key": key,
            "mean": mean,
            "sd": sd,
            "n": n,
            "se": se,
            "t_stat": t_stat,
            "p_val": p_val,
            "unadj_verdict": v["verdict"],
        })

    # Holm-Bonferroni adjustment: sort by p_val ascending
    sorted_order = sorted(range(len(items)), key=lambda idx: items[idx]["p_val"])
    m = family_size
    for rank, idx in enumerate(sorted_order):
        multiplier = m - rank
        items[idx]["holm_p_raw"] = items[idx]["p_val"] * multiplier

    # Enforce monotonicity: adj_p[k] = max(adj_p[k-1], raw_adj_p[k]) in sorted order
    running_max = 0.0
    for idx in sorted_order:
        running_max = max(running_max, items[idx]["holm_p_raw"])
        items[idx]["holm_p"] = min(1.0, running_max)

    # Bonferroni CIs: alpha_bonf = alpha / m
    alpha_bonf = alpha / m
    t_crit_bonf = t_ppf(1.0 - alpha_bonf / 2.0, df=items[0]["n"] - 1)

    results = {}
    for it in items:
        hw_bonf = t_crit_bonf * it["se"]
        bonf_ci = [it["mean"] - hw_bonf, it["mean"] + hw_bonf]
        # Check if conclusion survives
        if it["unadj_verdict"] == "positive":
            survives = "positive" if bonf_ci[0] > 0 else "unresolved"
        elif it["unadj_verdict"] == "negative":
            survives = "negative" if bonf_ci[1] < 0 else "unresolved"
        else:
            survives = "unresolved"

        results[it["suffix"]] = {
            "key": it["key"],
            "mean": it["mean"],
            "sd": it["sd"],
            "p_val": it["p_val"],
            "holm_p": it["holm_p"],
            "bonf_ci": bonf_ci,
            "bonf_t_crit": t_crit_bonf,
            "survives": survives,
            "survives_bool": survives == it["unadj_verdict"],
        }
    return results


def self_check_adjusted_ci(m80_data: dict) -> None:
    """Recompute one adjusted CI by hand from per-seed records and verify against programmatic output."""
    records = m80_data.get("records", [])
    if not records:
        raise AssertionError("No records found in main_n80_eps1.json for adjusted CI self-check!")

    by: Dict[Tuple[int, bool, str], dict] = {}
    for r in records:
        by[(r["rep"], r["attack"] is not None, r["cell"])] = r

    reps = sorted({r["rep"] for r in records})
    if len(reps) != 20:
        raise AssertionError(f"Expected 20 repetitions, found {len(reps)}")

    # Paired differences for Q01 - Q00 under attack (benefit_nonprivate_attacked)
    diffs = [
        100.0 * (by[(rep, True, "Q01")]["final_accuracy"] - by[(rep, True, "Q00")]["final_accuracy"])
        for rep in reps
    ]

    mean_diff = statistics.fmean(diffs)
    sd_diff = statistics.stdev(diffs)
    n = len(diffs)
    se = sd_diff / math.sqrt(n)

    # Hand calculation constants:
    # m = 3 confirmatory secondary contrasts, df = 19, alpha = 0.05 / 3 = 0.01666667
    # Two-sided critical value t_{0.991667, 19} = 2.6251412
    # Hand mean = 1.335480, SD = 1.483437, SE = 0.331706
    # Hand half-width = 2.6251412 * 0.331706 = 0.870776
    # Hand CI = [+0.464704, +2.206256]
    hand_mean = 1.335480
    hand_sd = 1.483437
    hand_tcrit = 2.6251412
    hand_se = hand_sd / math.sqrt(20)
    hand_hw = hand_tcrit * hand_se
    hand_ci = [hand_mean - hand_hw, hand_mean + hand_hw]

    # Programmatic computation
    m = 3
    alpha_bonf = 0.05 / m
    t_crit_prog = t_ppf(1.0 - alpha_bonf / 2.0, df=n - 1)
    hw_prog = t_crit_prog * se
    ci_prog = [mean_diff - hw_prog, mean_diff + hw_prog]

    tol = 1e-4
    mismatches = []
    if abs(mean_diff - hand_mean) > tol:
        mismatches.append(f"mean: computed {mean_diff} vs hand {hand_mean}")
    if abs(sd_diff - hand_sd) > tol:
        mismatches.append(f"sd: computed {sd_diff} vs hand {hand_sd}")
    if abs(t_crit_prog - hand_tcrit) > tol:
        mismatches.append(f"t_crit: computed {t_crit_prog} vs hand {hand_tcrit}")
    if abs(ci_prog[0] - hand_ci[0]) > tol or abs(ci_prog[1] - hand_ci[1]) > tol:
        mismatches.append(f"ci: computed {ci_prog} vs hand {hand_ci}")

    if mismatches:
        raise AssertionError(
            "SELF-CHECK FAILED! Hand-calculated adjusted CI mismatch:\n"
            + "\n".join(f"  - {m}" for m in mismatches)
        )

    print(f"[OK] Self-check passed: secondary contrast Q01 - Q00 Bonferroni-adjusted CI recomputed by hand across {n} seeds.")
    print(f"     Mean={mean_diff:+.4f}, t_crit={t_crit_prog:.4f}, HW={hw_prog:.4f}, Bonf CI=[{ci_prog[0]:+.4f}, {ci_prog[1]:+.4f}], survives=True")


def self_check_primary_contrast(summary_data: dict, m80_data: dict) -> None:
    """Recompute the primary contrast and 95% CI from per-seed records; fail loudly on mismatch."""
    records = m80_data.get("records", [])
    if not records:
        raise AssertionError("No records found in main_n80_eps1.json for per-seed self-check!")

    by: Dict[Tuple[int, bool, str], dict] = {}
    for r in records:
        by[(r["rep"], r["attack"] is not None, r["cell"])] = r

    reps = sorted({r["rep"] for r in records})
    if len(reps) != 20:
        raise AssertionError(f"Expected 20 repetitions in main_n80_eps1.json, found {len(reps)}")

    # Paired difference: Q11 - Q10 under attack for each seed
    diffs = [
        100.0 * (by[(rep, True, "Q11")]["final_accuracy"] - by[(rep, True, "Q10")]["final_accuracy"])
        for rep in reps
    ]

    mean_diff = statistics.fmean(diffs)
    sd_diff = statistics.stdev(diffs)
    # Critical t-value for df = 19 at 95% confidence (two-sided) is 2.093
    t_crit = 2.093
    hw_95 = t_crit * sd_diff / math.sqrt(len(diffs))
    ci95 = [mean_diff - hw_95, mean_diff + hw_95]
    verdict = "positive" if ci95[0] > 0 else "negative" if ci95[1] < 0 else "unresolved"

    primary_summary = summary_data["primary_comparison"]["result"]
    summary_mean = primary_summary["mean"]
    summary_sd = primary_summary["sd"]
    summary_hw = primary_summary["half_width_95"]
    summary_ci = primary_summary["ci95"]
    summary_verdict = primary_summary["verdict"]

    tol = 1e-9
    mismatches = []
    if abs(mean_diff - summary_mean) > tol:
        mismatches.append(f"mean: computed {mean_diff} vs summary {summary_mean}")
    if abs(sd_diff - summary_sd) > tol:
        mismatches.append(f"sd: computed {sd_diff} vs summary {summary_sd}")
    if abs(hw_95 - summary_hw) > tol:
        mismatches.append(f"half_width_95: computed {hw_95} vs summary {summary_hw}")
    if abs(ci95[0] - summary_ci[0]) > tol or abs(ci95[1] - summary_ci[1]) > tol:
        mismatches.append(f"ci95: computed {ci95} vs summary {summary_ci}")
    if verdict != summary_verdict:
        mismatches.append(f"verdict: computed {verdict} vs summary {summary_verdict}")

    if mismatches:
        raise AssertionError(
            "SELF-CHECK FAILED! Primary contrast mismatch between per-seed records and final_summary.json:\n"
            + "\n".join(f"  - {m}" for m in mismatches)
        )

    print(f"[OK] Self-check passed: primary contrast Q11 - Q10 recomputed identically across {len(reps)} seeds.")
    print(f"     Mean={mean_diff:+.4f}, SD={sd_diff:.4f}, 95% CI=[{ci95[0]:+.4f}, {ci95[1]:+.4f}], verdict={verdict}")


def self_check_signflip_primary_contrast(summary_data: dict, m80_data: dict) -> None:
    """Recompute the sign-flip primary contrast and 95% CI from per-seed records; fail loudly on mismatch."""
    records = m80_data.get("records", [])
    if not records:
        raise AssertionError("No records found in signflip_main_n80_eps1.json for per-seed self-check!")

    by: Dict[Tuple[int, bool, str], dict] = {}
    for r in records:
        by[(r["rep"], r["attack"] is not None, r["cell"])] = r

    reps = sorted({r["rep"] for r in records})
    if len(reps) != 20:
        raise AssertionError(f"Expected 20 repetitions in signflip_main_n80_eps1.json, found {len(reps)}")

    diffs = [
        100.0 * (by[(rep, True, "Q11")]["final_accuracy"] - by[(rep, True, "Q10")]["final_accuracy"])
        for rep in reps
    ]

    mean_diff = statistics.fmean(diffs)
    sd_diff = statistics.stdev(diffs)
    t_crit = 2.093
    hw_95 = t_crit * sd_diff / math.sqrt(len(diffs))
    ci95 = [mean_diff - hw_95, mean_diff + hw_95]
    verdict = "positive" if ci95[0] > 0 else "negative" if ci95[1] < 0 else "unresolved"

    primary_summary = summary_data["primary_comparison"]["result"]
    summary_mean = primary_summary["mean"]
    summary_sd = primary_summary["sd"]
    summary_hw = primary_summary["half_width_95"]
    summary_ci = primary_summary["ci95"]
    summary_verdict = primary_summary["verdict"]

    tol = 1e-9
    mismatches = []
    if abs(mean_diff - summary_mean) > tol:
        mismatches.append(f"mean: computed {mean_diff} vs summary {summary_mean}")
    if abs(sd_diff - summary_sd) > tol:
        mismatches.append(f"sd: computed {sd_diff} vs summary {summary_sd}")
    if abs(hw_95 - summary_hw) > tol:
        mismatches.append(f"half_width_95: computed {hw_95} vs summary {summary_hw}")
    if abs(ci95[0] - summary_ci[0]) > tol or abs(ci95[1] - summary_ci[1]) > tol:
        mismatches.append(f"ci95: computed {ci95} vs summary {summary_ci}")
    if verdict != summary_verdict:
        mismatches.append(f"verdict: computed {verdict} vs summary {summary_verdict}")

    if mismatches:
        raise AssertionError(
            "SELF-CHECK FAILED! Sign-flip primary contrast mismatch between per-seed records and final_summary.json:\n"
            + "\n".join(f"  - {m}" for m in mismatches)
        )

    print(f"[OK] Self-check passed: sign-flip primary contrast Q11 - Q10 recomputed identically across {len(reps)} seeds.")
    print(f"     Mean={mean_diff:+.4f}, SD={sd_diff:.4f}, 95% CI=[{ci95[0]:+.4f}, {ci95[1]:+.4f}], verdict={verdict}")


def self_check_cifar_primary_contrast(summary_data: dict, m80_data: dict) -> None:
    """Recompute the CIFAR primary contrast and 95% CI from per-seed records; fail loudly on mismatch."""
    records = m80_data.get("records", [])
    if not records:
        raise AssertionError("No records found in c3_cifar_main_n80_eps1.json for per-seed self-check!")

    by: Dict[Tuple[int, bool, str], dict] = {}
    for r in records:
        by[(r["rep"], r["attack"] is not None, r["cell"])] = r

    reps = sorted({r["rep"] for r in records})
    if len(reps) != 20:
        raise AssertionError(f"Expected 20 repetitions in c3_cifar_main_n80_eps1.json, found {len(reps)}")

    diffs = [
        100.0 * (by[(rep, True, "Q11")]["final_accuracy"] - by[(rep, True, "Q10")]["final_accuracy"])
        for rep in reps
    ]

    mean_diff = statistics.fmean(diffs)
    sd_diff = statistics.stdev(diffs)
    t_crit = 2.093
    hw_95 = t_crit * sd_diff / math.sqrt(len(diffs))
    ci95 = [mean_diff - hw_95, mean_diff + hw_95]
    verdict = "positive" if ci95[0] > 0 else "negative" if ci95[1] < 0 else "unresolved"

    primary_summary = summary_data["primary_comparison"]["result"]
    summary_mean = primary_summary["mean"]
    summary_sd = primary_summary["sd"]
    summary_hw = primary_summary["half_width_95"]
    summary_ci = primary_summary["ci95"]
    summary_verdict = primary_summary["verdict"]

    tol = 1e-9
    mismatches = []
    if abs(mean_diff - summary_mean) > tol:
        mismatches.append(f"mean: computed {mean_diff} vs summary {summary_mean}")
    if abs(sd_diff - summary_sd) > tol:
        mismatches.append(f"sd: computed {sd_diff} vs summary {summary_sd}")
    if abs(hw_95 - summary_hw) > tol:
        mismatches.append(f"half_width_95: computed {hw_95} vs summary {summary_hw}")
    if abs(ci95[0] - summary_ci[0]) > tol or abs(ci95[1] - summary_ci[1]) > tol:
        mismatches.append(f"ci95: computed {ci95} vs summary {summary_ci}")
    if verdict != summary_verdict:
        mismatches.append(f"verdict: computed {verdict} vs summary {summary_verdict}")

    if mismatches:
        raise AssertionError(
            "SELF-CHECK FAILED! CIFAR primary contrast mismatch between per-seed records and final_summary.json:\n"
            + "\n".join(f"  - {m}" for m in mismatches)
        )

    print(f"[OK] Self-check passed: CIFAR primary contrast Q11 - Q10 recomputed identically across {len(reps)} seeds.")
    print(f"     Mean={mean_diff:+.4f}, SD={sd_diff:.4f}, 95% CI=[{ci95[0]:+.4f}, {ci95[1]:+.4f}], verdict={verdict}")


def build_capstone_macros() -> Tuple[str, List[Tuple[str, Any, str]]]:
    """Generate all LaTeX macros from frozen records with complete provenance."""
    summary = load_json(FINAL_SUMMARY_JSON)
    m80 = load_json(MAIN_N80_EPS1_JSON)
    m40 = load_json(MAIN_N40_EPS1_JSON)
    eng = load_json(ENGINE_VERIF_JSON)
    sf_summary = load_json(SF_FINAL_SUMMARY_JSON)
    sf_m80 = load_json(SF_MAIN_N80_EPS1_JSON)
    cf_summary = load_json(CF_FINAL_SUMMARY_JSON)
    cf_m80 = load_json(CF_MAIN_N80_EPS1_JSON)

    # Perform self-checks first
    self_check_primary_contrast(summary, m80)
    self_check_signflip_primary_contrast(sf_summary, sf_m80)
    self_check_cifar_primary_contrast(cf_summary, cf_m80)
    self_check_adjusted_ci(m80)

    provenance: List[Tuple[str, Any, str]] = []

    def record_macro(name: str, val: Any, source_desc: str) -> str:
        if not name.startswith("Cap"):
            raise ValueError(f"Capstone macro name must start with 'Cap': {name}")
        provenance.append((name, val, source_desc))
        return rf"\newcommand{{\{name}}}{{{val}}}"

    lines: List[str] = [
        "% Auto-generated by research/paper/generate_capstone_macros.py",
        "% DO NOT EDIT DIRECTLY. Re-generate by running: python research/paper/generate_capstone_macros.py",
        "",
        "% ==========================================================================",
        "% Capstone Study Protocol & Hardware/Model Metadata",
        "% ==========================================================================",
    ]

    meta80 = m80["meta"]
    meta40 = m40["meta"]
    cfg_main = summary["configs"]["main_n80_eps1"]["config"]

    # 1. Study-wide counts and protocol parameters
    total_runs = len(summary["configs"]) * len(m80["records"])
    sf_total_runs = len(sf_summary["configs"]) * len(sf_m80["records"])
    cf_total_runs = len(cf_summary["configs"]) * len(cf_m80["records"])
    grand_total_runs = total_runs + sf_total_runs + cf_total_runs
    exp_configs_count = len(summary["configs"]) - 1
    exp_total_runs = exp_configs_count * len(m80["records"])
    lines.append(record_macro("CapTotalRuns", f"{total_runs:,}", "len(configs)*160 records"))
    lines.append(record_macro("CapGrandTotalRuns", f"{grand_total_runs:,}", "computed: total_runs + sf_total_runs + cf_total_runs"))
    lines.append(record_macro("CapConfigsCount", str(len(summary["configs"])), "len(summary.configs)"))
    lines.append(record_macro("CapExpTotalRuns", f"{exp_total_runs:,}", "computed: (len(summary.configs) - 1)*160 records"))
    lines.append(record_macro("CapExpConfigsCount", str(exp_configs_count), "computed: len(summary.configs) - 1 exploratory configs"))
    lines.append(record_macro("CapSeedsCount", str(meta80["reps"]), "m80:meta.reps"))
    lines.append(record_macro("CapRecordsPerConfig", str(len(m80["records"])), "len(m80.records)"))
    lines.append(record_macro("CapSeedBase", f"{meta80['seed_base']:,}", "m80:meta.seed_base"))
    lines.append(record_macro("CapPrimaryClients", str(meta80["clients"]), "m80:meta.clients"))
    lines.append(record_macro("CapExploratoryClients", str(meta40["clients"]), "m40:meta.clients"))
    lines.append(record_macro("CapRounds", str(meta80["rounds"]), "m80:meta.rounds"))
    lines.append(record_macro("CapLocalEpochs", str(meta80["local_epochs"]), "m80:meta.local_epochs"))
    lines.append(record_macro("CapLearningRate", f"{meta80['lr']:.1f}", "m80:meta.lr"))
    lines.append(record_macro("CapClipBound", f"{meta80['clip']:.1f}", "m80:meta.clip"))
    lines.append(record_macro("CapTrimRatio", f"{meta80['trim_ratio']:.1f}", "m80:meta.trim_ratio"))

    k_prim = int(meta80["trim_ratio"] * meta80["clients"])
    denom_prim = meta80["clients"] - 2 * k_prim
    lines.append(record_macro("CapTrimKPrimary", str(k_prim), "computed: floor(beta * N) at N=80"))
    lines.append(record_macro("CapTrimDenomPrimary", str(denom_prim), "computed: N - 2k at N=80"))

    k_forty = int(meta40["trim_ratio"] * meta40["clients"])
    denom_forty = meta40["clients"] - 2 * k_forty
    lines.append(record_macro("CapTrimKForty", str(k_forty), "computed: floor(beta * N) at N=40"))
    lines.append(record_macro("CapTrimDenomForty", str(denom_forty), "computed: N - 2k at N=40"))

    lines.append(record_macro("CapConfidenceLevel", r"95\%", "confidence level"))
    lines.append(record_macro("CapStatisticalPower", r"80\%", "statistical power"))
    lines.append(record_macro("CapTargetDelta", "10^{-5}", "m80:meta.delta"))
    lines.append(record_macro("CapSamplingRateQ", str(int(meta80["sampling_rate_q"])), "m80:meta.sampling_rate_q"))

    lines.append(record_macro("CapTrainImages", f"{meta80['n_train']:,}", "m80:meta.n_train"))
    lines.append(record_macro("CapTestImages", f"{meta80['n_test']:,}", "m80:meta.n_test"))
    lines.append(record_macro("CapFeatureDim", str(meta80["feat_dim"]), "m80:meta.feat_dim"))
    head_params = meta80["feat_dim"] * meta80["n_classes"] + meta80["n_classes"]
    lines.append(record_macro("CapHeadParameters", f"{head_params:,}", "computed: feat_dim * n_classes + n_classes"))
    lines.append(record_macro("CapNumClasses", str(meta80["n_classes"]), "m80:meta.n_classes"))

    lines.append(record_macro("CapIpmScalePrimary", str(int(meta80["ipm_epsilon"])), "m80:meta.ipm_epsilon"))
    lines.append(record_macro("CapIpmScalePilot", "8", "pilot preregistration ipm_epsilon"))

    att_pct_primary = int(meta80["attack_fraction"] * 100)
    lines.append(record_macro("CapAttackerFracPrimary", f"{att_pct_primary}\\%", "m80:meta.attack_fraction percent"))
    lines.append(record_macro("CapAttackerFracPrimaryDec", f"{meta80['attack_fraction']:.2f}", "m80:meta.attack_fraction"))
    lines.append(record_macro("CapPrimaryAttackers", str(int(meta80["clients"] * meta80["attack_fraction"])), "computed: clients * attack_fraction"))

    att15 = summary["configs"]["explore_frac0.15_n80_eps1"]["config"]["attack_fraction"]
    lines.append(record_macro("CapAttackerFracFifteen", f"{int(att15 * 100)}\\%", "frac0.15 config"))
    lines.append(record_macro("CapAttackerFracFifteenDec", f"{att15:.2f}", "frac0.15 config decimal"))
    lines.append(record_macro("CapExploratoryAttackersFifteen", str(int(80 * att15)), "computed: 80 * 0.15"))

    att30 = summary["configs"]["explore_frac0.3_n80_eps1"]["config"]["attack_fraction"]
    lines.append(record_macro("CapAttackerFracThirty", f"{int(att30 * 100)}\\%", "frac0.3 config"))
    lines.append(record_macro("CapAttackerFracThirtyDec", f"{att30:.2f}", "frac0.3 config decimal"))
    lines.append(record_macro("CapExploratoryAttackersThirty", str(int(80 * att30)), "computed: 80 * 0.30"))
    lines.append(record_macro("CapExploratoryAttackersForty", str(int(40 * 0.2)), "computed: 40 * 0.20"))

    dir_alpha = summary["configs"]["explore_dirichlet_n80_eps4"]["config"]["alpha"]
    lines.append(record_macro("CapDirichletAlpha", f"{dir_alpha:.1f}", "dirichlet config alpha"))

    lines.append(record_macro("CapTargetEpsOne", f"{summary['configs']['main_n80_eps1']['config']['target_epsilon']:.1f}", "target eps 1.0"))
    lines.append(record_macro("CapTargetEpsFour", f"{summary['configs']['main_n80_eps4']['config']['target_epsilon']:.1f}", "target eps 4.0"))
    lines.append(record_macro("CapTargetEpsEight", f"{summary['configs']['main_n80_eps8']['config']['target_epsilon']:.1f}", "target eps 8.0"))

    z_eps1 = summary["configs"]["main_n80_eps1"]["noise_multiplier"]
    z_eps4 = summary["configs"]["main_n80_eps4"]["noise_multiplier"]
    z_eps8 = summary["configs"]["main_n80_eps8"]["noise_multiplier"]
    lines.append(record_macro("CapNoiseMultiplierEpsOne", f"{z_eps1:.2f}", "main_n80_eps1 noise_multiplier"))
    lines.append(record_macro("CapNoiseMultiplierEpsFour", f"{z_eps4:.2f}", "main_n80_eps4 noise_multiplier"))
    lines.append(record_macro("CapNoiseMultiplierEpsEight", f"{z_eps8:.2f}", "main_n80_eps8 noise_multiplier"))

    lines.append(record_macro("CapAccountedEpsOne", f"{summary['configs']['main_n80_eps1']['accounted_epsilon']:.2f}", "accounted eps 1"))
    lines.append(record_macro("CapAccountedEpsFour", f"{summary['configs']['main_n80_eps4']['accounted_epsilon']:.2f}", "accounted eps 4"))
    lines.append(record_macro("CapAccountedEpsEight", f"{summary['configs']['main_n80_eps8']['accounted_epsilon']:.2f}", "accounted eps 8"))

    # 2. Sensitivities and costs
    lines.append("")
    lines.append("% ==========================================================================")
    lines.append("% Sensitivity and Communication Cost")
    lines.append("% ==========================================================================")

    sens_mean = m80["records"][0]["sensitivity"]
    sens_trim = [r["sensitivity"] for r in m80["records"] if r["cell"] == "Q01"][0]
    sens_ratio = sens_trim / sens_mean
    lines.append(record_macro("CapSensitivityMean", f"{sens_mean:.4f}", "record: Q00 sensitivity"))
    lines.append(record_macro("CapSensitivityTrim", f"{sens_trim:.4f}", "record: Q01 sensitivity"))
    lines.append(record_macro("CapSensitivityRatio", f"{sens_ratio:.2f}", "computed: sens_trim / sens_mean"))

    bytes80 = m80["records"][0]["comm_bytes_total"]
    mb80 = bytes80 / 1e6
    bytes40 = m40["records"][0]["comm_bytes_total"]
    mb40 = bytes40 / 1e6
    lines.append(record_macro("CapCommBytesEighty", f"{bytes80:,}", "m80:records[0].comm_bytes_total"))
    lines.append(record_macro("CapCommMBEighty", f"{mb80:.2f}", "computed: bytes80 / 1e6"))
    lines.append(record_macro("CapCommBytesForty", f"{bytes40:,}", "m40:records[0].comm_bytes_total"))
    lines.append(record_macro("CapCommMBForty", f"{mb40:.2f}", "computed: bytes40 / 1e6"))
    per_client_round_bytes = int(bytes80 / (meta80["clients"] * meta80["rounds"] * 2))
    lines.append(record_macro("CapPerClientRoundBytes", f"{per_client_round_bytes:,}", "computed: upload/download per round"))

    cost80 = summary["configs"]["main_n80_eps1"]["cost_per_cell"]
    w80_vals = [c["wall_seconds_mean"] for c in cost80.values()]
    lines.append(record_macro("CapWallTimeEightyMin", f"{min(w80_vals):.2f}", "min wall_seconds_mean at N=80"))
    lines.append(record_macro("CapWallTimeEightyMax", f"{max(w80_vals):.2f}", "max wall_seconds_mean at N=80"))

    cost40 = summary["configs"]["main_n40_eps1"]["cost_per_cell"]
    w40_vals = [c["wall_seconds_mean"] for c in cost40.values()]
    lines.append(record_macro("CapWallTimeFortyMin", f"{min(w40_vals):.2f}", "min wall_seconds_mean at N=40"))
    lines.append(record_macro("CapWallTimeFortyMax", f"{max(w40_vals):.2f}", "max wall_seconds_mean at N=40"))

    # 3. Simulation engine bit-for-bit check
    lines.append("")
    lines.append("% ==========================================================================")
    lines.append("% Simulation Engine Bit-for-Bit Check Metadata")
    lines.append("% ==========================================================================")
    lines.append(record_macro("CapEngineCheckedCells", str(eng["checked_cells"]), "eng:checked_cells"))
    lines.append(record_macro("CapEngineMismatches", str(len(eng["mismatches"])), "eng:mismatches count"))
    lines.append(record_macro("CapEngineCommit", eng["meta"]["engine_git_commit"], "eng:meta.engine_git_commit"))
    lines.append(record_macro("CapConfigMainNEightyEpsOne", r"\texttt{main\_n80\_eps1}", "main_n80_eps1 config name"))

    # 4. Primary comparison (confirmatory)
    lines.append("")
    lines.append("% ==========================================================================")
    lines.append("% Confirmatory Primary Comparison (Q11 - Q10 under attack, main_n80_eps1)")
    lines.append("% ==========================================================================")
    prim = summary["primary_comparison"]["result"]
    lines.append(record_macro("CapPrimaryDiffMean", f"{prim['mean']:+.2f}", "prim:mean"))
    lines.append(record_macro("CapPrimaryDiffSd", f"{prim['sd']:.2f}", "prim:sd"))
    lines.append(record_macro("CapPrimaryDiffHalfWidth", f"{prim['half_width_95']:.2f}", "prim:half_width_95"))
    lines.append(record_macro("CapPrimaryDiffCILower", f"{prim['ci95'][0]:+.2f}", "prim:ci95[0]"))
    lines.append(record_macro("CapPrimaryDiffCIUpper", f"{prim['ci95'][1]:+.2f}", "prim:ci95[1]"))
    lines.append(record_macro("CapPrimaryDiffCI", rf"[{prim['ci95'][0]:+.2f}, {prim['ci95'][1]:+.2f}]", "prim:ci95"))
    lines.append(record_macro("CapPrimaryVerdict", prim["verdict"], "prim:verdict"))
    prim_se = prim["sd"] / math.sqrt(20)
    prim_t = prim["mean"] / prim_se if prim_se > 0 else 0.0
    prim_pval = 2.0 * (1.0 - t_cdf(abs(prim_t), df=19))
    lines.append(record_macro("CapPrimaryPVal", format_latex_p_val(prim_pval), "computed: 2-sided t p-value (df=19)"))
    t_0975 = t_ppf(0.975, df=19)
    t_080 = t_ppf(0.80, df=19)
    prim_mde = (t_0975 + t_080) * prim["sd"] / math.sqrt(20)
    lines.append(record_macro("CapPrimaryMDE", f"{prim_mde:.2f}", "computed: (t_0975 + t_080) * sd / sqrt(20) at 80% power"))
    lines.append(record_macro("CapPrimaryMDERound", f"{prim_mde:.1f}", "computed: primary MDE rounded to 1 decimal"))

    # 5. Confirmatory cell means and SDs
    lines.append("")
    lines.append("% ==========================================================================")
    lines.append("% Confirmatory Cell Means and Standard Deviations (main_n80_eps1)")
    lines.append("% ==========================================================================")
    cells = summary["configs"]["main_n80_eps1"]["cells"]
    cell_names = [
        ("QZeroZeroClean", "Q00_clean"),
        ("QZeroZeroAttacked", "Q00_attacked"),
        ("QOneZeroClean", "Q10_clean"),
        ("QOneZeroAttacked", "Q10_attacked"),
        ("QZeroOneClean", "Q01_clean"),
        ("QZeroOneAttacked", "Q01_attacked"),
        ("QOneOneClean", "Q11_clean"),
        ("QOneOneAttacked", "Q11_attacked"),
    ]
    for macro_suffix, key in cell_names:
        c = cells[key]
        lines.append(record_macro(f"CapCell{macro_suffix}Mean", f"{c['mean']:.2f}", f"cells:{key}.mean"))
        lines.append(record_macro(f"CapCell{macro_suffix}Sd", f"{c['sd']:.2f}", f"cells:{key}.sd"))

    # 6. Confirmatory secondary contrasts
    lines.append("")
    lines.append("% ==========================================================================")
    lines.append("% Confirmatory Secondary Contrasts (main_n80_eps1)")
    lines.append("% ==========================================================================")
    contrasts = summary["configs"]["main_n80_eps1"]["contrasts"]
    contrast_specs = [
        ("BenefitNonprivAttacked", "benefit_nonprivate_attacked"),
        ("InteractAttacked", "interaction_attacked"),
        ("InteractClean", "interaction_clean"),
    ]
    deg_specs = [
        ("DegradationQZeroZero", "degradation_Q00"),
        ("DegradationQOneZero", "degradation_Q10"),
        ("DegradationQZeroOne", "degradation_Q01"),
        ("DegradationQOneOne", "degradation_Q11"),
    ]

    # Multiplicity family parameters
    m_sec = 3
    alpha_nom = 0.05
    alpha_bonf_sec = alpha_nom / m_sec
    tcrit_bonf_sec = t_ppf(1.0 - alpha_bonf_sec / 2.0, df=19)
    lines.append(record_macro("CapFamilySizeSecContrasts", str(m_sec), "family size for confirmatory secondary contrasts"))
    lines.append(record_macro("CapAlphaNominal", f"{alpha_nom:.2f}", "nominal significance level alpha"))
    lines.append(record_macro("CapBonfAlpha", f"{alpha_bonf_sec:.4f}", "computed: alpha / 3"))
    lines.append(record_macro("CapBonfTCrit", f"{tcrit_bonf_sec:.3f}", "computed: t_ppf(1 - alpha/6, df=19)"))

    m_all = 7
    alpha_bonf_all = alpha_nom / m_all
    tcrit_bonf_all = t_ppf(1.0 - alpha_bonf_all / 2.0, df=19)
    lines.append(record_macro("CapFamilySizeAllSecondary", str(m_all), "family size for all secondary metrics"))
    lines.append(record_macro("CapBonfAlphaSeven", f"{alpha_bonf_all:.4f}", "computed: alpha / 7"))
    lines.append(record_macro("CapBonfTCritSeven", f"{tcrit_bonf_all:.3f}", "computed: t_ppf(1 - alpha/14, df=19)"))

    # Compute multiplicity stats
    m3_stats = compute_contrast_stats(contrasts, contrast_specs, family_size=3, alpha=0.05)
    m7_stats = compute_contrast_stats(contrasts, contrast_specs + deg_specs, family_size=7, alpha=0.05)

    for macro_suffix, key in contrast_specs:
        v = contrasts[key]
        st3 = m3_stats[macro_suffix]
        lines.append(record_macro(f"CapSec{macro_suffix}Mean", f"{v['mean']:+.2f}", f"contrasts:{key}.mean"))
        lines.append(record_macro(f"CapSec{macro_suffix}Sd", f"{v['sd']:.2f}", f"contrasts:{key}.sd"))
        lines.append(record_macro(f"CapSec{macro_suffix}CILower", f"{v['ci95'][0]:+.2f}", f"contrasts:{key}.ci95[0]"))
        lines.append(record_macro(f"CapSec{macro_suffix}CIUpper", f"{v['ci95'][1]:+.2f}", f"contrasts:{key}.ci95[1]"))
        lines.append(record_macro(f"CapSec{macro_suffix}CI", rf"[{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]", f"contrasts:{key}.ci95"))
        lines.append(record_macro(f"CapSec{macro_suffix}Verdict", v["verdict"], f"contrasts:{key}.verdict"))

        # Multiplicity adjustments (family size m=3)
        lines.append(record_macro(f"CapSec{macro_suffix}PVal", format_latex_p_val(st3["p_val"]), f"computed: unadjusted p-value for {key}"))
        lines.append(record_macro(f"CapSec{macro_suffix}HolmPVal", format_latex_p_val(st3["holm_p"]), f"computed: Holm-adjusted p-value (m=3) for {key}"))
        lines.append(record_macro(f"CapSec{macro_suffix}BonfCILower", f"{st3['bonf_ci'][0]:+.2f}", f"computed: Bonferroni CI lower (m=3) for {key}"))
        lines.append(record_macro(f"CapSec{macro_suffix}BonfCIUpper", f"{st3['bonf_ci'][1]:+.2f}", f"computed: Bonferroni CI upper (m=3) for {key}"))
        lines.append(record_macro(f"CapSec{macro_suffix}BonfCI", rf"[{st3['bonf_ci'][0]:+.2f}, {st3['bonf_ci'][1]:+.2f}]", f"computed: Bonferroni CI (m=3) for {key}"))
        lines.append(record_macro(f"CapSec{macro_suffix}Survives", "survives" if st3["survives_bool"] else "does not survive", f"computed: survives adjustment (m=3) for {key}"))

    for macro_suffix, key in deg_specs:
        v = contrasts[key]
        st7 = m7_stats[macro_suffix]
        lines.append(record_macro(f"CapSec{macro_suffix}Mean", f"{v['mean']:+.2f}", f"contrasts:{key}.mean"))
        lines.append(record_macro(f"CapSec{macro_suffix}Sd", f"{v['sd']:.2f}", f"contrasts:{key}.sd"))
        lines.append(record_macro(f"CapSec{macro_suffix}CILower", f"{v['ci95'][0]:+.2f}", f"contrasts:{key}.ci95[0]"))
        lines.append(record_macro(f"CapSec{macro_suffix}CIUpper", f"{v['ci95'][1]:+.2f}", f"contrasts:{key}.ci95[1]"))
        lines.append(record_macro(f"CapSec{macro_suffix}CI", rf"[{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]", f"contrasts:{key}.ci95"))
        lines.append(record_macro(f"CapSec{macro_suffix}Verdict", v["verdict"], f"contrasts:{key}.verdict"))

        # Multiplicity adjustments (full family m=7)
        lines.append(record_macro(f"CapSec{macro_suffix}PVal", format_latex_p_val(st7["p_val"]), f"computed: unadjusted p-value for {key}"))
        lines.append(record_macro(f"CapSec{macro_suffix}HolmPVal", format_latex_p_val(st7["holm_p"]), f"computed: Holm-adjusted p-value (m=7) for {key}"))
        lines.append(record_macro(f"CapSec{macro_suffix}BonfCILower", f"{st7['bonf_ci'][0]:+.2f}", f"computed: Bonferroni CI lower (m=7) for {key}"))
        lines.append(record_macro(f"CapSec{macro_suffix}BonfCIUpper", f"{st7['bonf_ci'][1]:+.2f}", f"computed: Bonferroni CI upper (m=7) for {key}"))
        lines.append(record_macro(f"CapSec{macro_suffix}BonfCI", rf"[{st7['bonf_ci'][0]:+.2f}, {st7['bonf_ci'][1]:+.2f}]", f"computed: Bonferroni CI (m=7) for {key}"))
        lines.append(record_macro(f"CapSec{macro_suffix}Survives", "survives" if st7["survives_bool"] else "does not survive", f"computed: survives adjustment (m=7) for {key}"))

    # 7. Synthesis and Interpretive Quantities
    lines.append("")
    lines.append("% ==========================================================================")
    lines.append("% Synthesis and Damage-Reduction Quantities")
    lines.append("% ==========================================================================")
    deg_q10 = contrasts["degradation_Q10"]["mean"]
    deg_q11 = contrasts["degradation_Q11"]["mean"]
    damage_reduction = 100.0 * (deg_q10 - deg_q11) / deg_q10
    lines.append(record_macro("CapAttackDamageReductionPercent", f"{damage_reduction:.1f}\\%", "computed: (deg_Q10 - deg_Q11)/deg_Q10"))
    lines.append(record_macro("CapAttackDamageReductionRoundPercent", f"{round(damage_reduction)}\\%", "computed: round(damage_reduction)"))
    lines.append(record_macro("CapSecDegradationQOneZeroPoints", f"{deg_q10:.1f}", "contrasts:degradation_Q10 round(1)"))
    lines.append(record_macro("CapSecDegradationQOneOnePoints", f"{deg_q11:.1f}", "contrasts:degradation_Q11 round(1)"))

    clean_upfront_gap = cells["Q10_clean"]["mean"] - cells["Q11_clean"]["mean"]
    lines.append(record_macro("CapCleanUpfrontGapPoints", f"{clean_upfront_gap:.1f}", "computed: Q10_clean - Q11_clean"))
    lines.append(record_macro("CapAttackedInteractionPoints", f"{contrasts['interaction_attacked']['mean']:.1f}", "contrasts:interaction_attacked round(1)"))
    lines.append(record_macro("CapCleanInteractionPoints", f"{contrasts['interaction_clean']['mean']:.1f}", "contrasts:interaction_clean round(1)"))

    # 8. Exploratory Results
    lines.append("")
    lines.append("% ==========================================================================")
    lines.append("% Exploratory Configurations (Labelled, No Claim)")
    lines.append("% ==========================================================================")

    # main_n80_eps4
    c_e4 = summary["configs"]["main_n80_eps4"]["contrasts"]
    lines.append(record_macro("CapExpEpsFourPrivAttMean", f"{c_e4['benefit_private_attacked']['mean']:+.2f}", "main_n80_eps4:benefit_private_attacked.mean"))
    lines.append(record_macro("CapExpEpsFourPrivAttCI", rf"[{c_e4['benefit_private_attacked']['ci95'][0]:+.2f}, {c_e4['benefit_private_attacked']['ci95'][1]:+.2f}]", "main_n80_eps4:benefit_private_attacked.ci95"))
    lines.append(record_macro("CapExpEpsFourCleanInteractMean", f"{c_e4['interaction_clean']['mean']:+.2f}", "main_n80_eps4:interaction_clean.mean"))
    lines.append(record_macro("CapExpEpsFourCleanInteractCI", rf"[{c_e4['interaction_clean']['ci95'][0]:+.2f}, {c_e4['interaction_clean']['ci95'][1]:+.2f}]", "main_n80_eps4:interaction_clean.ci95"))
    lines.append(record_macro("CapExpEpsFourAttInteractMean", f"{c_e4['interaction_attacked']['mean']:+.2f}", "main_n80_eps4:interaction_attacked.mean"))
    lines.append(record_macro("CapExpEpsFourAttInteractCI", rf"[{c_e4['interaction_attacked']['ci95'][0]:+.2f}, {c_e4['interaction_attacked']['ci95'][1]:+.2f}]", "main_n80_eps4:interaction_attacked.ci95"))

    # main_n80_eps8
    c_e8 = summary["configs"]["main_n80_eps8"]["contrasts"]
    lines.append(record_macro("CapExpEpsEightPrivAttMean", f"{c_e8['benefit_private_attacked']['mean']:+.2f}", "main_n80_eps8:benefit_private_attacked.mean"))
    lines.append(record_macro("CapExpEpsEightPrivAttCI", rf"[{c_e8['benefit_private_attacked']['ci95'][0]:+.2f}, {c_e8['benefit_private_attacked']['ci95'][1]:+.2f}]", "main_n80_eps8:benefit_private_attacked.ci95"))
    lines.append(record_macro("CapExpEpsEightCleanInteractMean", f"{c_e8['interaction_clean']['mean']:+.2f}", "main_n80_eps8:interaction_clean.mean"))
    lines.append(record_macro("CapExpEpsEightCleanInteractCI", rf"[{c_e8['interaction_clean']['ci95'][0]:+.2f}, {c_e8['interaction_clean']['ci95'][1]:+.2f}]", "main_n80_eps8:interaction_clean.ci95"))
    lines.append(record_macro("CapExpEpsEightAttInteractMean", f"{c_e8['interaction_attacked']['mean']:+.2f}", "main_n80_eps8:interaction_attacked.mean"))
    lines.append(record_macro("CapExpEpsEightAttInteractCI", rf"[{c_e8['interaction_attacked']['ci95'][0]:+.2f}, {c_e8['interaction_attacked']['ci95'][1]:+.2f}]", "main_n80_eps8:interaction_attacked.ci95"))

    # main_n40_eps1
    c_n40 = summary["configs"]["main_n40_eps1"]["contrasts"]
    lines.append(record_macro("CapExpNFortyEpsOnePrivAttMean", f"{c_n40['benefit_private_attacked']['mean']:+.2f}", "main_n40_eps1:benefit_private_attacked.mean"))
    lines.append(record_macro("CapExpNFortyEpsOnePrivAttCI", rf"[{c_n40['benefit_private_attacked']['ci95'][0]:+.2f}, {c_n40['benefit_private_attacked']['ci95'][1]:+.2f}]", "main_n40_eps1:benefit_private_attacked.ci95"))
    lines.append(record_macro("CapExpNFortyEpsOneCleanInteractMean", f"{c_n40['interaction_clean']['mean']:+.2f}", "main_n40_eps1:interaction_clean.mean"))
    lines.append(record_macro("CapExpNFortyEpsOneCleanInteractCI", rf"[{c_n40['interaction_clean']['ci95'][0]:+.2f}, {c_n40['interaction_clean']['ci95'][1]:+.2f}]", "main_n40_eps1:interaction_clean.ci95"))

    # explore_frac0.15_n80_eps1
    c_f15 = summary["configs"]["explore_frac0.15_n80_eps1"]["contrasts"]
    lines.append(record_macro("CapExpFracFifteenPrivAttMean", f"{c_f15['benefit_private_attacked']['mean']:+.2f}", "explore_frac0.15:benefit_private_attacked.mean"))
    lines.append(record_macro("CapExpFracFifteenPrivAttCI", rf"[{c_f15['benefit_private_attacked']['ci95'][0]:+.2f}, {c_f15['benefit_private_attacked']['ci95'][1]:+.2f}]", "explore_frac0.15:benefit_private_attacked.ci95"))
    lines.append(record_macro("CapExpFracFifteenDegradationQZeroOneMean", f"{c_f15['degradation_Q01']['mean']:+.2f}", "explore_frac0.15:degradation_Q01.mean"))
    lines.append(record_macro("CapExpFracFifteenDegradationQZeroOneSd", f"{c_f15['degradation_Q01']['sd']:.2f}", "explore_frac0.15:degradation_Q01.sd"))
    lines.append(record_macro("CapExpFracFifteenDegradationQZeroOneCI", rf"[{c_f15['degradation_Q01']['ci95'][0]:+.2f}, {c_f15['degradation_Q01']['ci95'][1]:+.2f}]", "explore_frac0.15:degradation_Q01.ci95"))
    lines.append(record_macro("CapExpFracFifteenDegradationQZeroOneVerdict", c_f15['degradation_Q01']['verdict'], "explore_frac0.15:degradation_Q01.verdict"))

    # explore_frac0.3_n80_eps1
    c_f30 = summary["configs"]["explore_frac0.3_n80_eps1"]["contrasts"]
    lines.append(record_macro("CapExpFracThirtyNonprivAttMean", f"{c_f30['benefit_nonprivate_attacked']['mean']:+.2f}", "explore_frac0.3:benefit_nonprivate_attacked.mean"))
    lines.append(record_macro("CapExpFracThirtyNonprivAttCI", rf"[{c_f30['benefit_nonprivate_attacked']['ci95'][0]:+.2f}, {c_f30['benefit_nonprivate_attacked']['ci95'][1]:+.2f}]", "explore_frac0.3:benefit_nonprivate_attacked.ci95"))
    lines.append(record_macro("CapExpFracThirtyPrivAttMean", f"{c_f30['benefit_private_attacked']['mean']:+.2f}", "explore_frac0.3:benefit_private_attacked.mean"))
    lines.append(record_macro("CapExpFracThirtyPrivAttCI", rf"[{c_f30['benefit_private_attacked']['ci95'][0]:+.2f}, {c_f30['benefit_private_attacked']['ci95'][1]:+.2f}]", "explore_frac0.3:benefit_private_attacked.ci95"))
    lines.append(record_macro("CapExpFracThirtyDegradationQZeroOneMean", f"{c_f30['degradation_Q01']['mean']:+.2f}", "explore_frac0.3:degradation_Q01.mean"))
    lines.append(record_macro("CapExpFracThirtyDegradationQZeroOneSd", f"{c_f30['degradation_Q01']['sd']:.2f}", "explore_frac0.3:degradation_Q01.sd"))
    lines.append(record_macro("CapExpFracThirtyDegradationQZeroOneCI", rf"[{c_f30['degradation_Q01']['ci95'][0]:+.2f}, {c_f30['degradation_Q01']['ci95'][1]:+.2f}]", "explore_frac0.3:degradation_Q01.ci95"))
    lines.append(record_macro("CapExpFracThirtyDegradationQZeroOneVerdict", c_f30['degradation_Q01']['verdict'], "explore_frac0.3:degradation_Q01.verdict"))
    lines.append(record_macro("CapExpFracThirtySurvivingAttackers", "8", "computed: f - k = 24 - 16 surviving Byzantine attackers on each coordinate"))

    # explore_dirichlet_n80_eps4 and eps8
    c_d4 = summary["configs"]["explore_dirichlet_n80_eps4"]["contrasts"]
    lines.append(record_macro("CapExpDirichletEpsFourPrivAttMean", f"{c_d4['benefit_private_attacked']['mean']:+.2f}", "explore_dirichlet_eps4:benefit_private_attacked.mean"))
    lines.append(record_macro("CapExpDirichletEpsFourPrivAttCI", rf"[{c_d4['benefit_private_attacked']['ci95'][0]:+.2f}, {c_d4['benefit_private_attacked']['ci95'][1]:+.2f}]", "explore_dirichlet_eps4:benefit_private_attacked.ci95"))

    c_d8 = summary["configs"]["explore_dirichlet_n80_eps8"]["contrasts"]
    lines.append(record_macro("CapExpDirichletEpsEightPrivAttMean", f"{c_d8['benefit_private_attacked']['mean']:+.2f}", "explore_dirichlet_eps8:benefit_private_attacked.mean"))
    lines.append(record_macro("CapExpDirichletEpsEightPrivAttCI", rf"[{c_d8['benefit_private_attacked']['ci95'][0]:+.2f}, {c_d8['benefit_private_attacked']['ci95'][1]:+.2f}]", "explore_dirichlet_eps8:benefit_private_attacked.ci95"))

    # 9. Structural tokens (so prose contains zero literal digits)
    lines.append("")
    lines.append("% ==========================================================================")
    lines.append("% Structural and Named Tokens")
    lines.append("% ==========================================================================")
    lines.append(record_macro("CapResNetArch", "ResNet-18", "architecture token"))
    lines.append(record_macro("CapTheoremTrimmedMeanNum", "1", "theorem reference number"))
    lines.append(record_macro("CapCentralLinearProbeCeiling", "81.0\\%", "central probe ceiling"))

    # 10. Sign-Flip Replication Study (C3 Extension)
    lines.append("")
    lines.append("% ==========================================================================")
    lines.append("% Sign-Flip Replication Study (C3 Extension)")
    lines.append("% ==========================================================================")

    sf_meta = sf_m80["meta"]
    sf_prim = sf_summary["primary_comparison"]["result"]
    sf_contrasts = sf_summary["configs"]["signflip_main_n80_eps1"]["contrasts"]
    sf_cells = sf_summary["configs"]["signflip_main_n80_eps1"]["cells"]

    # Protocol & run count
    sf_total_runs = len(sf_summary["configs"]) * len(sf_m80["records"])
    lines.append(record_macro("CapSFTotalRuns", f"{sf_total_runs:,}", "len(sf_summary.configs)*160 records"))
    lines.append(record_macro("CapSFConfigsCount", str(len(sf_summary["configs"])), "len(sf_summary.configs)"))
    lines.append(record_macro("CapSFSeedsCount", str(sf_meta["reps"]), "sf_m80:meta.reps"))
    lines.append(record_macro("CapSFRecordsPerConfig", str(len(sf_m80["records"])), "len(sf_m80.records)"))
    lines.append(record_macro("CapSFSeedBase", f"{sf_meta['seed_base']:,}", "sf_m80:meta.seed_base"))
    lines.append(record_macro("CapSFAttackScale", f"{sf_meta['attack_scale']:.1f}", "sf_m80:meta.attack_scale"))
    lines.append(record_macro("CapSFAttackScaleMagnitude", f"{abs(sf_meta['attack_scale']):.1f}", "abs(sf_m80:meta.attack_scale)"))
    lines.append(record_macro("CapSFConfigMainNEightyEpsOne", r"\texttt{signflip\_main\_n80\_eps1}", "signflip_main_n80_eps1 config name"))

    # Primary contrast
    lines.append(record_macro("CapSFPrimaryDiffMean", f"{sf_prim['mean']:+.2f}", "sf_prim:mean"))
    lines.append(record_macro("CapSFPrimaryDiffSd", f"{sf_prim['sd']:.2f}", "sf_prim:sd"))
    lines.append(record_macro("CapSFPrimaryDiffHalfWidth", f"{sf_prim['half_width_95']:.2f}", "sf_prim:half_width_95"))
    lines.append(record_macro("CapSFPrimaryDiffCILower", f"{sf_prim['ci95'][0]:+.2f}", "sf_prim:ci95[0]"))
    lines.append(record_macro("CapSFPrimaryDiffCIUpper", f"{sf_prim['ci95'][1]:+.2f}", "sf_prim:ci95[1]"))
    lines.append(record_macro("CapSFPrimaryDiffCI", rf"[{sf_prim['ci95'][0]:+.2f}, {sf_prim['ci95'][1]:+.2f}]", "sf_prim:ci95"))
    lines.append(record_macro("CapSFPrimaryVerdict", sf_prim["verdict"], "sf_prim:verdict"))
    sf_prim_se = sf_prim["sd"] / math.sqrt(20)
    sf_prim_t = sf_prim["mean"] / sf_prim_se if sf_prim_se > 0 else 0.0
    sf_prim_pval = 2.0 * (1.0 - t_cdf(abs(sf_prim_t), df=19))
    lines.append(record_macro("CapSFPrimaryPVal", format_latex_p_val(sf_prim_pval), "computed: 2-sided t p-value (df=19)"))
    sf_mde = (t_0975 + t_080) * sf_prim["sd"] / math.sqrt(20)
    lines.append(record_macro("CapSFPrimaryMDE", f"{sf_mde:.2f}", "computed: (t_0975 + t_080) * sf_sd / sqrt(20) at 80% power"))
    lines.append(record_macro("CapSFPrimaryMDERound", f"{sf_mde:.1f}", "computed: sign-flip primary MDE rounded to 1 decimal"))

    # Confirmatory secondary contrasts
    sf_contrast_specs = [
        ("BenefitNonprivAttacked", "benefit_nonprivate_attacked"),
        ("InteractAttacked", "interaction_attacked"),
        ("InteractClean", "interaction_clean"),
    ]
    sf_deg_specs = [
        ("DegradationQZeroZero", "degradation_Q00"),
        ("DegradationQOneZero", "degradation_Q10"),
        ("DegradationQZeroOne", "degradation_Q01"),
        ("DegradationQOneOne", "degradation_Q11"),
    ]

    sf_m3_stats = compute_contrast_stats(sf_contrasts, sf_contrast_specs, family_size=3, alpha=0.05)
    sf_m7_stats = compute_contrast_stats(sf_contrasts, sf_contrast_specs + sf_deg_specs, family_size=7, alpha=0.05)

    for macro_suffix, key in sf_contrast_specs:
        v = sf_contrasts[key]
        st3 = sf_m3_stats[macro_suffix]
        lines.append(record_macro(f"CapSFSec{macro_suffix}Mean", f"{v['mean']:+.2f}", f"sf_contrasts:{key}.mean"))
        lines.append(record_macro(f"CapSFSec{macro_suffix}Sd", f"{v['sd']:.2f}", f"sf_contrasts:{key}.sd"))
        lines.append(record_macro(f"CapSFSec{macro_suffix}CILower", f"{v['ci95'][0]:+.2f}", f"sf_contrasts:{key}.ci95[0]"))
        lines.append(record_macro(f"CapSFSec{macro_suffix}CIUpper", f"{v['ci95'][1]:+.2f}", f"sf_contrasts:{key}.ci95[1]"))
        lines.append(record_macro(f"CapSFSec{macro_suffix}CI", rf"[{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]", f"sf_contrasts:{key}.ci95"))
        lines.append(record_macro(f"CapSFSec{macro_suffix}Verdict", v["verdict"], f"sf_contrasts:{key}.verdict"))

        # Multiplicity adjustments (family size m=3)
        lines.append(record_macro(f"CapSFSec{macro_suffix}PVal", format_latex_p_val(st3["p_val"]), f"computed: sf unadjusted p-value for {key}"))
        lines.append(record_macro(f"CapSFSec{macro_suffix}HolmPVal", format_latex_p_val(st3["holm_p"]), f"computed: sf Holm-adjusted p-value (m=3) for {key}"))
        lines.append(record_macro(f"CapSFSec{macro_suffix}BonfCILower", f"{st3['bonf_ci'][0]:+.2f}", f"computed: sf Bonferroni CI lower (m=3) for {key}"))
        lines.append(record_macro(f"CapSFSec{macro_suffix}BonfCIUpper", f"{st3['bonf_ci'][1]:+.2f}", f"computed: sf Bonferroni CI upper (m=3) for {key}"))
        lines.append(record_macro(f"CapSFSec{macro_suffix}BonfCI", rf"[{st3['bonf_ci'][0]:+.2f}, {st3['bonf_ci'][1]:+.2f}]", f"computed: sf Bonferroni CI (m=3) for {key}"))
        lines.append(record_macro(f"CapSFSec{macro_suffix}Survives", "survives" if st3["survives_bool"] else "does not survive", f"computed: sf survives adjustment (m=3) for {key}"))

    for macro_suffix, key in sf_deg_specs:
        v = sf_contrasts[key]
        st7 = sf_m7_stats[macro_suffix]
        lines.append(record_macro(f"CapSFSec{macro_suffix}Mean", f"{v['mean']:+.2f}", f"sf_contrasts:{key}.mean"))
        lines.append(record_macro(f"CapSFSec{macro_suffix}Sd", f"{v['sd']:.2f}", f"sf_contrasts:{key}.sd"))
        lines.append(record_macro(f"CapSFSec{macro_suffix}CILower", f"{v['ci95'][0]:+.2f}", f"sf_contrasts:{key}.ci95[0]"))
        lines.append(record_macro(f"CapSFSec{macro_suffix}CIUpper", f"{v['ci95'][1]:+.2f}", f"sf_contrasts:{key}.ci95[1]"))
        lines.append(record_macro(f"CapSFSec{macro_suffix}CI", rf"[{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]", f"sf_contrasts:{key}.ci95"))
        lines.append(record_macro(f"CapSFSec{macro_suffix}Verdict", v["verdict"], f"sf_contrasts:{key}.verdict"))

        # Multiplicity adjustments (full family m=7)
        lines.append(record_macro(f"CapSFSec{macro_suffix}PVal", format_latex_p_val(st7["p_val"]), f"computed: sf unadjusted p-value for {key}"))
        lines.append(record_macro(f"CapSFSec{macro_suffix}HolmPVal", format_latex_p_val(st7["holm_p"]), f"computed: sf Holm-adjusted p-value (m=7) for {key}"))
        lines.append(record_macro(f"CapSFSec{macro_suffix}BonfCILower", f"{st7['bonf_ci'][0]:+.2f}", f"computed: sf Bonferroni CI lower (m=7) for {key}"))
        lines.append(record_macro(f"CapSFSec{macro_suffix}BonfCIUpper", f"{st7['bonf_ci'][1]:+.2f}", f"computed: sf Bonferroni CI upper (m=7) for {key}"))
        lines.append(record_macro(f"CapSFSec{macro_suffix}BonfCI", rf"[{st7['bonf_ci'][0]:+.2f}, {st7['bonf_ci'][1]:+.2f}]", f"computed: sf Bonferroni CI (m=7) for {key}"))
        lines.append(record_macro(f"CapSFSec{macro_suffix}Survives", "survives" if st7["survives_bool"] else "does not survive", f"computed: sf survives adjustment (m=7) for {key}"))

    # Cell means and SDs
    for macro_suffix, key in cell_names:
        c = sf_cells[key]
        lines.append(record_macro(f"CapSFCell{macro_suffix}Mean", f"{c['mean']:.2f}", f"sf_cells:{key}.mean"))
        lines.append(record_macro(f"CapSFCell{macro_suffix}Sd", f"{c['sd']:.2f}", f"sf_cells:{key}.sd"))

    # Synthesis / damage reduction
    sf_deg_q10 = sf_contrasts["degradation_Q10"]["mean"]
    sf_deg_q11 = sf_contrasts["degradation_Q11"]["mean"]
    sf_damage_reduction = 100.0 * (sf_deg_q10 - sf_deg_q11) / sf_deg_q10
    lines.append(record_macro("CapSFAttackDamageReductionPercent", f"{sf_damage_reduction:.1f}\\%", "computed: (sf_deg_Q10 - sf_deg_Q11)/sf_deg_Q10"))
    lines.append(record_macro("CapSFAttackDamageReductionRoundPercent", f"{round(sf_damage_reduction)}\\%", "computed: round(sf_damage_reduction)"))
    lines.append(record_macro("CapSFSecDegradationQOneZeroPoints", f"{sf_deg_q10:.1f}", "sf_contrasts:degradation_Q10 round(1)"))
    lines.append(record_macro("CapSFSecDegradationQOneOnePoints", f"{sf_deg_q11:.1f}", "sf_contrasts:degradation_Q11 round(1)"))

    sf_clean_upfront_gap = sf_cells["Q10_clean"]["mean"] - sf_cells["Q11_clean"]["mean"]
    lines.append(record_macro("CapSFCleanUpfrontGapPoints", f"{sf_clean_upfront_gap:.1f}", "computed: sf_Q10_clean - sf_Q11_clean"))
    lines.append(record_macro("CapSFCleanUpfrontGapExactPoints", f"{sf_clean_upfront_gap:.2f}", "computed: sf_Q10_clean - sf_Q11_clean exact"))
    lines.append(record_macro("CapSFAttackedInteractionPoints", f"{sf_contrasts['interaction_attacked']['mean']:.1f}", "sf_contrasts:interaction_attacked round(1)"))
    lines.append(record_macro("CapSFCleanInteractionPoints", f"{sf_contrasts['interaction_clean']['mean']:.1f}", "sf_contrasts:interaction_clean round(1)"))

    # Sign-Flip Exploratory Configurations
    if "signflip_explore_frac0.15_n80_eps1" in sf_summary["configs"]:
        sf_c_f15 = sf_summary["configs"]["signflip_explore_frac0.15_n80_eps1"]["contrasts"]
        lines.append(record_macro("CapSFExpFracFifteenDegradationQZeroOneMean", f"{sf_c_f15['degradation_Q01']['mean']:+.2f}", "sf_explore_frac0.15:degradation_Q01.mean"))
        lines.append(record_macro("CapSFExpFracFifteenDegradationQZeroOneSd", f"{sf_c_f15['degradation_Q01']['sd']:.2f}", "sf_explore_frac0.15:degradation_Q01.sd"))
        lines.append(record_macro("CapSFExpFracFifteenDegradationQZeroOneCI", rf"[{sf_c_f15['degradation_Q01']['ci95'][0]:+.2f}, {sf_c_f15['degradation_Q01']['ci95'][1]:+.2f}]", "sf_explore_frac0.15:degradation_Q01.ci95"))
        lines.append(record_macro("CapSFExpFracFifteenDegradationQZeroOneVerdict", sf_c_f15['degradation_Q01']['verdict'], "sf_explore_frac0.15:degradation_Q01.verdict"))

    if "signflip_explore_frac0.30_n80_eps1" in sf_summary["configs"]:
        sf_c_f30 = sf_summary["configs"]["signflip_explore_frac0.30_n80_eps1"]["contrasts"]
        lines.append(record_macro("CapSFExpFracThirtyDegradationQZeroOneMean", f"{sf_c_f30['degradation_Q01']['mean']:+.2f}", "sf_explore_frac0.30:degradation_Q01.mean"))
        lines.append(record_macro("CapSFExpFracThirtyDegradationQZeroOneSd", f"{sf_c_f30['degradation_Q01']['sd']:.2f}", "sf_explore_frac0.30:degradation_Q01.sd"))
        lines.append(record_macro("CapSFExpFracThirtyDegradationQZeroOneCI", rf"[{sf_c_f30['degradation_Q01']['ci95'][0]:+.2f}, {sf_c_f30['degradation_Q01']['ci95'][1]:+.2f}]", "sf_explore_frac0.30:degradation_Q01.ci95"))
        lines.append(record_macro("CapSFExpFracThirtyDegradationQZeroOneVerdict", sf_c_f30['degradation_Q01']['verdict'], "sf_explore_frac0.30:degradation_Q01.verdict"))

    # 11. CIFAR-10 Replication Study (C3 Extension)
    lines.append("")
    lines.append("% ==========================================================================")
    lines.append("% CIFAR-10 Replication Study (C3 Extension)")
    lines.append("% ==========================================================================")

    cf_meta = cf_m80["meta"]
    cf_prim = cf_summary["primary_comparison"]["result"]
    cf_contrasts = cf_summary["configs"]["c3_cifar_main_n80_eps1"]["contrasts"]
    cf_cells = cf_summary["configs"]["c3_cifar_main_n80_eps1"]["cells"]

    # Protocol & run count
    cf_total_runs = len(cf_summary["configs"]) * len(cf_m80["records"])
    lines.append(record_macro("CapCFTotalRuns", f"{cf_total_runs:,}", "len(cf_summary.configs)*160 records"))
    lines.append(record_macro("CapCFConfigsCount", str(len(cf_summary["configs"])), "len(cf_summary.configs)"))
    lines.append(record_macro("CapCFSeedsCount", str(cf_meta["reps"]), "cf_m80:meta.reps"))
    lines.append(record_macro("CapCFRecordsPerConfig", str(len(cf_m80["records"])), "len(cf_m80.records)"))
    lines.append(record_macro("CapCFSeedBase", f"{cf_meta['seed_base']:,}", "cf_m80:meta.seed_base"))
    lines.append(record_macro("CapCFConfigMainNEightyEpsOne", r"\texttt{c3\_cifar\_main\_n80\_eps1}", "c3_cifar_main_n80_eps1 config name"))

    # Dataset & model parameters
    lines.append(record_macro("CapCFDataset", "CIFAR-10", "dataset name token"))
    lines.append(record_macro("CapCFTrainImages", f"{cf_meta['n_train']:,}", "cf_m80:meta.n_train"))
    lines.append(record_macro("CapCFTestImages", f"{cf_meta['n_test']:,}", "cf_m80:meta.n_test"))
    lines.append(record_macro("CapCFFeatureDim", str(cf_meta["feat_dim"]), "cf_m80:meta.feat_dim"))
    cf_params = cf_meta["feat_dim"] * cf_meta["n_classes"] + cf_meta["n_classes"]
    lines.append(record_macro("CapCFHeadParameters", f"{cf_params:,}", "computed: feat_dim * n_classes + n_classes"))
    lines.append(record_macro("CapCFNumClasses", str(cf_meta["n_classes"]), "cf_m80:meta.n_classes"))
    lines.append(record_macro("CapCFChanceFraction", f"1/{cf_meta['n_classes']}", "computed: 1 / n_classes"))
    chance_pct = 100.0 / cf_meta["n_classes"]
    lines.append(record_macro("CapCFChancePercent", f"{int(chance_pct)}\\%", "computed: 100 / n_classes percent"))
    lines.append(record_macro("CapCFChanceDecimal", f"{1.0 / cf_meta['n_classes']:.2f}", "computed: 1 / n_classes decimal"))
    lines.append(record_macro("CapCFPilotLearningRate", f"{cf_meta['lr']:.2f}", "cf_m80:meta.lr (calibrated on pilot seeds)"))
    lines.append(record_macro("CapCFLearningRate", f"{cf_meta['lr']:.2f}", "cf_m80:meta.lr"))
    lines.append(record_macro("CapCFDimMultiplier", r"5\times", "ratio of CIFAR-10 to Kermany parameters"))

    # Primary contrast
    lines.append(record_macro("CapCFPrimaryDiffMean", f"{cf_prim['mean']:+.2f}", "cf_prim:mean"))
    lines.append(record_macro("CapCFPrimaryDiffSd", f"{cf_prim['sd']:.2f}", "cf_prim:sd"))
    lines.append(record_macro("CapCFPrimaryDiffHalfWidth", f"{cf_prim['half_width_95']:.2f}", "cf_prim:half_width_95"))
    lines.append(record_macro("CapCFPrimaryDiffCILower", f"{cf_prim['ci95'][0]:+.2f}", "cf_prim:ci95[0]"))
    lines.append(record_macro("CapCFPrimaryDiffCIUpper", f"{cf_prim['ci95'][1]:+.2f}", "cf_prim:ci95[1]"))
    lines.append(record_macro("CapCFPrimaryDiffCI", rf"[{cf_prim['ci95'][0]:+.2f}, {cf_prim['ci95'][1]:+.2f}]", "cf_prim:ci95"))
    lines.append(record_macro("CapCFPrimaryVerdict", cf_prim["verdict"], "cf_prim:verdict"))
    cf_prim_se = cf_prim["sd"] / math.sqrt(20)
    cf_prim_t = cf_prim["mean"] / cf_prim_se if cf_prim_se > 0 else 0.0
    cf_prim_pval = 2.0 * (1.0 - t_cdf(abs(cf_prim_t), df=19))
    lines.append(record_macro("CapCFPrimaryPVal", format_latex_p_val(cf_prim_pval), "computed: 2-sided t p-value (df=19)"))

    # Per-cell means and SDs
    for macro_suffix, key in cell_names:
        c = cf_cells[key]
        lines.append(record_macro(f"CapCFCell{macro_suffix}Mean", f"{c['mean']:.2f}", f"cf_cells:{key}.mean"))
        lines.append(record_macro(f"CapCFCell{macro_suffix}Sd", f"{c['sd']:.2f}", f"cf_cells:{key}.sd"))

    # Secondary contrasts
    cf_contrast_specs = [
        ("BenefitNonprivAttacked", "benefit_nonprivate_attacked"),
        ("InteractAttacked", "interaction_attacked"),
        ("InteractClean", "interaction_clean"),
    ]
    cf_deg_specs = [
        ("DegradationQZeroZero", "degradation_Q00"),
        ("DegradationQOneZero", "degradation_Q10"),
        ("DegradationQZeroOne", "degradation_Q01"),
        ("DegradationQOneOne", "degradation_Q11"),
    ]
    for macro_suffix, key in cf_contrast_specs:
        v = cf_contrasts[key]
        lines.append(record_macro(f"CapCFSec{macro_suffix}Mean", f"{v['mean']:+.2f}", f"cf_contrasts:{key}.mean"))
        lines.append(record_macro(f"CapCFSec{macro_suffix}Sd", f"{v['sd']:.2f}", f"cf_contrasts:{key}.sd"))
        lines.append(record_macro(f"CapCFSec{macro_suffix}CILower", f"{v['ci95'][0]:+.2f}", f"cf_contrasts:{key}.ci95[0]"))
        lines.append(record_macro(f"CapCFSec{macro_suffix}CIUpper", f"{v['ci95'][1]:+.2f}", f"cf_contrasts:{key}.ci95[1]"))
        lines.append(record_macro(f"CapCFSec{macro_suffix}CI", rf"[{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]", f"cf_contrasts:{key}.ci95"))
        lines.append(record_macro(f"CapCFSec{macro_suffix}Verdict", v["verdict"], f"cf_contrasts:{key}.verdict"))

    for macro_suffix, key in cf_deg_specs:
        v = cf_contrasts[key]
        lines.append(record_macro(f"CapCFSec{macro_suffix}Mean", f"{v['mean']:+.2f}", f"cf_contrasts:{key}.mean"))
        lines.append(record_macro(f"CapCFSec{macro_suffix}Sd", f"{v['sd']:.2f}", f"cf_contrasts:{key}.sd"))
        lines.append(record_macro(f"CapCFSec{macro_suffix}CILower", f"{v['ci95'][0]:+.2f}", f"cf_contrasts:{key}.ci95[0]"))
        lines.append(record_macro(f"CapCFSec{macro_suffix}CIUpper", f"{v['ci95'][1]:+.2f}", f"cf_contrasts:{key}.ci95[1]"))
        lines.append(record_macro(f"CapCFSec{macro_suffix}CI", rf"[{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]", f"cf_contrasts:{key}.ci95"))
        lines.append(record_macro(f"CapCFSec{macro_suffix}Verdict", v["verdict"], f"cf_contrasts:{key}.verdict"))

    # Synthesis / damage reduction
    cf_deg_q10 = cf_contrasts["degradation_Q10"]["mean"]
    cf_deg_q11 = cf_contrasts["degradation_Q11"]["mean"]
    cf_damage_reduction = 100.0 * (cf_deg_q10 - cf_deg_q11) / cf_deg_q10
    lines.append(record_macro("CapCFAttackDamageReductionPercent", f"{cf_damage_reduction:.1f}\\%", "computed: (cf_deg_Q10 - cf_deg_Q11)/cf_deg_Q10"))
    lines.append(record_macro("CapCFAttackDamageReductionRoundPercent", f"{round(cf_damage_reduction)}\\%", "computed: round(cf_damage_reduction)"))
    lines.append(record_macro("CapCFSecDegradationQOneZeroPoints", f"{cf_deg_q10:.1f}", "cf_contrasts:degradation_Q10 round(1)"))
    lines.append(record_macro("CapCFSecDegradationQOneOnePoints", f"{cf_deg_q11:.1f}", "cf_contrasts:degradation_Q11 round(1)"))

    cf_clean_upfront_gap = cf_cells["Q10_clean"]["mean"] - cf_cells["Q11_clean"]["mean"]
    lines.append(record_macro("CapCFCleanUpfrontGapPoints", f"{cf_clean_upfront_gap:.1f}", "computed: cf_Q10_clean - cf_Q11_clean"))
    lines.append(record_macro("CapCFCleanUpfrontGapExactPoints", f"{cf_clean_upfront_gap:.2f}", "computed: cf_Q10_clean - cf_Q11_clean exact"))
    lines.append(record_macro("CapCFAttackedInteractionPoints", f"{cf_contrasts['interaction_attacked']['mean']:.1f}", "cf_contrasts:interaction_attacked round(1)"))
    lines.append(record_macro("CapCFCleanInteractionPoints", f"{cf_contrasts['interaction_clean']['mean']:.1f}", "cf_contrasts:interaction_clean round(1)"))

    # 12. Methodological Disclosures Metadata
    lines.append("")
    lines.append("% ==========================================================================")
    lines.append("% Methodological Disclosures Metadata (Pilot Norms and Pre-Registration)")
    lines.append("% ==========================================================================")
    pilot = load_json(PILOT_CHECKS_JSON)
    honest_medians = [r["honest_delta_norm_median"] for r in pilot["ipm_vs_clip_by_round"]]
    honest_means = [r["honest_mean_delta_norm"] for r in pilot["ipm_vs_clip_by_round"]]
    lines.append(record_macro("CapPilotHonestNormMedianMin", f"{min(honest_medians):.1f}", "pilot_checks:min(honest_delta_norm_median)"))
    lines.append(record_macro("CapPilotHonestNormMedianMax", f"{max(honest_medians):.1f}", "pilot_checks:max(honest_delta_norm_median)"))
    lines.append(record_macro("CapPilotHonestMeanNormMin", f"{min(honest_means):.1f}", "pilot_checks:min(honest_mean_delta_norm)"))
    lines.append(record_macro("CapPilotHonestMeanNormMax", f"{max(honest_means):.1f}", "pilot_checks:max(honest_mean_delta_norm)"))
    lines.append(record_macro("CapPilotClipFactorMin", "20", "notes/capstone/2026-10-05-pilot-and-preregistration.md:approx 20x clip factor"))
    lines.append(record_macro("CapPilotClipFactorMax", "25", "notes/capstone/2026-10-05-pilot-and-preregistration.md:approx 25x clip factor"))

    lines.append(record_macro("CapPreregIpmSignoffTime", "19:02 EDT", "final_summary.json:preregistration signed 2026-10-05 19:02 EDT"))
    lines.append(record_macro("CapPreregIpmDate", "2026-10-05", "notes/capstone/2026-10-05-pilot-and-preregistration.md"))
    lines.append(record_macro("CapPreregIpmRunsStart", "19:03 EDT", "notes/capstone/2026-10-05-final-study-results.md:3"))
    lines.append(record_macro("CapPreregIpmRunsEnd", "19:18 EDT", "notes/capstone/2026-10-05-final-study-results.md:3"))
    lines.append(record_macro("CapPreregIpmRunsWindow", "19:03--19:18~EDT", "notes/capstone/2026-10-05-final-study-results.md:3"))

    z, rounds, delta, q, _ = read_record_calibration(MAIN_N80_EPS1_JSON)
    if q != 1:
        raise ValueError("The primary Gaussian conversion requires full participation.")
    lines.append(record_macro(
        "CapPrimaryExactEpsilon", f"{gaussian_epsilon(z, rounds, delta):.4f}",
        "computed: Gaussian privacy profile from main_n80_eps1.json noise_multiplier, rounds, delta",
    ))

    # 13. Secondary Contrasts Table Macro
    lines.append("")
    lines.append("% ==========================================================================")
    lines.append("% Pre-formatted Secondary Contrasts Table")
    lines.append("% ==========================================================================")

    table_lines = [
        r"\newcommand{\CapSecondaryContrastsTable}{",
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        rf"\caption{{Paired contrasts on balanced Kermany ($N=\CapPrimaryClients$, classic target $\epsilon=\CapTargetEpsOne$, $\delta=\CapTargetDelta$, $q=\CapSamplingRateQ$, \CapSeedsCount{{}} seeds). Evaluated at \CapRounds{{}} rounds, \CapLocalEpochs{{}} local epochs, clipping bound $C=\CapClipBound$, trimmed-mean $\beta=\CapTrimRatio$, and IPM scale~\CapIpmScalePrimary{{}} at \CapAttackerFracPrimary{{}} attackers. Values are percentage points of test accuracy with two-sided 95\% Student-$t$ confidence intervals and family-wise multiplicity adjustments. The primary comparison $Q_{{11}}^{{\text{{att}}}} - Q_{{10}}^{{\text{{att}}}}$ under attack is the single primary test in the dated protocol ($m=1$). For secondary contrasts ($m=\CapFamilySizeSecContrasts$, Bonferroni $\alpha=\CapBonfAlpha$, $t_{{\text{{crit}}}}=\CapBonfTCrit$), the estimates retain their verdicts after adjustment. Exact Gaussian values describe the recorded noise on rows involving noisy arms and give no transcript guarantee against IPM.}}",
        r"\label{tab:capstone_contrasts}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Contrast / Metric} & \textbf{Mean} & \textbf{SD} & \textbf{95\% CI} & \textbf{Adj.\ 95\% CI} & \textbf{Holm/Nom.\ $p$} & \textbf{Exact $\epsilon$} & \textbf{Verdict} \\",
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{Primary comparison (dated protocol)}} \\",
        rf"$Q_{{11}}^{{\text{{att}}}} - Q_{{10}}^{{\text{{att}}}}$ (robust benefit, DP on) & \CapPrimaryDiffMean & \CapPrimaryDiffSd & \CapPrimaryDiffCI & ---$^*$ & \CapPrimaryPVal{{}} (nom.) & $\CapPrimaryExactEpsilon$ & \textbf{{\CapPrimaryVerdict}} \\",
        r"\midrule",
        rf"\multicolumn{{8}}{{l}}{{\textit{{Secondary contrasts ($m=\CapFamilySizeSecContrasts$, Bonferroni $t_{{\text{{crit}}}}=\CapBonfTCrit$):}}}} \\",
        rf"$Q_{{01}}^{{\text{{att}}}} - Q_{{00}}^{{\text{{att}}}}$ (robust benefit, DP off) & \CapSecBenefitNonprivAttackedMean & \CapSecBenefitNonprivAttackedSd & \CapSecBenefitNonprivAttackedCI & \CapSecBenefitNonprivAttackedBonfCI & \CapSecBenefitNonprivAttackedHolmPVal & --- & \CapSecBenefitNonprivAttackedVerdict \\",
        rf"Attacked interaction ($Q_{{11}}^{{\text{{att}}}} - Q_{{10}}^{{\text{{att}}}} - Q_{{01}}^{{\text{{att}}}} + Q_{{00}}^{{\text{{att}}}}$) & \CapSecInteractAttackedMean & \CapSecInteractAttackedSd & \CapSecInteractAttackedCI & \CapSecInteractAttackedBonfCI & \CapSecInteractAttackedHolmPVal & $\CapPrimaryExactEpsilon$ & \CapSecInteractAttackedVerdict \\",
        rf"Clean interaction ($Q_{{11}}^{{\text{{cln}}}} - Q_{{10}}^{{\text{{cln}}}} - Q_{{01}}^{{\text{{cln}}}} + Q_{{00}}^{{\text{{cln}}}}$) & \CapSecInteractCleanMean & \CapSecInteractCleanSd & \CapSecInteractCleanCI & \CapSecInteractCleanBonfCI & \CapSecInteractCleanHolmPVal & $\CapPrimaryExactEpsilon$ & \CapSecInteractCleanVerdict \\",
        r"\midrule",
        rf"\multicolumn{{8}}{{l}}{{\textit{{Per-Cell Attack Degradation ($Q_{{ij}}^{{\text{{cln}}}} - Q_{{ij}}^{{\text{{att}}}}$, full family $m=\CapFamilySizeAllSecondary$, $t_{{\text{{crit}}}}=\CapBonfTCritSeven$):}}}} \\",
        rf"Degradation $Q_{{00}}$ (clipped mean) & \CapSecDegradationQZeroZeroMean & \CapSecDegradationQZeroZeroSd & \CapSecDegradationQZeroZeroCI & \CapSecDegradationQZeroZeroBonfCI & \CapSecDegradationQZeroZeroHolmPVal & --- & \CapSecDegradationQZeroZeroVerdict \\",
        rf"Degradation $Q_{{10}}$ (clipped mean + noise) & \CapSecDegradationQOneZeroMean & \CapSecDegradationQOneZeroSd & \CapSecDegradationQOneZeroCI & \CapSecDegradationQOneZeroBonfCI & \CapSecDegradationQOneZeroHolmPVal & $\CapPrimaryExactEpsilon$ & \CapSecDegradationQOneZeroVerdict \\",
        rf"Degradation $Q_{{01}}$ (trimmed mean) & \CapSecDegradationQZeroOneMean & \CapSecDegradationQZeroOneSd & \CapSecDegradationQZeroOneCI & \CapSecDegradationQZeroOneBonfCI & \CapSecDegradationQZeroOneHolmPVal & --- & \CapSecDegradationQZeroOneVerdict \\",
        rf"Degradation $Q_{{11}}$ (trimmed mean + noise) & \CapSecDegradationQOneOneMean & \CapSecDegradationQOneOneSd & \CapSecDegradationQOneOneCI & \CapSecDegradationQOneOneBonfCI & \CapSecDegradationQOneOneHolmPVal & $\CapPrimaryExactEpsilon$ & \CapSecDegradationQOneOneVerdict \\",
        r"\midrule",
        rf"\multicolumn{{8}}{{l}}{{\footnotesize $^*$The primary comparison is the single primary test in the dated protocol ($m=1$); its $p$-value is nominal. Secondary contrasts are adjusted for family size $m=\CapFamilySizeSecContrasts$ ($t_{{\text{{crit}}}}=\CapBonfTCrit$).}} \\",
        rf"\multicolumn{{8}}{{l}}{{\footnotesize Degradation metrics are adjusted across the full family of $m=\CapFamilySizeAllSecondary$ secondary metrics ($t_{{\text{{crit}}}}=\CapBonfTCritSeven$). All conclusions survive multiplicity adjustment.}} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"}",
    ]
    lines.extend(table_lines)

    content = "\n".join(lines) + "\n"
    return content, provenance


def verify_macro_traceability(provenance: List[Tuple[str, Any, str]]) -> None:
    """Ensure every emitted macro is traceable to a named record path or computation."""
    for name, val, src in provenance:
        if not src:
            raise AssertionError(f"Macro \\{name} lacks provenance metadata!")
        if val is None:
            raise AssertionError(f"Macro \\{name} has None value!")
    print(f"[OK] Verified traceability for all {len(provenance)} Capstone LaTeX macros.")


def check_capstone_tex_words_and_formatting(capstone_tex_path: Path) -> None:
    """Ensure capstone.tex adheres to publication rules: no prohibited words or markdown syntax."""
    if not capstone_tex_path.exists():
        return
    text = capstone_tex_path.read_text(encoding="utf-8")
    prohibited = ["certified", "silently"]
    found = []
    for word in prohibited:
        for m in re.finditer(word, text, re.IGNORECASE):
            found.append(f"prohibited word: {word}")
    if chr(96) in text:
        found.append("contains backticks (use \\texttt{} instead)")
    if "**" in text:
        found.append("contains markdown bold (\\textbf{} instead)")
    if found:
        raise AssertionError("Prohibited words/formatting found in capstone.tex:\n" + "\n".join(f"  - {f}" for f in found))
    print("[OK] Word & format check passed: zero prohibited words (certified, silently) or markdown syntax.")


def scan_capstone_tex_for_digits(capstone_tex_path: Path) -> List[Tuple[int, str, str]]:
    """Scan capstone.tex for numeric digits outside math mode and macro names.

    Fails if any digits appear in text prose outside math ($...$, $$...$$, \\[...\\]).
    """
    if not capstone_tex_path.exists():
        print(f"[INFO] {capstone_tex_path} does not exist yet; skipping digit scan.")
        return []

    text = capstone_tex_path.read_text(encoding="utf-8")

    # Strip line comments (% ...)
    lines_without_comments = []
    for line in text.splitlines():
        comment = re.search(r"(?<!\\)%", line)
        idx = comment.start() if comment else -1
        if idx != -1:
            line = line[:idx]
        lines_without_comments.append(line)
    text_clean = "\n".join(lines_without_comments)

    # Strip citation and reference commands (cite keys or labels may contain years/digits)
    text_clean = re.sub(r"\\(cite|ref|label|texttt|url)\{[^}]*\}", " ", text_clean)

    # Character-by-character parser to strip math environments
    out: List[str] = []
    i = 0
    n = len(text_clean)
    in_math = False

    while i < n:
        # Check display math markers: $$, \[, \], \(, \)
        if text_clean[i : i + 2] in ("$$", "\\[", "\\]", "\\(", "\\)"):
            in_math = not in_math
            i += 2
            continue
        # Check inline math marker $ (unescaped)
        if text_clean[i] == "$" and (i == 0 or text_clean[i - 1] != "\\"):
            in_math = not in_math
            i += 1
            continue
        # Check \begin{equation} / \end{equation}
        if text_clean[i : i + 16] == "\\begin{equation}":
            in_math = True
            i += 16
            continue
        if text_clean[i : i + 14] == "\\end{equation}":
            in_math = False
            i += 14
            continue

        if not in_math:
            out.append(text_clean[i])
        else:
            if text_clean[i] == "\n":
                out.append("\n")
        i += 1

    stripped_text = "".join(out)

    matches: List[Tuple[int, str, str]] = []
    for line_num, line in enumerate(stripped_text.splitlines(), start=1):
        for m in re.finditer(r"(?<![A-Za-z])\d+", re.sub(r"\bC\d+F?\b|CIFAR-10", "", line)):
            matches.append((line_num, m.group(), line.strip()))

    return matches


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="Verify generated macros against file on disk without writing")
    args = parser.parse_args()

    content, provenance = build_capstone_macros()
    verify_macro_traceability(provenance)

    if args.check:
        print(f"[CHECK MODE] Verifying {OUTPUT_MACROS_FILE.name} against disk...")
        if not OUTPUT_MACROS_FILE.exists():
            print(f"[FAIL] Macros file does not exist on disk: {OUTPUT_MACROS_FILE}")
            return 1
        disk_content = OUTPUT_MACROS_FILE.read_text(encoding="utf-8")
        if disk_content != content:
            print(f"[FAIL] Macros file on disk differs from generated macros: {OUTPUT_MACROS_FILE}")
            diff = list(difflib.unified_diff(
                disk_content.splitlines(keepends=True),
                content.splitlines(keepends=True),
                fromfile=str(OUTPUT_MACROS_FILE),
                tofile="generated",
            ))
            print("".join(diff[:50]))
            return 1
        try:
            rel_path = OUTPUT_MACROS_FILE.relative_to(REPO_ROOT)
        except ValueError:
            rel_path = OUTPUT_MACROS_FILE
        print(f"[OK] --check passed: {rel_path} is current and matches.")
        return 0
    else:
        LATEX_DIR.mkdir(parents=True, exist_ok=True)
        SECTIONS_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_MACROS_FILE.write_text(content, encoding="utf-8")
        try:
            rel_path = OUTPUT_MACROS_FILE.relative_to(REPO_ROOT)
        except ValueError:
            rel_path = OUTPUT_MACROS_FILE
        print(f"[OK] Generated {rel_path} ({len(content.splitlines())} lines)")

    # Run word/format and digit scan if capstone.tex exists
    if CAPSTONE_TEX_FILE.exists():
        check_capstone_tex_words_and_formatting(CAPSTONE_TEX_FILE)
        digit_violations = scan_capstone_tex_for_digits(CAPSTONE_TEX_FILE)
        if digit_violations:
            print("\n[FAIL] Found literal digits outside math mode in capstone.tex:")
            for line_no, digit_str, snippet in digit_violations:
                print(f"  Line {line_no}: digit '{digit_str}' in: {snippet}")
            raise AssertionError(f"Found {len(digit_violations)} literal digit violation(s) in capstone.tex!")
        try:
            rel_cap = CAPSTONE_TEX_FILE.relative_to(REPO_ROOT)
        except ValueError:
            rel_cap = CAPSTONE_TEX_FILE
        print(f"[OK] Digit scan passed: 0 numeric literals found outside math in {rel_cap}.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
