#!/usr/bin/env python3
"""Generate LaTeX macros for Study C5 (evasion attacks) from analysis summary and raw records.

Owns:
  - research/paper/generate_c5_macros.py (this script)
  - research/paper/latex/macros_c5.tex (generated macros)

Usage:
  python3 paper/generate_c5_macros.py
  python3 paper/generate_c5_macros.py --check
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Determine research directory
_p1 = Path(__file__).resolve().parents[1]
if (_p1 / "results").exists():
    RESEARCH_DIR = _p1
else:
    RESEARCH_DIR = Path.cwd()

LATEX_DIR = RESEARCH_DIR / "paper" / "latex"
OUTPUT_MACROS_FILE = LATEX_DIR / "macros_c5.tex"
DEFAULT_RESULTS_DIR = RESEARCH_DIR / "results" / "capstone" / "2026-11-16-c5-attacks"
DEFAULT_SUMMARY_FILE = DEFAULT_RESULTS_DIR / "c5_summary.json"


# ==============================================================================
# Pure Python Student-t CDF and PPF (Quantile)
# ==============================================================================

def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for incomplete beta function."""
    max_iter = 200
    eps = 3e-14
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        # Even step
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c

        # Odd step
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        del_h = d * c
        h *= del_h
        if abs(del_h - 1.0) < eps:
            break
    return h


def _ibeta(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    else:
        return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: int | float) -> float:
    """Cumulative distribution function of Student-t distribution with df degrees of freedom."""
    if t == 0.0:
        return 0.5
    df_f = float(df)
    x = df_f / (df_f + t * t)
    prob = 0.5 * _ibeta(0.5 * df_f, 0.5, x)
    return 1.0 - prob if t > 0 else prob


def t_ppf(p: float, df: int | float) -> float:
    """Percent point function (quantile / inverse CDF) of Student-t distribution."""
    if p <= 0.0 or p >= 1.0:
        raise ValueError(f"p must be in (0, 1), got {p}")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -t_ppf(1.0 - p, df)

    low = 0.0
    high = 1.0
    while t_cdf(high, df) < p:
        high *= 2.0
    for _ in range(80):
        mid = 0.5 * (low + high)
        if t_cdf(mid, df) < p:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def compute_t_stats(values: List[float]) -> Dict[str, Any]:
    """Compute mean, SD, SE, 95% Student-t CI, and two-sided p-value against 0."""
    n = len(values)
    if n == 0:
        return {
            "mean": 0.0, "sd": 0.0, "se": 0.0, "n": 0, "df": 0,
            "ci95": [0.0, 0.0], "p_val": 1.0,
        }
    mean = statistics.fmean(values)
    if n == 1:
        return {
            "mean": mean, "sd": 0.0, "se": 0.0, "n": 1, "df": 0,
            "ci95": [mean, mean], "p_val": 1.0,
        }
    sd = statistics.stdev(values)
    se = sd / math.sqrt(n)
    df = n - 1
    t_crit = t_ppf(0.975, df)
    ci95 = [mean - t_crit * se, mean + t_crit * se]

    if se > 0.0:
        t_stat = mean / se
        p_val = 2.0 * (1.0 - t_cdf(abs(t_stat), df))
    else:
        p_val = 0.0 if mean != 0.0 else 1.0

    return {
        "mean": mean,
        "sd": sd,
        "se": se,
        "n": n,
        "df": df,
        "ci95": ci95,
        "p_val": p_val,
    }


# ==============================================================================
# LaTeX Formatting Helpers
# ==============================================================================

def format_latex_p_val(p: Optional[float]) -> str:
    """Format p-value for LaTeX: scientific notation with \\ensuremath when p < 0.0001."""
    if p is None:
        return "n/a"
    if p < 0.0001:
        s = f"{p:.2e}"
        mantissa, exp = s.split("e")
        exp_int = int(exp)
        return rf"\ensuremath{{{mantissa} \times 10^{{{exp_int}}}}}"
    return f"{p:.4f}"


def format_signed(val: Optional[float], digits: int = 2) -> str:
    """Format floating point number with explicit sign (e.g. +0.81, -4.88)."""
    if val is None:
        return "n/a"
    return f"{val:+.{digits}f}"


def format_unsigned(val: Optional[float], digits: int = 2) -> str:
    """Format floating point number without explicit sign."""
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}"


def format_ci(ci: Optional[List[float]], digits: int = 2) -> str:
    """Format 95% confidence interval as [-5.93, -3.83]."""
    if ci is None or len(ci) < 2:
        return "n/a"
    return rf"[{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]"


# ==============================================================================
# Raw Records Processing
# ==============================================================================

def load_raw_records(filepath: Path) -> Dict[int, Dict[Tuple[str, str], float]]:
    """Load raw records from json file and organize by rep and (cell, condition)."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    records = data.get("records", [])
    by_rep: Dict[int, Dict[Tuple[str, str], float]] = {}
    for r in records:
        rep = r["rep"]
        cell = r["cell"]
        is_attacked = (r.get("attack") is not None and r.get("attack_fraction", 0.0) > 0)
        cond = "attacked" if is_attacked else "clean"
        acc = r["final_accuracy"] * 100.0  # percentage points
        if rep not in by_rep:
            by_rep[rep] = {}
        by_rep[rep][(cell, cond)] = acc
    return by_rep


def compute_attack_metrics(by_rep: Dict[int, Dict[Tuple[str, str], float]]) -> Dict[str, Any]:
    """Compute paired statistics across repetitions."""
    n_reps = len(by_rep)
    reps = sorted(list(by_rep.keys()))

    # D = Q11_att - Q10_att
    d_vals = [by_rep[i][("Q11", "attacked")] - by_rep[i][("Q10", "attacked")] for i in reps]
    d_stats = compute_t_stats(d_vals)

    # Q01 - Q00 under attack (non-private trimming benefit)
    nonpriv_vals = [by_rep[i][("Q01", "attacked")] - by_rep[i][("Q00", "attacked")] for i in reps]
    nonpriv_stats = compute_t_stats(nonpriv_vals)

    # Clean cost: Q11_cln - Q10_cln
    clean_cost_vals = [by_rep[i][("Q11", "clean")] - by_rep[i][("Q10", "clean")] for i in reps]
    clean_cost_stats = compute_t_stats(clean_cost_vals)

    # Damage avoided: (Q10_cln - Q10_att) - (Q11_cln - Q11_att) = D - clean_cost
    da_vals = [
        (by_rep[i][("Q10", "clean")] - by_rep[i][("Q10", "attacked")])
        - (by_rep[i][("Q11", "clean")] - by_rep[i][("Q11", "attacked")])
        for i in reps
    ]
    da_stats = compute_t_stats(da_vals)

    # Q10 degradation: Q10_cln - Q10_att
    q10_deg_vals = [by_rep[i][("Q10", "clean")] - by_rep[i][("Q10", "attacked")] for i in reps]
    q10_deg_stats = compute_t_stats(q10_deg_vals)

    # Q11 degradation: Q11_cln - Q11_att
    q11_deg_vals = [by_rep[i][("Q11", "clean")] - by_rep[i][("Q11", "attacked")] for i in reps]
    q11_deg_stats = compute_t_stats(q11_deg_vals)

    return {
        "n_reps": n_reps,
        "D": d_stats,
        "nonpriv_benefit": nonpriv_stats,
        "clean_cost": clean_cost_stats,
        "damage_avoided": da_stats,
        "q10_degradation": q10_deg_stats,
        "q11_degradation": q11_deg_stats,
    }


# ==============================================================================
# Macro Generation
# ==============================================================================

def generate_macros_content(summary: Dict[str, Any], results_dir: Path) -> str:
    """Generate all LaTeX macro definitions for Study C5."""
    configs = summary.get("configs", {})
    alie_cfg = configs.get("c5_alie_n80_eps1", {})
    fang_cfg = configs.get("c5_fangtrim_n80_eps1", {})
    minmax_cfg = configs.get("c5_minmax_n80_eps1", {})

    # Load raw records and compute paired metrics
    alie_raw = load_raw_records(results_dir / "c5_alie_n80_eps1.json")
    fang_raw = load_raw_records(results_dir / "c5_fangtrim_n80_eps1.json")
    minmax_raw = load_raw_records(results_dir / "c5_minmax_n80_eps1.json")

    alie_m = compute_attack_metrics(alie_raw)
    fang_m = compute_attack_metrics(fang_raw)
    minmax_m = compute_attack_metrics(minmax_raw)

    # Guard against drift: recomputed D for ALIE must match summary
    summary_alie_mean = alie_cfg["D"]["mean"]
    summary_alie_sd = alie_cfg["D"]["sd"]
    recomputed_alie_mean = alie_m["D"]["mean"]
    recomputed_alie_sd = alie_m["D"]["sd"]
    assert abs(recomputed_alie_mean - summary_alie_mean) < 1e-5, (
        f"ALIE D mean drift! Recomputed={recomputed_alie_mean}, summary={summary_alie_mean}"
    )
    assert abs(recomputed_alie_sd - summary_alie_sd) < 1e-5, (
        f"ALIE D SD drift! Recomputed={recomputed_alie_sd}, summary={summary_alie_sd}"
    )

    # Total runs, seeds, failures
    total_seeds = alie_m["n_reps"]
    total_configs = len(configs)
    total_runs = total_configs * total_seeds * 8  # 4 cells x 2 conditions (clean/att) = 8 runs per rep
    total_failures = len(alie_cfg.get("failures", [])) + len(fang_cfg.get("failures", [])) + len(minmax_cfg.get("failures", []))

    # Literature attack parameters
    alie_z = 0.4888
    fang_b = 2

    # Holm adjustment across the two secondary attacks (Min-Max and Fang trim)
    # Order by nominal p-value
    secondaries = [
        ("fang", fang_m["D"]["p_val"], fang_m["D"]["ci95"]),
        ("minmax", minmax_m["D"]["p_val"], minmax_m["D"]["ci95"]),
    ]
    secondaries.sort(key=lambda x: x[1])
    holm_results: Dict[str, Tuple[float, str]] = {}
    for rank, (name, p_nom, ci) in enumerate(secondaries):
        multiplier = len(secondaries) - rank
        p_holm = min(1.0, p_nom * multiplier)
        if ci[1] < 0.0 and p_holm < 0.05:
            lbl = "trimming costs"
        elif ci[0] > 0.0 and p_holm < 0.05:
            lbl = "trimming pays"
        else:
            lbl = "unresolved"
        holm_results[name] = (p_holm, lbl)

    # Range of costs for headlines (absolute point drops)
    # Means: Fang -4.40, ALIE -4.88, Min-Max -6.45
    d_means_abs = [abs(alie_m["D"]["mean"]), abs(fang_m["D"]["mean"]), abs(minmax_m["D"]["mean"])]
    min_cost = min(d_means_abs)
    max_cost = max(d_means_abs)

    lines: List[str] = [
        "% " + "=" * 78,
        "% Study C5: Evasion Attacks Evaluation Macros",
        "% Auto-generated by research/paper/generate_c5_macros.py; DO NOT EDIT directly.",
        "% " + "=" * 78,
        "",
        "% --- Study Metadata ---",
        rf"\newcommand{{\CFiveConfigs}}{{{total_configs}}}",
        rf"\newcommand{{\CFiveSeeds}}{{{total_seeds}}}",
        rf"\newcommand{{\CFiveRuns}}{{{total_runs:,}}}",
        rf"\newcommand{{\CFiveFailures}}{{{total_failures}}}",
        rf"\newcommand{{\CFiveAlieZ}}{{{alie_z:.4f}}}",
        rf"\newcommand{{\CFiveFangB}}{{{fang_b}}}",
        rf"\newcommand{{\CFiveCostMin}}{{{format_unsigned(min_cost)}}}",
        rf"\newcommand{{\CFiveCostMax}}{{{format_unsigned(max_cost)}}}",
        rf"\newcommand{{\CFiveDMinCost}}{{{format_unsigned(min_cost)}}}",
        rf"\newcommand{{\CFiveDMaxCost}}{{{format_unsigned(max_cost)}}}",
        "",
        "% --- ALIE (Primary Evasion Attack) ---",
        rf"\newcommand{{\CFiveAlieDMean}}{{{format_signed(alie_m['D']['mean'])}}}",
        rf"\newcommand{{\CFiveAlieDCI}}{{{format_ci(alie_m['D']['ci95'])}}}",
        rf"\newcommand{{\CFiveAlieDNominalP}}{{{format_latex_p_val(alie_m['D']['p_val'])}}}",
        rf"\newcommand{{\CFiveAlieDNominalPVal}}{{{format_latex_p_val(alie_m['D']['p_val'])}}}",
        rf"\newcommand{{\CFiveAlieDLabel}}{{trimming costs}}",
        rf"\newcommand{{\CFiveAlieVerdict}}{{trimming costs}}",
        rf"\newcommand{{\CFiveAlieCleanCostMean}}{{{format_signed(alie_m['clean_cost']['mean'])}}}",
        rf"\newcommand{{\CFiveAlieCleanCostCI}}{{{format_ci(alie_m['clean_cost']['ci95'])}}}",
        rf"\newcommand{{\CFiveAlieDamageAvoidedMean}}{{{format_signed(alie_m['damage_avoided']['mean'])}}}",
        rf"\newcommand{{\CFiveAlieDamageAvoidedCI}}{{{format_ci(alie_m['damage_avoided']['ci95'])}}}",
        rf"\newcommand{{\CFiveAlieNonprivBenefitMean}}{{{format_signed(alie_m['nonpriv_benefit']['mean'])}}}",
        rf"\newcommand{{\CFiveAlieNonprivBenefitCI}}{{{format_ci(alie_m['nonpriv_benefit']['ci95'])}}}",
        rf"\newcommand{{\CFiveAlieQTenDegradationMean}}{{{format_signed(alie_m['q10_degradation']['mean'])}}}",
        rf"\newcommand{{\CFiveAlieQTenDegradationCI}}{{{format_ci(alie_m['q10_degradation']['ci95'])}}}",
        rf"\newcommand{{\CFiveAlieQElevenDegradationMean}}{{{format_signed(alie_m['q11_degradation']['mean'])}}}",
        rf"\newcommand{{\CFiveAlieQElevenDegradationCI}}{{{format_ci(alie_m['q11_degradation']['ci95'])}}}",
        "",
        "% --- Min-Max (Secondary Evasion Attack) ---",
        rf"\newcommand{{\CFiveMinMaxDMean}}{{{format_signed(minmax_m['D']['mean'])}}}",
        rf"\newcommand{{\CFiveMinMaxDCI}}{{{format_ci(minmax_m['D']['ci95'])}}}",
        rf"\newcommand{{\CFiveMinMaxDNominalP}}{{{format_latex_p_val(minmax_m['D']['p_val'])}}}",
        rf"\newcommand{{\CFiveMinMaxDNominalPVal}}{{{format_latex_p_val(minmax_m['D']['p_val'])}}}",
        rf"\newcommand{{\CFiveMinMaxDLabel}}{{trimming costs}}",
        rf"\newcommand{{\CFiveMinMaxVerdict}}{{trimming costs}}",
        rf"\newcommand{{\CFiveMinMaxHolmP}}{{{format_latex_p_val(holm_results['minmax'][0])}}}",
        rf"\newcommand{{\CFiveMinMaxHolmLabel}}{{{holm_results['minmax'][1]}}}",
        rf"\newcommand{{\CFiveMinMaxHolmVerdict}}{{{holm_results['minmax'][1]}}}",
        rf"\newcommand{{\CFiveMinMaxCleanCostMean}}{{{format_signed(minmax_m['clean_cost']['mean'])}}}",
        rf"\newcommand{{\CFiveMinMaxCleanCostCI}}{{{format_ci(minmax_m['clean_cost']['ci95'])}}}",
        rf"\newcommand{{\CFiveMinMaxDamageAvoidedMean}}{{{format_signed(minmax_m['damage_avoided']['mean'])}}}",
        rf"\newcommand{{\CFiveMinMaxDamageAvoidedCI}}{{{format_ci(minmax_m['damage_avoided']['ci95'])}}}",
        rf"\newcommand{{\CFiveMinMaxNonprivBenefitMean}}{{{format_signed(minmax_m['nonpriv_benefit']['mean'])}}}",
        rf"\newcommand{{\CFiveMinMaxNonprivBenefitCI}}{{{format_ci(minmax_m['nonpriv_benefit']['ci95'])}}}",
        rf"\newcommand{{\CFiveMinMaxQTenDegradationMean}}{{{format_signed(minmax_m['q10_degradation']['mean'])}}}",
        rf"\newcommand{{\CFiveMinMaxQTenDegradationCI}}{{{format_ci(minmax_m['q10_degradation']['ci95'])}}}",
        rf"\newcommand{{\CFiveMinMaxQElevenDegradationMean}}{{{format_signed(minmax_m['q11_degradation']['mean'])}}}",
        rf"\newcommand{{\CFiveMinMaxQElevenDegradationCI}}{{{format_ci(minmax_m['q11_degradation']['ci95'])}}}",
        "",
        "% --- Fang Trim (Secondary Evasion Attack) ---",
        rf"\newcommand{{\CFiveFangDMean}}{{{format_signed(fang_m['D']['mean'])}}}",
        rf"\newcommand{{\CFiveFangDCI}}{{{format_ci(fang_m['D']['ci95'])}}}",
        rf"\newcommand{{\CFiveFangDNominalP}}{{{format_latex_p_val(fang_m['D']['p_val'])}}}",
        rf"\newcommand{{\CFiveFangDNominalPVal}}{{{format_latex_p_val(fang_m['D']['p_val'])}}}",
        rf"\newcommand{{\CFiveFangDLabel}}{{trimming costs}}",
        rf"\newcommand{{\CFiveFangVerdict}}{{trimming costs}}",
        rf"\newcommand{{\CFiveFangHolmP}}{{{format_latex_p_val(holm_results['fang'][0])}}}",
        rf"\newcommand{{\CFiveFangHolmLabel}}{{{holm_results['fang'][1]}}}",
        rf"\newcommand{{\CFiveFangHolmVerdict}}{{{holm_results['fang'][1]}}}",
        rf"\newcommand{{\CFiveFangCleanCostMean}}{{{format_signed(fang_m['clean_cost']['mean'])}}}",
        rf"\newcommand{{\CFiveFangCleanCostCI}}{{{format_ci(fang_m['clean_cost']['ci95'])}}}",
        rf"\newcommand{{\CFiveFangDamageAvoidedMean}}{{{format_signed(fang_m['damage_avoided']['mean'])}}}",
        rf"\newcommand{{\CFiveFangDamageAvoidedCI}}{{{format_ci(fang_m['damage_avoided']['ci95'])}}}",
        rf"\newcommand{{\CFiveFangNonprivBenefitMean}}{{{format_signed(fang_m['nonpriv_benefit']['mean'])}}}",
        rf"\newcommand{{\CFiveFangNonprivBenefitCI}}{{{format_ci(fang_m['nonpriv_benefit']['ci95'])}}}",
        rf"\newcommand{{\CFiveFangQTenDegradationMean}}{{{format_signed(fang_m['q10_degradation']['mean'])}}}",
        rf"\newcommand{{\CFiveFangQTenDegradationCI}}{{{format_ci(fang_m['q10_degradation']['ci95'])}}}",
        rf"\newcommand{{\CFiveFangQElevenDegradationMean}}{{{format_signed(fang_m['q11_degradation']['mean'])}}}",
        rf"\newcommand{{\CFiveFangQElevenDegradationCI}}{{{format_ci(fang_m['q11_degradation']['ci95'])}}}",
        "",
    ]
    return "\n".join(lines) + "\n"


# ==============================================================================
# Main Orchestration & --check Mode
# ==============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--summary",
        default=str(DEFAULT_SUMMARY_FILE),
        help=f"Path to c5_summary.json (default: {DEFAULT_SUMMARY_FILE})",
    )
    parser.add_argument(
        "--results-dir",
        default=str(DEFAULT_RESULTS_DIR),
        help=f"Path to results directory with c5 raw json files (default: {DEFAULT_RESULTS_DIR})",
    )
    parser.add_argument(
        "--out-macros",
        default=str(OUTPUT_MACROS_FILE),
        help=f"Output LaTeX macros file (default: {OUTPUT_MACROS_FILE})",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify whether generated macros on disk match expected output",
    )
    args = parser.parse_args()

    summary_file = Path(args.summary).resolve()
    if not summary_file.exists():
        print(f"[ERROR] Summary file not found: {summary_file}")
        return 1

    results_dir = Path(args.results_dir).resolve()
    if not results_dir.exists():
        print(f"[ERROR] Results directory not found: {results_dir}")
        return 1

    with open(summary_file, "r", encoding="utf-8") as f:
        summary_data = json.load(f)

    out_macros_path = Path(args.out_macros).resolve()

    generated_macros = generate_macros_content(summary_data, results_dir)

    if args.check:
        print("[CHECK MODE] Verifying generated C5 macros against file on disk...")
        if not out_macros_path.exists():
            print(f"[FAIL] Macros file does not exist on disk: {out_macros_path}")
            return 1

        disk_macros = out_macros_path.read_text(encoding="utf-8")
        if disk_macros != generated_macros:
            print(f"[FAIL] Macros file on disk differs from generated macros: {out_macros_path}")
            disk_lines = disk_macros.splitlines()
            gen_lines = generated_macros.splitlines()
            print(f"       Disk lines: {len(disk_lines)}, Generated lines: {len(gen_lines)}")
            for i, (dl, gl) in enumerate(zip(disk_lines, gen_lines), start=1):
                if dl != gl:
                    print(f"       First difference at line {i}:")
                    print(f"         Disk: {dl!r}")
                    print(f"         Gen:  {gl!r}")
                    break
            return 1

        print(f"[OK] --check passed: {out_macros_path.name} is current and matches.")
        return 0

    # Write macros file
    out_macros_path.parent.mkdir(parents=True, exist_ok=True)
    out_macros_path.write_text(generated_macros, encoding="utf-8")
    print(f"[OK] Wrote LaTeX macros: {out_macros_path} ({len(generated_macros.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
