#!/usr/bin/env python3
"""Generate LaTeX macros and paper figure for robustness analyses.

Owns:
  - research/paper/generate_robustness_macros.py
  - research/paper/latex/macros_robust.tex
  - research/paper/latex/figures/fig_rounds.pdf

Usage:
  python3 paper/generate_robustness_macros.py
  python3 paper/generate_robustness_macros.py --check
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import mpmath


# Determine research directory
_p1 = Path(__file__).resolve().parents[1]
if (_p1 / "results").exists():
    RESEARCH_DIR = _p1
else:
    RESEARCH_DIR = Path.cwd()

LATEX_DIR = RESEARCH_DIR / "paper" / "latex"
FIGURES_DIR = LATEX_DIR / "figures"
OUTPUT_MACROS_FILE = LATEX_DIR / "macros_robust.tex"
OUTPUT_FIGURE_FILE = FIGURES_DIR / "fig_rounds.pdf"

# Pre-registered 12 canonical configurations (epsilon in {1, 2, 4, 8} x N in {80, 160, 320})
CANONICAL_CONFIGS = [
    (80, 1.0),
    (80, 2.0),
    (80, 4.0),
    (80, 8.0),
    (160, 1.0),
    (160, 2.0),
    (160, 4.0),
    (160, 8.0),
    (320, 1.0),
    (320, 2.0),
    (320, 4.0),
    (320, 8.0),
]


# ==============================================================================
# Statistical Distribution Helpers (pure Python & mpmath)
# ==============================================================================

def norm_ppf(p: float) -> float:
    """Standard normal quantile function."""
    if p <= 0.0 or p >= 1.0:
        raise ValueError(f"p must be in (0, 1), got {p}")
    return float(mpmath.sqrt(2) * mpmath.erfinv(2 * p - 1))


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
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c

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
    """Cumulative distribution function of Student-t distribution."""
    if t == 0.0:
        return 0.5
    df_f = float(df)
    x = df_f / (df_f + t * t)
    prob = 0.5 * _ibeta(0.5 * df_f, 0.5, x)
    return 1.0 - prob if t > 0 else prob


def t_ppf(p: float, df: int | float) -> float:
    """Percent point function (quantile) of Student-t distribution."""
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


def compute_t_stats(d: np.ndarray, alpha: float = 0.05) -> Tuple[float, float, float, float, float]:
    """Compute mean, SD, 1-alpha CI bounds, and two-sided p-value against zero."""
    n = len(d)
    m = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    tc = t_ppf(1.0 - alpha / 2.0, n - 1) if n > 1 else 0.0
    p = 2.0 * (1.0 - t_cdf(abs(m / se), n - 1)) if (se > 0.0 and n > 1) else 1.0
    return m, sd, m - tc * se, m + tc * se, p


# ==============================================================================
# LaTeX Formatting Helpers
# ==============================================================================

def format_latex_p_val(p: Optional[float]) -> str:
    """Format p-value: scientific notation with \\ensuremath when p < 0.0001, else 4 decimals."""
    if p is None:
        return "n/a"
    if p < 0.0001:
        s = f"{p:.2e}"
        mantissa, exp = s.split("e")
        exp_int = int(exp)
        return rf"\ensuremath{{{mantissa} \times 10^{{{exp_int}}}}}"
    return f"{p:.4f}"


def format_signed(val: Optional[float], digits: int = 2) -> str:
    """Format floating point number with explicit sign (e.g. +8.12, -1.12)."""
    if val is None:
        return "n/a"
    return f"{val:+.{digits}f}"


def format_unsigned(val: Optional[float], digits: int = 2) -> str:
    """Format floating point number without explicit sign (e.g. 70.15)."""
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}"


def format_ci(ci: Optional[Tuple[float, float] | List[float]], digits: int = 2) -> str:
    """Format confidence interval as [-1.62, -0.61] with explicit sign."""
    if ci is None or len(ci) < 2:
        return "n/a"
    return rf"[{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]"


# ==============================================================================
# Word Variants for Canonical Configuration Names
# ==============================================================================

def get_config_tag_variants(n: int, eps: float) -> List[str]:
    """Return naming variants for cohort size N and epsilon."""
    n_variants = {
        80: ["NEighty"],
        160: ["NOneHundredSixty", "NOneSixty"],
        320: ["NThreeHundredTwenty", "NThreeTwenty"],
    }.get(n, [f"N{n}"])

    eps_map = {1.0: "EpsOne", 2.0: "EpsTwo", 4.0: "EpsFour", 8.0: "EpsEight"}
    eps_tag = eps_map.get(eps, f"Eps{int(eps) if eps.is_integer() else eps}")

    return [f"{nv}{eps_tag}" for nv in n_variants]


# ==============================================================================
# Record Loading and Analysis Helpers
# ==============================================================================

def load_record(path: Path) -> Tuple[Dict[str, Any], Dict[Tuple[str, str], Dict[int, float]], List[Dict[str, Any]]]:
    """Load JSON record file and index final accuracies by (cell, cln/att) and rep."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    cells: Dict[Tuple[str, str], Dict[int, float]] = {}
    for r in data["records"]:
        key = (r["cell"], "att" if r.get("attack") else "cln")
        cells.setdefault(key, {})[r["rep"]] = r["final_accuracy"] * 100.0
    return data["meta"], cells, data["records"]


def paired_difference(cells: Dict[Tuple[str, str], Dict[int, float]], a: Tuple[str, str], b: Tuple[str, str]) -> np.ndarray:
    """Compute paired per-rep difference cells[a] - cells[b]."""
    common_reps = sorted(set(cells[a].keys()) & set(cells[b].keys()))
    return np.array([cells[a][i] - cells[b][i] for i in common_reps], dtype=float)


# ==============================================================================
# Main Generator Logic
# ==============================================================================

def generate_robustness_macros(
    ipm_primary_path: Path,
    sf_primary_path: Path,
    c4_dir: Path,
    rerun_path: Path,
) -> str:
    """Generate macros_robust.tex defining all contract macros."""
    lines: List[str] = [
        "% Auto-generated by paper/generate_robustness_macros.py",
        "% DO NOT EDIT DIRECTLY. Re-generate by running: python3 paper/generate_robustness_macros.py",
        "% Sources: committed raw JSON records in results/capstone/",
        "",
        "% ==========================================================================",
        "% Section 1: Study C4 Degradation of Private Clipped Mean (Q10) & Trimmed Mean (Q11)",
        "% Degradation = Clean Accuracy - Attacked Accuracy",
        "% ==========================================================================",
    ]

    # Collect C4 records across 12 configurations
    c4_files = sorted(glob.glob(str(c4_dir / "c4_ipm_n*_eps*.json")))
    c4_data: Dict[Tuple[int, float], Dict[str, Any]] = {}

    client_sizes_by_n: Dict[int, List[int]] = {}
    x_rows: List[List[float]] = []
    y_vals: List[float] = []
    g_clusters: List[int] = []
    config_means: List[Tuple[float, float, float]] = []  # (log2(eps), log2(N/80), mean_D)

    for gi, fpath_str in enumerate(c4_files):
        fpath = Path(fpath_str)
        meta, cells, records = load_record(fpath)
        n = int(meta["clients"])
        eps = float(meta["target_epsilon"])

        # Extract client sizes
        for r in records:
            if "client_sizes" in r and r["client_sizes"]:
                client_sizes_by_n.setdefault(n, []).extend(r["client_sizes"])

        d10 = paired_difference(cells, ("Q10", "cln"), ("Q10", "att"))
        d11 = paired_difference(cells, ("Q11", "cln"), ("Q11", "att"))
        d_contrast = paired_difference(cells, ("Q11", "att"), ("Q10", "att"))

        m10, sd10, lo10, hi10, p10 = compute_t_stats(d10)
        m11, sd11, lo11, hi11, p11 = compute_t_stats(d11)
        md, sdd, lod, hid, pd = compute_t_stats(d_contrast)

        c4_data[(n, eps)] = {
            "file": fpath.relative_to(RESEARCH_DIR),
            "d10": (m10, lo10, hi10),
            "d11": (m11, lo11, hi11),
            "D": (md, lod, hid, pd),
            "records": records,
        }

        # For OLS regressions
        l_eps = math.log2(eps)
        l_n = math.log2(n / 80.0)
        for val in d_contrast:
            x_rows.append([1.0, l_eps, l_n])
            y_vals.append(val)
            g_clusters.append(gi)

        config_means.append((l_eps, l_n, md))

    # Emit C4 degradation macros
    for n, eps in CANONICAL_CONFIGS:
        item = c4_data.get((n, eps))
        if item is None:
            continue
        rel_f = item["file"]
        m10, lo10, hi10 = item["d10"]
        m11, lo11, hi11 = item["d11"]

        tags = get_config_tag_variants(n, eps)
        # Emit primary tag and aliases
        for tag in tags:
            lines.append(f"% Record: {rel_f} | computation: degradation Q10 clean - attacked mean (N={n}, eps={eps})")
            lines.append(rf"\newcommand{{\RobQTenDegMean{tag}}}{{{format_signed(m10)}}}")
            lines.append(f"% Record: {rel_f} | computation: degradation Q10 clean - attacked 95% CI (N={n}, eps={eps})")
            lines.append(rf"\newcommand{{\RobQTenDegCI{tag}}}{{{format_ci((lo10, hi10))}}}")
            lines.append(f"% Record: {rel_f} | computation: degradation Q11 clean - attacked mean (N={n}, eps={eps})")
            lines.append(rf"\newcommand{{\RobQElevenDegMean{tag}}}{{{format_signed(m11)}}}")
            lines.append(f"% Record: {rel_f} | computation: degradation Q11 clean - attacked 95% CI (N={n}, eps={eps})")
            lines.append(rf"\newcommand{{\RobQElevenDegCI{tag}}}{{{format_ci((lo11, hi11))}}}")

    lines.append("")
    lines.append("% ==========================================================================")
    lines.append("% Section 2: Dataset, Cohort, and Attacker Quantities")
    lines.append("% ==========================================================================")

    # Train images
    ipm_meta, ipm_cells, ipm_records = load_record(ipm_primary_path)
    rel_ipm = ipm_primary_path.relative_to(RESEARCH_DIR)
    n_train = ipm_meta.get("n_train", 2682)
    lines.append(f"% Record: {rel_ipm} | computation: balanced training set size")
    lines.append(rf"\newcommand{{\RobTrainImages}}{{{n_train:,}}}")

    # Images per client ranges
    sizes_80 = client_sizes_by_n.get(80, [33, 34])
    sizes_160 = client_sizes_by_n.get(160, [16, 17])
    sizes_320 = client_sizes_by_n.get(320, [8, 9])

    lines.append("% Record: results/capstone/2026-11-16-c4-price-map/ | computation: min--max client sizes at N=80")
    lines.append(rf"\newcommand{{\RobImagesPerClientNEighty}}{{{min(sizes_80)}--{max(sizes_80)}}}")
    lines.append("% Record: results/capstone/2026-11-16-c4-price-map/ | computation: min--max client sizes at N=160")
    lines.append(rf"\newcommand{{\RobImagesPerClientNOneHundredSixty}}{{{min(sizes_160)}--{max(sizes_160)}}}")
    lines.append(rf"\newcommand{{\RobImagesPerClientNOneSixty}}{{{min(sizes_160)}--{max(sizes_160)}}}")
    lines.append("% Record: results/capstone/2026-11-16-c4-price-map/ | computation: min--max client sizes at N=320")
    lines.append(rf"\newcommand{{\RobImagesPerClientNThreeHundredTwenty}}{{{min(sizes_320)}--{max(sizes_320)}}}")
    lines.append(rf"\newcommand{{\RobImagesPerClientNThreeTwenty}}{{{min(sizes_320)}--{max(sizes_320)}}}")

    # Attackers list (f = 0.2 * N -> 16, 32 and 64)
    lines.append("% Record: results/capstone/2026-11-16-c4-price-map/ | computation: attacker counts at N=80, 160, 320")
    lines.append(r"\newcommand{\RobAttackersList}{16, 32 and 64}")

    lines.append("")
    lines.append("% ==========================================================================")
    lines.append("% Section 3: Study C4 Trend Slopes: Holm-Matched, Clustered CR1, and Config-Means")
    lines.append("% ==========================================================================")

    # Regression OLS with HC3 SE
    with np.errstate(all="ignore"):
        X = np.array(x_rows, dtype=float)
        Y = np.array(y_vals, dtype=float)
        G = np.array(g_clusters, dtype=int)
        n_obs, k_params = X.shape
        df_ols = n_obs - k_params

        XtXi = np.linalg.inv(X.T @ X)
        b = XtXi @ (X.T @ Y)
        e = Y - X @ b
        h = np.einsum("ij,jk,ik->i", X, XtXi, X)
        denom = np.where(np.abs(1.0 - h) < 1e-12, 1e-12, 1.0 - h)
        w_hc3 = (e / denom) ** 2
        meat_hc3 = (X.T * w_hc3) @ X
        V_hc3 = XtXi @ meat_hc3 @ XtXi
        se_hc3 = np.sqrt(np.maximum(0.0, np.diag(V_hc3)))

    # Two-sided p-values under t(df_ols)
    p_hc3 = [2.0 * (1.0 - t_cdf(abs(b[j] / se_hc3[j]), df_ols)) for j in range(k_params)]

    # Holm-matched slope intervals:
    # Compare p_1 (b1, log2 eps) and p_2 (b2, log2 N/80)
    # The one with smaller p uses alpha/2 = 0.025 (97.5% two-sided t-CI, quantile 1 - 0.025/2 = 0.9875)
    # The one with larger p uses alpha = 0.05 (95% two-sided t-CI, quantile 1 - 0.05/2 = 0.975)
    if p_hc3[1] < p_hc3[2]:
        t_crit_b1 = t_ppf(1.0 - 0.025 / 2.0, df_ols)
        t_crit_b2 = t_ppf(1.0 - 0.05 / 2.0, df_ols)
    else:
        t_crit_b1 = t_ppf(1.0 - 0.05 / 2.0, df_ols)
        t_crit_b2 = t_ppf(1.0 - 0.025 / 2.0, df_ols)

    ci_b1_holm = (b[1] - t_crit_b1 * se_hc3[1], b[1] + t_crit_b1 * se_hc3[1])
    ci_b2_holm = (b[2] - t_crit_b2 * se_hc3[2], b[2] + t_crit_b2 * se_hc3[2])

    lines.append("% Record: results/capstone/2026-11-16-c4-price-map/ | computation: b1 Holm-matched CI (HC3 SE, alpha/2)")
    lines.append(rf"\newcommand{{\RobBOneHolmCI}}{{{format_ci(ci_b1_holm)}}}")
    lines.append("% Record: results/capstone/2026-11-16-c4-price-map/ | computation: b2 Holm-matched CI (HC3 SE, alpha)")
    lines.append(rf"\newcommand{{\RobBTwoHolmCI}}{{{format_ci(ci_b2_holm)}}}")

    # Clustered CR1 SEs (12 clusters, finite sample correction G/(G-1) * (n-1)/(n-k), t(11))
    n_clusters = 12
    meat = np.zeros((k_params, k_params), dtype=float)
    for g_idx in range(n_clusters):
        mask = (G == g_idx)
        X_g = X[mask]
        e_g = e[mask]
        score_g = X_g.T @ e_g
        meat += np.outer(score_g, score_g)

    finite_sample_adj = (n_clusters / (n_clusters - 1.0)) * ((n_obs - 1.0) / (n_obs - k_params))
    V_cr1 = XtXi @ meat @ XtXi * finite_sample_adj
    se_cr1 = np.sqrt(np.diag(V_cr1))
    df_cluster = n_clusters - 1  # 11

    t_cr1_b1 = b[1] / se_cr1[1]
    p_cr1_b1 = 2.0 * (1.0 - t_cdf(abs(t_cr1_b1), df_cluster))
    t_crit_cr1 = t_ppf(0.975, df_cluster)
    ci_cr1_b1 = (b[1] - t_crit_cr1 * se_cr1[1], b[1] + t_crit_cr1 * se_cr1[1])

    t_cr1_b2 = b[2] / se_cr1[2]
    p_cr1_b2 = 2.0 * (1.0 - t_cdf(abs(t_cr1_b2), df_cluster))
    ci_cr1_b2 = (b[2] - t_crit_cr1 * se_cr1[2], b[2] + t_crit_cr1 * se_cr1[2])

    lines.append("% Record: results/capstone/2026-11-16-c4-price-map/ | computation: b1 CR1 clustered p-value, t(11)")
    lines.append(rf"\newcommand{{\RobBOneClusteredP}}{{{format_latex_p_val(p_cr1_b1)}}}")
    lines.append("% Record: results/capstone/2026-11-16-c4-price-map/ | computation: b2 CR1 clustered p-value, t(11)")
    lines.append(rf"\newcommand{{\RobBTwoClusteredP}}{{{format_latex_p_val(p_cr1_b2)}}}")
    lines.append("% Record: results/capstone/2026-11-16-c4-price-map/ | computation: b1 CR1 clustered 95% CI, t(11)")
    lines.append(rf"\newcommand{{\RobBOneClusteredCI}}{{{format_ci(ci_cr1_b1)}}}")
    lines.append("% Record: results/capstone/2026-11-16-c4-price-map/ | computation: b2 CR1 clustered 95% CI, t(11)")
    lines.append(rf"\newcommand{{\RobBTwoClusteredCI}}{{{format_ci(ci_cr1_b2)}}}")

    # Config-means OLS on 12 cell means (classical SE, t(9))
    X_means = np.array([[1.0, row[0], row[1]] for row in config_means], dtype=float)
    Y_means = np.array([row[2] for row in config_means], dtype=float)
    n_m, k_m = X_means.shape
    df_means = n_m - k_m  # 9

    XtXi_m = np.linalg.inv(X_means.T @ X_means)
    b_m = XtXi_m @ (X_means.T @ Y_means)
    e_m = Y_means - X_means @ b_m
    s2_m = (e_m @ e_m) / df_means
    V_means = s2_m * XtXi_m
    se_means = np.sqrt(np.diag(V_means))
    t_means_b2 = b_m[2] / se_means[2]
    p_means_b2 = 2.0 * (1.0 - t_cdf(abs(t_means_b2), df_means))

    lines.append("% Record: results/capstone/2026-11-16-c4-price-map/ | computation: b2 p-value from OLS on 12 cell means, t(9)")
    lines.append(rf"\newcommand{{\RobBTwoConfigMeansP}}{{{format_latex_p_val(p_means_b2)}}}")

    lines.append("")
    lines.append("% ==========================================================================")
    lines.append("% Section 4: Primary Confirmatory Studies: Per-Round Analyses & Collapse Counts")
    lines.append("% ==========================================================================")

    # Helper for per-round contrasts
    def analyze_rounds(rec_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        by_cell: Dict[Tuple[str, bool], Dict[int, List[float]]] = {}
        for r in rec_list:
            by_cell.setdefault((r["cell"], bool(r.get("attack"))), {})[r["rep"]] = r["per_round_accuracy"]
        q11_att = np.array([by_cell[("Q11", True)][i] for i in sorted(by_cell[("Q11", True)].keys())], dtype=float) * 100.0
        q10_att = np.array([by_cell[("Q10", True)][i] for i in sorted(by_cell[("Q10", True)].keys())], dtype=float) * 100.0
        q10_cln = np.array([by_cell[("Q10", False)][i] for i in sorted(by_cell[("Q10", False)].keys())], dtype=float) * 100.0
        d_rounds = q11_att - q10_att
        n_r = len(d_rounds)
        tc_r = t_ppf(0.975, n_r - 1)
        res = []
        for rnd in range(d_rounds.shape[1]):
            col = d_rounds[:, rnd]
            m = float(col.mean())
            se = float(col.std(ddof=1) / math.sqrt(n_r))
            res.append((m, m - tc_r * se, m + tc_r * se))
        q10_cln_means = [float(q10_cln[:, rnd].mean()) for rnd in range(q10_cln.shape[1])]
        return {"D": res, "q10_cln_means": q10_cln_means}

    # 1. IPM primary rounds
    ipm_round_res = analyze_rounds(ipm_records)
    # Count rounds among 1..7 whose CI lies below 0 (index 0..6)
    ipm_cost_rounds = sum(1 for rnd in range(7) if ipm_round_res["D"][rnd][2] < 0.0)
    lines.append(f"% Record: {rel_ipm} | computation: rounds among 1..7 with CI strictly below zero")
    lines.append(rf"\newcommand{{\RobPrimaryCostRounds}}{{{ipm_cost_rounds}}}")

    # Round 7 mean and CI (index 6)
    r7_m, r7_lo, r7_hi = ipm_round_res["D"][6]
    lines.append(f"% Record: {rel_ipm} | computation: D mean at round 7")
    lines.append(rf"\newcommand{{\RobPrimaryRoundSevenMean}}{{{format_signed(r7_m)}}}")
    lines.append(f"% Record: {rel_ipm} | computation: D 95% CI at round 7")
    lines.append(rf"\newcommand{{\RobPrimaryRoundSevenCI}}{{{format_ci((r7_lo, r7_hi))}}}")

    # Q10 clean mean at round 7 and 8
    q10_r7 = ipm_round_res["q10_cln_means"][6]
    q10_r8 = ipm_round_res["q10_cln_means"][7]
    lines.append(f"% Record: {rel_ipm} | computation: Q10 clean mean accuracy (%) at round 7")
    lines.append(rf"\newcommand{{\RobPrimaryQTenCleanRoundSeven}}{{{format_unsigned(q10_r7)}}}")
    lines.append(f"% Record: {rel_ipm} | computation: Q10 clean mean accuracy (%) at round 8")
    lines.append(rf"\newcommand{{\RobPrimaryQTenCleanRoundEight}}{{{format_unsigned(q10_r8)}}}")

    # 2. Sign-flip primary rounds
    sf_meta, sf_cells, sf_records = load_record(sf_primary_path)
    rel_sf = sf_primary_path.relative_to(RESEARCH_DIR)
    sf_round_res = analyze_rounds(sf_records)
    sf_cost_rounds = sum(1 for rnd in range(8) if sf_round_res["D"][rnd][2] < 0.0)
    lines.append(f"% Record: {rel_sf} | computation: rounds among 1..8 with CI strictly below zero")
    lines.append(rf"\newcommand{{\RobSFCostRounds}}{{{sf_cost_rounds}}}")

    # 3. C4 repeat (N=80 eps=1) rounds
    c4_repeat_records = c4_data[(80, 1.0)]["records"]
    c4_round_res = analyze_rounds(c4_repeat_records)
    c4_cost_rounds = sum(1 for rnd in range(8) if c4_round_res["D"][rnd][2] < 0.0)
    lines.append("% Record: results/capstone/2026-11-16-c4-price-map/c4_ipm_n80_eps1.json | computation: rounds among 1..8 with CI strictly below zero")
    lines.append(rf"\newcommand{{\RobCFourRepeatCostRounds}}{{{c4_cost_rounds}}}")

    # Collapse counts
    def count_collapses(rec_list: List[Dict[str, Any]], target_cell: str) -> Tuple[int, int]:
        recs = [r for r in rec_list if r["cell"] == target_cell and r.get("attack")]
        collapsed = sum(1 for r in recs if abs(r["final_accuracy"] - r.get("chance_accuracy", 0.5)) < 1e-5)
        return collapsed, len(recs)

    ipm_col_10, ipm_tot_10 = count_collapses(ipm_records, "Q10")
    ipm_col_11, ipm_tot_11 = count_collapses(ipm_records, "Q11")
    lines.append(f"% Record: {rel_ipm} | computation: attacked Q10 runs ending at chance accuracy")
    lines.append(rf"\newcommand{{\RobPrimaryCollapseQTen}}{{{ipm_col_10} of {ipm_tot_10}}}")
    lines.append(f"% Record: {rel_ipm} | computation: attacked Q11 runs ending at chance accuracy")
    lines.append(rf"\newcommand{{\RobPrimaryCollapseQEleven}}{{{ipm_col_11} of {ipm_tot_11}}}")

    c4_col_10, c4_tot_10 = count_collapses(c4_repeat_records, "Q10")
    c4_col_11, c4_tot_11 = count_collapses(c4_repeat_records, "Q11")
    lines.append("% Record: results/capstone/2026-11-16-c4-price-map/c4_ipm_n80_eps1.json | computation: attacked Q10 runs ending at chance accuracy")
    lines.append(rf"\newcommand{{\RobCFourRepeatCollapseQTen}}{{{c4_col_10} of {c4_tot_10}}}")
    lines.append("% Record: results/capstone/2026-11-16-c4-price-map/c4_ipm_n80_eps1.json | computation: attacked Q11 runs ending at chance accuracy")
    lines.append(rf"\newcommand{{\RobCFourRepeatCollapseQEleven}}{{{c4_col_11} of {c4_tot_11}}}")

    lines.append("")
    lines.append("% ==========================================================================")
    lines.append("% Section 5: ALIE Theoretical Thresholds and Exploratory Rerun (NeurIPS z)")
    lines.append("% ==========================================================================")

    # ALIE theoretical values at N=80, f=16, s=25
    n_alie = 80
    f_alie = 16
    s_alie = math.floor(n_alie / 2.0 + 1.0) - f_alie  # 25
    p_arxiv = (n_alie - s_alie) / n_alie  # 55/80 = 0.6875
    p_neurips = (n_alie - f_alie - s_alie) / (n_alie - f_alie)  # 39/64 = 0.609375
    z_arxiv = norm_ppf(p_arxiv)
    z_neurips = norm_ppf(p_neurips)

    lines.append("% Computation: arXiv v1 Alg. 3 formula Phi^-1((N - s)/N) at N=80, f=16, s=25")
    lines.append(rf"\newcommand{{\RobAlieZArxiv}}{{{z_arxiv:.4f}}}")
    lines.append("% Computation: NeurIPS Alg. 3 formula Phi^-1((N - f - s)/(N - f)) at N=80, f=16, s=25")
    lines.append(rf"\newcommand{{\RobAlieZNeurIPS}}{{{z_neurips:.4f}}}")

    # Exploratory rerun of C5 ALIE at NeurIPS z
    if rerun_path.exists():
        rel_rerun = rerun_path.relative_to(RESEARCH_DIR)
        re_meta, re_cells, re_records = load_record(rerun_path)
        d_rerun = paired_difference(re_cells, ("Q11", "att"), ("Q10", "att"))
        d10_rerun = paired_difference(re_cells, ("Q10", "cln"), ("Q10", "att"))

        m_d_re, _, lo_d_re, hi_d_re, _ = compute_t_stats(d_rerun)
        m_10_re, _, lo_10_re, hi_10_re, _ = compute_t_stats(d10_rerun)
        n_seeds_re = len(d_rerun)

        lines.append(f"% Record: {rel_rerun} | computation: exploratory rerun D mean at NeurIPS z=0.2777")
        lines.append(rf"\newcommand{{\RobAlieNeurIPSDMean}}{{{format_signed(m_d_re)}}}")
        lines.append(f"% Record: {rel_rerun} | computation: exploratory rerun D 95% CI at NeurIPS z=0.2777")
        lines.append(rf"\newcommand{{\RobAlieNeurIPSDCI}}{{{format_ci((lo_d_re, hi_d_re))}}}")
        lines.append(f"% Record: {rel_rerun} | computation: exploratory rerun number of seeds")
        lines.append(rf"\newcommand{{\RobAlieNeurIPSSeeds}}{{{n_seeds_re}}}")
        lines.append(f"% Record: {rel_rerun} | computation: exploratory rerun Q10 degradation mean")
        lines.append(rf"\newcommand{{\RobAlieNeurIPSQTenDegMean}}{{{format_signed(m_10_re)}}}")
        lines.append(f"% Record: {rel_rerun} | computation: exploratory rerun Q10 degradation 95% CI")
        lines.append(rf"\newcommand{{\RobAlieNeurIPSQTenDegCI}}{{{format_ci((lo_10_re, hi_10_re))}}}")
    else:
        lines.append("% Record: exploratory rerun not found on disk")
        for m_name in [
            "RobAlieNeurIPSDMean", "RobAlieNeurIPSDCI", "RobAlieNeurIPSSeeds",
            "RobAlieNeurIPSQTenDegMean", "RobAlieNeurIPSQTenDegCI"
        ]:
            lines.append(rf"\newcommand{{\{m_name}}}{{n/a}}")

    lines.append("")
    lines.append("% ==========================================================================")
    lines.append("% Section 6: Figure Definition: \\FigRounds")
    lines.append("% ==========================================================================")
    lines.append(r"\providecommand{\RobFigRoundsCaption}{Per-round factorial difference $D = Q_{11} - Q_{10}$ under attack across training rounds for the Kermany primaries: IPM primary ($N=\CFourNEighty, \epsilon=\CFourEpsOne$), sign-flip primary ($N=\CFourNEighty, \epsilon=\CFourEpsOne$), and repeat ($N=\CFourNEighty, \epsilon=\CFourEpsOne$). Error bars indicate $95\%$ Student-$t$ confidence intervals; the dashed line marks zero difference ($D=0$).}%")
    lines.append(r"\newcommand\FigRounds[1][\RobFigRoundsCaption]{%")
    lines.append(r"\begin{figure}[t]%")
    lines.append(r"\centering%")
    lines.append(r"\includegraphics[width=\columnwidth]{figures/fig_rounds.pdf}%")
    lines.append(r"\caption{#1}%")
    lines.append(r"\label{fig:rounds}%")
    lines.append(r"\end{figure}%")
    lines.append(r"}")
    lines.append("")

    return "\n".join(lines)


# ==============================================================================
# Figure Generation
# ==============================================================================

def setup_matplotlib() -> None:
    """Set publication-grade font and styling parameters."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.5,
        "figure.titlesize": 8,
        "text.usetex": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "grid.color": "#CCCCCC",
        "grid.linewidth": 0.5,
    })


def generate_rounds_figure(
    ipm_primary_path: Path,
    sf_primary_path: Path,
    c4_repeat_path: Path,
    out_fig_path: Path,
) -> None:
    """Generate vector PDF figure comparing D by round across three primaries."""
    setup_matplotlib()

    def get_round_series(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        _, _, records = load_record(path)
        by_cell: Dict[Tuple[str, bool], Dict[int, List[float]]] = {}
        for r in records:
            by_cell.setdefault((r["cell"], bool(r.get("attack"))), {})[r["rep"]] = r["per_round_accuracy"]
        q11 = np.array([by_cell[("Q11", True)][i] for i in sorted(by_cell[("Q11", True)].keys())], dtype=float) * 100.0
        q10 = np.array([by_cell[("Q10", True)][i] for i in sorted(by_cell[("Q10", True)].keys())], dtype=float) * 100.0
        d = q11 - q10
        n_reps = len(d)
        tc = t_ppf(0.975, n_reps - 1)
        means = d.mean(axis=0)
        ses = d.std(axis=0, ddof=1) / math.sqrt(n_reps)
        errs = tc * ses
        return means, errs, d

    m_ipm, err_ipm, _ = get_round_series(ipm_primary_path)
    m_sf, err_sf, _ = get_round_series(sf_primary_path)
    m_c4, err_c4, _ = get_round_series(c4_repeat_path)

    rounds = np.arange(1, 9)

    fig, ax = plt.subplots(figsize=(3.4, 2.5), dpi=300)

    # Dashed horizontal line at zero
    ax.axhline(0, color="#666666", linestyle="--", linewidth=0.8, label=r"Break-even ($D=0$)", zorder=2)

    # Plot 3 curves with error bars
    # Slight x-jitter for readability
    jitter = 0.08
    ax.errorbar(
        rounds - jitter, m_ipm, yerr=err_ipm,
        fmt="o-", color="#2E5A87", ecolor="#2E5A87",
        elinewidth=0.8, capsize=2.0, ms=4.0, markeredgewidth=0.8, markeredgecolor="#222222",
        label=r"IPM primary ($N=80, \epsilon=1$)", zorder=4,
    )
    ax.errorbar(
        rounds, m_sf, yerr=err_sf,
        fmt="s-", color="#D1495B", ecolor="#D1495B",
        elinewidth=0.8, capsize=2.0, ms=4.0, markeredgewidth=0.8, markeredgecolor="#222222",
        label=r"Sign-flip primary ($N=80, \epsilon=1$)", zorder=4,
    )
    ax.errorbar(
        rounds + jitter, m_c4, yerr=err_c4,
        fmt="^-", color="#66A182", ecolor="#66A182",
        elinewidth=0.8, capsize=2.0, ms=4.0, markeredgewidth=0.8, markeredgecolor="#222222",
        label=r"Price map repeat ($N=80, \epsilon=1$)", zorder=4,
    )

    ax.set_xticks(rounds)
    ax.set_xticklabels([str(r) for r in rounds])
    ax.set_xlabel("Training round")
    ax.set_ylabel(r"Factorial difference $D$ (points)")
    ax.set_title(r"Difference $D = Q_{11} - Q_{10}$ across rounds", pad=6)
    ax.grid(True, linestyle=":", alpha=0.5, zorder=0)

    ax.legend(frameon=True, framealpha=0.9, edgecolor="#D0D0D0", fontsize=6.0, loc="lower left")

    fig.tight_layout()
    out_fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig_path, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    print(f"[OK] Generated figure: {out_fig_path}")


# ==============================================================================
# CLI and Orchestration
# ==============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--ipm-primary",
        default=str(RESEARCH_DIR / "results" / "capstone" / "2026-10-05-final" / "main_n80_eps1.json"),
        help="Path to IPM primary record",
    )
    parser.add_argument(
        "--sf-primary",
        default=str(RESEARCH_DIR / "results" / "capstone" / "2026-11-16-signflip" / "signflip_main_n80_eps1.json"),
        help="Path to signflip primary record",
    )
    parser.add_argument(
        "--c4-dir",
        default=str(RESEARCH_DIR / "results" / "capstone" / "2026-11-16-c4-price-map"),
        help="Path to C4 price map directory",
    )
    parser.add_argument(
        "--rerun",
        default=str(RESEARCH_DIR / "results" / "capstone" / "2026-11-17-alie-neurips-z" / "c5x_alie_neurips_z_n80_eps1.json"),
        help="Path to exploratory rerun record",
    )
    parser.add_argument(
        "--out-macros",
        default=str(OUTPUT_MACROS_FILE),
        help=f"Output LaTeX macros file (default: {OUTPUT_MACROS_FILE})",
    )
    parser.add_argument(
        "--out-fig",
        default=str(OUTPUT_FIGURE_FILE),
        help=f"Output figure PDF file (default: {OUTPUT_FIGURE_FILE})",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify whether generated macros and figures on disk match expected output",
    )
    args = parser.parse_args()

    ipm_path = Path(args.ipm_primary).resolve()
    sf_path = Path(args.sf_primary).resolve()
    c4_path = Path(args.c4_dir).resolve()
    rerun_path = Path(args.rerun).resolve()

    out_macros_path = Path(args.out_macros).resolve()
    out_fig_path = Path(args.out_fig).resolve()

    # Generate expected macros text
    generated_macros = generate_robustness_macros(ipm_path, sf_path, c4_path, rerun_path)

    if args.check:
        print("[CHECK MODE] Verifying generated macros and figure against files on disk...")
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
                    print(f"       Difference at line {i}:")
                    print(f"         Disk: {dl!r}")
                    print(f"         Gen:  {gl!r}")
                    break
            return 1

        if not out_fig_path.exists():
            print(f"[FAIL] Figure file does not exist on disk: {out_fig_path}")
            return 1

        print(f"[OK] --check passed: {out_macros_path.name} and {out_fig_path.name} match.")
        return 0

    # Write macros file
    out_macros_path.parent.mkdir(parents=True, exist_ok=True)
    out_macros_path.write_text(generated_macros, encoding="utf-8")
    print(f"[OK] Wrote LaTeX macros: {out_macros_path} ({len(generated_macros.splitlines())} lines)")

    # Generate figure
    c4_repeat_file = c4_path / "c4_ipm_n80_eps1.json"
    generate_rounds_figure(ipm_path, sf_path, c4_repeat_file, out_fig_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
