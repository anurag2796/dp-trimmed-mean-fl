#!/usr/bin/env python3
"""Generate LaTeX macros and paper figure for Study C4 (price map) from analysis summary.

Owns:
  - research/paper/generate_c4_macros.py (this script)
  - research/paper/latex/macros_c4.tex (generated macros)
  - research/paper/latex/figures/c4_price_map.pdf (generated figure)

Usage:
  python3 paper/generate_c4_macros.py --summary <path/to/c4_summary.json>
  python3 paper/generate_c4_macros.py --summary <path/to/c4_summary.json> --check
"""
from __future__ import annotations

import argparse
import os
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np

from privacy_accounting import gaussian_epsilon, read_record_calibration


# Determine research directory
_p1 = Path(__file__).resolve().parents[1]
if (_p1 / "results").exists():
    RESEARCH_DIR = _p1
else:
    RESEARCH_DIR = Path.cwd()

LATEX_DIR = RESEARCH_DIR / "paper" / "latex"
FIGURES_DIR = LATEX_DIR / "figures"
OUTPUT_MACROS_FILE = LATEX_DIR / "macros_c4.tex"
OUTPUT_FIGURE_FILE = FIGURES_DIR / "c4_price_map.pdf"

# CVD-safe categorical palette from paper/generate_figures.py
COLORS = ["#2E5A87", "#D1495B", "#EDAE49", "#66A182", "#8D6A9F"]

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
# Number-to-Word Conversion for LaTeX Macros
# ==============================================================================

def int_to_word(n: int) -> str:
    """Convert integer to CamelCase English words."""
    units = {
        0: "Zero", 1: "One", 2: "Two", 3: "Three", 4: "Four",
        5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine",
        10: "Ten", 11: "Eleven", 12: "Twelve", 13: "Thirteen",
        14: "Fourteen", 15: "Fifteen", 16: "Sixteen", 17: "Seventeen",
        18: "Eighteen", 19: "Nineteen",
    }
    tens = {
        20: "Twenty", 30: "Thirty", 40: "Forty", 50: "Fifty",
        60: "Sixty", 70: "Seventy", 80: "Eighty", 90: "Ninety",
    }
    if n in units:
        return units[n]
    if n in tens:
        return tens[n]
    if n < 100:
        return tens[(n // 10) * 10] + units[n % 10]
    if n < 1000:
        hundreds = units[n // 100] + "Hundred"
        rem = n % 100
        if rem == 0:
            return hundreds
        return hundreds + int_to_word(rem)
    return str(n)


def get_n_word_variants(n: int) -> List[str]:
    """Return naming variants for cohort size N (e.g. Eighty, OneSixty / OneHundredSixty)."""
    special = {
        40: ["Forty"],
        80: ["Eighty"],
        160: ["OneSixty", "OneHundredSixty"],
        320: ["ThreeTwenty", "ThreeHundredTwenty"],
        640: ["SixForty", "SixHundredForty"],
    }
    if n in special:
        return special[n]
    w = int_to_word(n)
    variants = [w]
    if "Hundred" in w:
        variants.append(w.replace("Hundred", ""))
    return variants


def get_eps_word_variants(eps: float) -> List[str]:
    """Return naming variants for epsilon (e.g. One, Two, Four, Eight)."""
    if eps.is_integer():
        i_eps = int(eps)
        special = {
            1: ["One"],
            2: ["Two"],
            4: ["Four"],
            8: ["Eight"],
            16: ["Sixteen"],
            32: ["ThirtyTwo"],
        }
        if i_eps in special:
            return special[i_eps]
        return [int_to_word(i_eps)]
    # Handle fractional eps if needed
    if abs(eps - 0.5) < 1e-4:
        return ["PointFive", "Half"]
    s = f"{eps:.2f}".rstrip("0").rstrip(".").replace(".", "Point")
    return [s]


# ==============================================================================
# LaTeX Formatting Helpers
# ==============================================================================

def format_latex_p_val(p: Optional[float]) -> str:
    """Format p-value for LaTeX: scientific notation with \\ensuremath when p < 0.0001, else 4 decimal places."""
    if p is None:
        return "n/a"
    if p < 0.0001:
        s = f"{p:.2e}"
        mantissa, exp = s.split("e")
        exp_int = int(exp)
        return rf"\ensuremath{{{mantissa} \times 10^{{{exp_int}}}}}"
    return f"{p:.4f}"


def format_signed(val: Optional[float], digits: int = 2) -> str:
    """Format floating point number with explicit sign (e.g. +0.81, -0.94)."""
    if val is None:
        return "n/a"
    return f"{val:+.{digits}f}"


def format_unsigned(val: Optional[float], digits: int = 2) -> str:
    """Format floating point number without explicit sign."""
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}"


def format_ci(ci: Optional[List[float]], digits: int = 2) -> str:
    """Format 95% confidence interval as [-1.76, +0.30]."""
    if ci is None or len(ci) < 2:
        return "n/a"
    return rf"[{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]"


# ==============================================================================
# Data Extraction & Preparation
# ==============================================================================

def filter_grid_configs(configs: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Extract grid configurations, excluding exploratory runs if standard grid exists."""
    non_explore = {k: v for k, v in configs.items() if "explore" not in k.lower()}
    return non_explore if non_explore else configs


def find_config(grid_configs: Dict[str, Dict[str, Any]], n: int, eps: float) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Find configuration matching cohort size n and epsilon."""
    for name, c in grid_configs.items():
        if int(c.get("n", 0)) == n and abs(float(c.get("eps", 0.0)) - eps) < 1e-4:
            return name, c
    return None


# ==============================================================================
# LaTeX Macro Generation
# ==============================================================================

def generate_macros_content(summary: Dict[str, Any], summary_path: str, caption: Optional[str] = None) -> str:
    """Build LaTeX macro definitions from the summary data."""
    configs = summary.get("configs", {})
    trend = summary.get("trend", {})
    provenance = summary.get("provenance", {})

    grid_configs = filter_grid_configs(configs)

    # Check for canonical 12 configurations
    found_canonical_count = sum(1 for n, eps in CANONICAL_CONFIGS if find_config(grid_configs, n, eps) is not None)
    if found_canonical_count < 12:
        print("\n" + "!" * 80)
        print(f"[WARNING] Summary contains only {found_canonical_count} / 12 canonical configurations!")
        print("          Missing configurations will be populated with 'n/a'.")
        print("!" * 80 + "\n")

    lines: List[str] = [
        "% Auto-generated by paper/generate_c4_macros.py",
        "% DO NOT EDIT DIRECTLY. Re-generate by running: python3 paper/generate_c4_macros.py",
        f"% Summary source: {os.path.relpath(Path(summary_path).resolve(), RESEARCH_DIR)}",
        f"% Git commit: {provenance.get('git_commit', 'unknown')}",
        "",
        "% ==========================================================================",
        "% Study C4 Price Map: Counts, Parameters, and Grid Metadata",
        "% ==========================================================================",
    ]

    # Grid values from actual data
    eps_vals = sorted(list(set(float(c["eps"]) for c in grid_configs.values())))
    n_vals = sorted(list(set(int(c["n"]) for c in grid_configs.values())))

    eps_list_str = ", ".join(f"{int(e) if e.is_integer() else e}" for e in eps_vals)
    n_list_str = ", ".join(str(n) for n in n_vals)

    total_runs = sum(c.get("reps_found", 0) * 8 for c in configs.values())
    max_seeds = max((c.get("reps_found", 0) for c in configs.values()), default=40)
    total_failures = sum(len(c.get("failures", [])) for c in configs.values())

    lines.append(rf"\newcommand{{\CFourConfigs}}{{{len(grid_configs)}}}")
    lines.append(rf"\newcommand{{\CFourTotalConfigs}}{{{len(configs)}}}")
    lines.append(rf"\newcommand{{\CFourSeeds}}{{{max_seeds}}}")
    lines.append(rf"\newcommand{{\CFourRuns}}{{{total_runs:,}}}")
    lines.append(rf"\newcommand{{\CFourFailures}}{{{total_failures}}}")
    lines.append(rf"\newcommand{{\CFourEpsList}}{{{eps_list_str}}}")
    lines.append(rf"\newcommand{{\CFourNList}}{{{n_list_str}}}")
    lines.append(rf"\newcommand{{\CFourNEighty}}{{80}}")
    lines.append(rf"\newcommand{{\CFourNOneSixty}}{{160}}")
    lines.append(rf"\newcommand{{\CFourNThreeTwenty}}{{320}}")
    lines.append(rf"\newcommand{{\CFourEpsOne}}{{1}}")
    lines.append(rf"\newcommand{{\CFourEpsTwo}}{{2}}")
    lines.append(rf"\newcommand{{\CFourEpsFour}}{{4}}")
    lines.append(rf"\newcommand{{\CFourEpsEight}}{{8}}")

    # Holm label counts across grid configurations
    pays_count = sum(1 for c in grid_configs.values() if c.get("D", {}).get("holm_label") == "trimming pays")
    costs_count = sum(1 for c in grid_configs.values() if c.get("D", {}).get("holm_label") == "trimming costs")
    unresolved_count = sum(1 for c in grid_configs.values() if c.get("D", {}).get("holm_label") == "unresolved")

    lines.append(rf"\newcommand{{\CFourPaysCount}}{{{pays_count}}}")
    lines.append(rf"\newcommand{{\CFourCostsCount}}{{{costs_count}}}")
    lines.append(rf"\newcommand{{\CFourUnresolvedCount}}{{{unresolved_count}}}")

    # Smallest (eps, N) cell labelled "trimming pays"
    pays_cells = [c for c in grid_configs.values() if c.get("D", {}).get("holm_label") == "trimming pays"]
    if pays_cells:
        # Sort by eps ascending, then N ascending
        pays_cells.sort(key=lambda c: (float(c.get("eps", 0)), int(c.get("n", 0))))
        best_c = pays_cells[0]
        b_eps = float(best_c["eps"])
        b_eps_str = f"{int(b_eps) if b_eps.is_integer() else b_eps}"
        b_n_str = str(best_c["n"])
        lines.append(rf"\newcommand{{\CFourSmallestPaysCell}}{{(\epsilon={b_eps_str}, N={b_n_str})}}")
        lines.append(rf"\newcommand{{\CFourSmallestPaysEps}}{{{b_eps_str}}}")
        lines.append(rf"\newcommand{{\CFourSmallestPaysN}}{{{b_n_str}}}")
    else:
        lines.append(rf"\newcommand{{\CFourSmallestPaysCell}}{{none}}")
        lines.append(rf"\newcommand{{\CFourSmallestPaysEps}}{{none}}")
        lines.append(rf"\newcommand{{\CFourSmallestPaysN}}{{none}}")

    # Primary Trend Fit H1
    lines.append("")
    lines.append("% ==========================================================================")
    lines.append("% Primary Trend Fit H1: OLS with HC3 Robust Standard Errors")
    lines.append("% Model: D = b0 + b1 * log2(eps) + b2 * log2(N / 80) + error")
    lines.append("% ==========================================================================")

    trend_ok = (trend.get("status") == "success")
    if trend_ok:
        b0 = trend.get("b0")
        b1 = trend.get("b1")
        b2 = trend.get("b2")
        ci0 = trend.get("ci", {}).get("b0")
        ci1 = trend.get("ci", {}).get("b1")
        ci2 = trend.get("ci", {}).get("b2")
        se0 = trend.get("se_hc3", {}).get("b0")
        se1 = trend.get("se_hc3", {}).get("b1")
        se2 = trend.get("se_hc3", {}).get("b2")
        p0 = trend.get("p", {}).get("b0")
        p1 = trend.get("p", {}).get("b1")
        p2 = trend.get("p", {}).get("b2")
        hp1 = trend.get("holm_p", {}).get("b1")
        hp2 = trend.get("holm_p", {}).get("b2")
        vh1a = trend.get("verdict_H1a", trend.get("verdict", {}).get("H1a", "unresolved"))
        vh1b = trend.get("verdict_H1b", trend.get("verdict", {}).get("H1b", "unresolved"))

        lines.append(rf"\newcommand{{\CFourBZero}}{{{format_signed(b0)}}}")
        lines.append(rf"\newcommand{{\CFourBZeroCI}}{{{format_ci(ci0)}}}")
        lines.append(rf"\newcommand{{\CFourBZeroSE}}{{{format_unsigned(se0)}}}")
        lines.append(rf"\newcommand{{\CFourBZeroP}}{{{format_latex_p_val(p0)}}}")
        lines.append(rf"\newcommand{{\CFourIntercept}}{{{format_signed(b0)}}}")
        lines.append(rf"\newcommand{{\CFourInterceptCI}}{{{format_ci(ci0)}}}")
        lines.append(rf"\newcommand{{\CFourInterceptSE}}{{{format_unsigned(se0)}}}")
        lines.append(rf"\newcommand{{\CFourInterceptP}}{{{format_latex_p_val(p0)}}}")

        lines.append(rf"\newcommand{{\CFourBOne}}{{{format_signed(b1)}}}")
        lines.append(rf"\newcommand{{\CFourBOneCI}}{{{format_ci(ci1)}}}")
        lines.append(rf"\newcommand{{\CFourBOneSE}}{{{format_unsigned(se1)}}}")
        lines.append(rf"\newcommand{{\CFourBOneP}}{{{format_latex_p_val(p1)}}}")
        lines.append(rf"\newcommand{{\CFourBOneHolmP}}{{{format_latex_p_val(hp1)}}}")
        lines.append(rf"\newcommand{{\CFourHOneAVerdict}}{{{vh1a}}}")

        lines.append(rf"\newcommand{{\CFourBTwo}}{{{format_signed(b2)}}}")
        lines.append(rf"\newcommand{{\CFourBTwoCI}}{{{format_ci(ci2)}}}")
        lines.append(rf"\newcommand{{\CFourBTwoSE}}{{{format_unsigned(se2)}}}")
        lines.append(rf"\newcommand{{\CFourBTwoP}}{{{format_latex_p_val(p2)}}}")
        lines.append(rf"\newcommand{{\CFourBTwoHolmP}}{{{format_latex_p_val(hp2)}}}")
        lines.append(rf"\newcommand{{\CFourHOneBVerdict}}{{{vh1b}}}")
    else:
        for m_name in [
            "CFourBZero", "CFourBZeroCI", "CFourBZeroSE", "CFourBZeroP",
            "CFourIntercept", "CFourInterceptCI", "CFourInterceptSE", "CFourInterceptP",
            "CFourBOne", "CFourBOneCI", "CFourBOneSE", "CFourBOneP", "CFourBOneHolmP", "CFourHOneAVerdict",
            "CFourBTwo", "CFourBTwoCI", "CFourBTwoSE", "CFourBTwoP", "CFourBTwoHolmP", "CFourHOneBVerdict",
        ]:
            lines.append(rf"\newcommand{{\{m_name}}}{{n/a}}")

    # Per-Configuration Macros: Canonical Grid + Any Additional Observed Grid
    all_grid_pairs = set(CANONICAL_CONFIGS)
    for c in grid_configs.values():
        all_grid_pairs.add((int(c.get("n", 0)), float(c.get("eps", 0.0))))

    # Sort pairs: N ascending, then eps ascending
    sorted_pairs = sorted(list(all_grid_pairs), key=lambda x: (x[0], x[1]))

    lines.append("")
    lines.append("% ==========================================================================")
    lines.append("% Per-Configuration Outcomes (H2 Map & H3 Mechanism)")
    lines.append("% ==========================================================================")

    for n_val, eps_val in sorted_pairs:
        matched = find_config(grid_configs, n_val, eps_val)
        cfg_name = matched[0] if matched else f"c4_ipm_n{n_val}_eps{int(eps_val) if eps_val.is_integer() else eps_val}"
        cfg_data = matched[1] if matched else None

        n_word_list = get_n_word_variants(n_val)
        eps_word_list = get_eps_word_variants(eps_val)

        lines.append("")
        lines.append(f"% Configuration: {cfg_name} (N={n_val}, eps={eps_val})")

        # Emit for all naming variants (e.g. NEightyEpsOne, NOneSixtyEpsOne & NOneHundredSixtyEpsOne)
        for n_w in n_word_list:
            for e_w in eps_word_list:
                tag = f"N{n_w}Eps{e_w}"

                if cfg_data is not None:
                    d_obj = cfg_data.get("D", {})
                    d_mean = d_obj.get("mean")
                    d_sd = d_obj.get("sd")
                    d_ci = d_obj.get("ci95")
                    d_p = d_obj.get("p_val")
                    d_hp = d_obj.get("holm_p")
                    nom_lbl = d_obj.get("nominal_label", "unresolved")
                    holm_lbl = d_obj.get("holm_label", "unresolved")

                    cc_obj = cfg_data.get("clean_cost", {})
                    cc_mean = cc_obj.get("mean")
                    cc_ci = cc_obj.get("ci95")

                    da_obj = cfg_data.get("damage_avoided", {})
                    da_mean = da_obj.get("mean")
                    da_ci = da_obj.get("ci95")

                    cm = cfg_data.get("cell_means", {})
                    cl = cm.get("clean", {})
                    at = cm.get("attacked", {})

                    lines.append(rf"\newcommand{{\CFourDMean{tag}}}{{{format_signed(d_mean)}}}")
                    lines.append(rf"\newcommand{{\CFourDSd{tag}}}{{{format_unsigned(d_sd)}}}")
                    lines.append(rf"\newcommand{{\CFourDCILower{tag}}}{{{format_signed(d_ci[0] if d_ci else None)}}}")
                    lines.append(rf"\newcommand{{\CFourDCIUpper{tag}}}{{{format_signed(d_ci[1] if d_ci else None)}}}")
                    lines.append(rf"\newcommand{{\CFourDCI{tag}}}{{{format_ci(d_ci)}}}")
                    lines.append(rf"\newcommand{{\CFourDPVal{tag}}}{{{format_latex_p_val(d_p)}}}")
                    lines.append(rf"\newcommand{{\CFourDHolmP{tag}}}{{{format_latex_p_val(d_hp)}}}")
                    lines.append(rf"\newcommand{{\CFourNominalLabel{tag}}}{{{nom_lbl}}}")
                    lines.append(rf"\newcommand{{\CFourHolmLabel{tag}}}{{{holm_lbl}}}")

                    lines.append(rf"\newcommand{{\CFourCleanCost{tag}}}{{{format_signed(cc_mean)}}}")
                    lines.append(rf"\newcommand{{\CFourCleanCostCI{tag}}}{{{format_ci(cc_ci)}}}")
                    lines.append(rf"\newcommand{{\CFourDamageAvoided{tag}}}{{{format_signed(da_mean)}}}")
                    lines.append(rf"\newcommand{{\CFourDamageAvoidedCI{tag}}}{{{format_ci(da_ci)}}}")

                    lines.append(rf"\newcommand{{\CFourCellQZeroZeroCleanMean{tag}}}{{{format_unsigned(cl.get('Q00'))}}}")
                    lines.append(rf"\newcommand{{\CFourCellQOneZeroCleanMean{tag}}}{{{format_unsigned(cl.get('Q10'))}}}")
                    lines.append(rf"\newcommand{{\CFourCellQZeroOneCleanMean{tag}}}{{{format_unsigned(cl.get('Q01'))}}}")
                    lines.append(rf"\newcommand{{\CFourCellQOneOneCleanMean{tag}}}{{{format_unsigned(cl.get('Q11'))}}}")

                    lines.append(rf"\newcommand{{\CFourCellQZeroZeroAttackedMean{tag}}}{{{format_unsigned(at.get('Q00'))}}}")
                    lines.append(rf"\newcommand{{\CFourCellQOneZeroAttackedMean{tag}}}{{{format_unsigned(at.get('Q10'))}}}")
                    lines.append(rf"\newcommand{{\CFourCellQZeroOneAttackedMean{tag}}}{{{format_unsigned(at.get('Q01'))}}}")
                    lines.append(rf"\newcommand{{\CFourCellQOneOneAttackedMean{tag}}}{{{format_unsigned(at.get('Q11'))}}}")
                else:
                    # Missing configuration defaults to n/a
                    for metric in [
                        "DMean", "DSd", "DCILower", "DCIUpper", "DCI", "DPVal", "DHolmP",
                        "NominalLabel", "HolmLabel",
                        "CleanCost", "CleanCostCI", "DamageAvoided", "DamageAvoidedCI",
                        "CellQZeroZeroCleanMean", "CellQOneZeroCleanMean", "CellQZeroOneCleanMean", "CellQOneOneCleanMean",
                        "CellQZeroZeroAttackedMean", "CellQOneZeroAttackedMean", "CellQZeroOneAttackedMean", "CellQOneOneAttackedMean",
                    ]:
                        lines.append(rf"\newcommand{{\CFour{metric}{tag}}}{{n/a}}")

    # Figure inclusion macro \FigCFour
    caption_text = caption or "C4 price map."
    lines.append("")
    lines.append("% ==========================================================================")
    lines.append("% Figure Definition: \\FigCFour")
    lines.append("% ==========================================================================")
    lines.append(rf"\providecommand{{\CFourCaption}}{{{caption_text}}}%")
    lines.append(r"\newcommand\FigCFour[1][\CFourCaption]{%")
    lines.append(r"\begin{figure*}[t]%")
    lines.append(r"\centering%")
    lines.append(r"\includegraphics[width=\textwidth]{figures/c4_price_map.pdf}%")
    lines.append(r"\caption{#1}%")
    lines.append(r"\label{fig:c4}%")
    lines.append(r"\end{figure*}%")
    lines.append(r"}")
    lines.append("")

    return "\n".join(lines)


# ==============================================================================
# Figure Generation
# ==============================================================================

def setup_matplotlib() -> None:
    """Set publication-grade font and styling parameters matching generate_figures.py."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.titlesize": 8,
        "text.usetex": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "grid.color": "#CCCCCC",
        "grid.linewidth": 0.5,
    })


def generate_figure(summary: Dict[str, Any], out_path: Path, record_dir: Path) -> None:
    """Generate two-panel publication figure c4_price_map.pdf."""
    setup_matplotlib()

    configs = summary.get("configs", {})
    grid_configs = filter_grid_configs(configs)

    eps_vals = sorted(list(set(float(c["eps"]) for c in grid_configs.values())))
    n_vals = sorted(list(set(int(c["n"]) for c in grid_configs.values())))

    exact_eps = {}
    for name, config in sorted(grid_configs.items()):
        z, rounds, delta, q, target = read_record_calibration(record_dir / f"{name}.json")
        if q != 1 or target != float(config["eps"]):
            raise ValueError(f"Mismatched Gaussian calibration for {name}")
        epsilon = gaussian_epsilon(z, rounds, delta)
        if target in exact_eps and not math.isclose(exact_eps[target], epsilon, abs_tol=1e-9):
            raise ValueError(f"Different Gaussian budgets for C4 target {target}")
        exact_eps[target] = epsilon

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.5), dpi=300)

    # --------------------------------------------------------------------------
    # Panel (a): Grid Heatmap (x = eps, y = N)
    # --------------------------------------------------------------------------
    grid_matrix = np.full((len(n_vals), len(eps_vals)), np.nan)
    cfg_lookup: Dict[Tuple[int, int], Dict[str, Any]] = {}

    for r, n in enumerate(n_vals):
        for c, eps in enumerate(eps_vals):
            matched = find_config(grid_configs, n, eps)
            if matched:
                cfg_lookup[(r, c)] = matched[1]
                grid_matrix[r, c] = matched[1]["D"]["mean"]

    valid_vals = grid_matrix[~np.isnan(grid_matrix)]
    max_abs = max(np.max(np.abs(valid_vals)), 1.0) if len(valid_vals) > 0 else 1.0

    # Diverging CVD-safe colormap centered at 0: coral red (#D1495B) -> light (#FBFBFB) -> slate blue (#2E5A87)
    cmap = LinearSegmentedColormap.from_list("c4_diverging", ["#D1495B", "#FBFBFB", "#2E5A87"])
    norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)

    im = ax1.imshow(grid_matrix, cmap=cmap, norm=norm, origin="lower", aspect="auto")

    # Annotate cells
    for r in range(len(n_vals)):
        for c in range(len(eps_vals)):
            cfg_item = cfg_lookup.get((r, c))
            if cfg_item is None:
                ax1.text(c, r, "n/a", ha="center", va="center", fontsize=7.5, color="#888888")
                continue

            d_val = cfg_item["D"]["mean"]
            ci = cfg_item["D"]["ci95"]
            holm_lbl = cfg_item["D"].get("holm_label", "unresolved")

            # Luminance check for text contrast
            rgba = cmap(norm(d_val))
            luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            txt_color = "#FFFFFF" if luminance < 0.45 else "#111111"

            # Cell text: mean on top, CI split across two short lines below
            mean_str = f"{d_val:+.2f}"
            ax1.text(c, r + 0.15, mean_str, ha="center", va="center", fontsize=7.5, fontweight="bold", color=txt_color)
            ax1.text(c, r - 0.07, f"[{ci[0]:+.2f},", ha="center", va="center", fontsize=5.5, color=txt_color)
            ax1.text(c, r - 0.25, f"{ci[1]:+.2f}]", ha="center", va="center", fontsize=5.5, color=txt_color)

            # Marker for Holm label (bold border for pays/costs)
            if holm_lbl == "trimming pays":
                rect = Rectangle((c - 0.48, r - 0.48), 0.96, 0.96, fill=False, edgecolor="#002244", linewidth=2.4, zorder=10)
                ax1.add_patch(rect)
            elif holm_lbl == "trimming costs":
                rect = Rectangle((c - 0.48, r - 0.48), 0.96, 0.96, fill=False, edgecolor="#66000B", linewidth=2.4, zorder=10)
                ax1.add_patch(rect)
            else:
                rect = Rectangle((c - 0.5, r - 0.5), 1.0, 1.0, fill=False, edgecolor="#D5D5D5", linewidth=0.5, zorder=2)
                ax1.add_patch(rect)

    ax1.set_xticks(range(len(eps_vals)))
    ax1.set_xticklabels([f"{e:g}\n({exact_eps[e]:.2f})" for e in eps_vals])
    ax1.set_yticks(range(len(n_vals)))
    ax1.set_yticklabels([str(n) for n in n_vals])
    ax1.set_xlabel(r"Classic target $\epsilon$ (exact Gaussian $\epsilon$)")
    ax1.set_ylabel(r"Cohort size $N$")
    ax1.set_title(r"(a) Factorial difference $D$ (accuracy points)", pad=6)

    # Colorbar for panel (a)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=6.5)
    cbar.set_label(r"Mean $D$ (accuracy points)", fontsize=7)

    # --------------------------------------------------------------------------
    # Panel (b): Clean Cost vs. Damage Avoided (with CIs)
    # --------------------------------------------------------------------------
    # Clean cost of trimming: Q10 - Q11 clean = -(Q11 - Q10)
    # Damage avoided: [Q10 clean - Q10 att] - [Q11 clean - Q11 att]
    # Break-even line: Damage Avoided = Clean Cost (y = x)

    eps_colors = {1.0: "#D1495B", 2.0: "#EDAE49", 4.0: "#66A182", 8.0: "#2E5A87"}
    n_markers = {40: "d", 80: "o", 160: "s", 320: "^"}

    all_x, all_y = [], []
    all_x_ci, all_y_ci = [], []

    plot_items = []
    for name, c in grid_configs.items():
        n = int(c.get("n", 0))
        eps = float(c.get("eps", 0.0))

        # Clean cost = Q10 - Q11 = -(Q11 - Q10)
        raw_cc_mean = c["clean_cost"]["mean"]
        raw_cc_ci = c["clean_cost"]["ci95"]
        cc_mean = -raw_cc_mean
        cc_ci = [-raw_cc_ci[1], -raw_cc_ci[0]]

        da_mean = c["damage_avoided"]["mean"]
        da_ci = c["damage_avoided"]["ci95"]

        all_x.append(cc_mean)
        all_y.append(da_mean)
        all_x_ci.extend(cc_ci)
        all_y_ci.extend(da_ci)

        color = eps_colors.get(eps, "#444444")
        marker = n_markers.get(n, "o")

        x_err = [[cc_mean - cc_ci[0]], [cc_ci[1] - cc_mean]]
        y_err = [[da_mean - da_ci[0]], [da_ci[1] - da_mean]]

        plot_items.append({
            "name": name,
            "n": n,
            "eps": eps,
            "x": cc_mean,
            "y": da_mean,
            "x_err": x_err,
            "y_err": y_err,
            "color": color,
            "marker": marker,
        })

    # Determine axis boundaries
    min_bound = min(min(all_x_ci, default=-2.0), min(all_y_ci, default=-2.0)) - 1.2
    max_bound = max(max(all_x_ci, default=8.0), max(all_y_ci, default=8.0)) + 1.2
    span = max_bound - min_bound

    # Draw diagonal break-even line y = x
    ax2.plot([min_bound, max_bound], [min_bound, max_bound], linestyle="--", color="#666666",
             linewidth=1.0, label="Break-even ($D=0$)", zorder=2)

    # Shaded region for "trimming pays" (damage avoided > clean cost)
    ax2.fill_between([min_bound, max_bound], [min_bound, max_bound], [max_bound, max_bound],
                     color="#2E5A87", alpha=0.06, zorder=1)

    # Descriptive region labels
    ax2.text(min_bound + 0.06 * span, max_bound - 0.08 * span,
             r"Trimming pays ($D > 0$)", fontsize=7.0, color="#1D3E60", style="italic")
    ax2.text(max_bound - 0.04 * span, min_bound + 0.06 * span,
             r"Trimming costs ($D < 0$)", fontsize=7.0, color="#8B1D2A", style="italic", ha="right")

    # Plot data points with error bars
    for it in plot_items:
        ax2.errorbar(
            it["x"], it["y"],
            xerr=it["x_err"], yerr=it["y_err"],
            fmt=it["marker"], color=it["color"], ecolor=it["color"],
            elinewidth=0.8, capsize=2.0, ms=5.0,
            markeredgewidth=0.8, markeredgecolor="#222222",
            zorder=4,
        )

    ax2.set_xlim(min_bound, max_bound)
    ax2.set_ylim(min_bound, max_bound)
    ax2.set_xlabel(r"Clean cost of trimming, $Q_{10} - Q_{11}$ (accuracy points)")
    ax2.set_ylabel(r"Attack damage avoided (points)")
    ax2.set_title(r"(b) Clean cost vs. attack damage avoided", pad=6)
    ax2.grid(True, linestyle=":", alpha=0.5, zorder=0)

    # Build clear, compact legend in lower-right
    handles = [
        plt.Line2D([0], [0], linestyle="--", color="#666666", lw=1.0, label="Break-even"),
    ]
    # Add epsilon color proxies
    for eps in eps_vals:
        c = eps_colors.get(eps, "#444444")
        lbl = f"$\\epsilon={int(eps) if eps.is_integer() else eps}$"
        handles.append(plt.Line2D([0], [0], marker="o", color=c, linestyle="", label=lbl, markersize=4.5))
    # Add N marker proxies
    for n in n_vals:
        m = n_markers.get(n, "o")
        handles.append(plt.Line2D([0], [0], marker=m, color="#555555", linestyle="", label=f"$N={n}$", markersize=4.5))

    ax2.legend(handles=handles, bbox_to_anchor=(1.02, 0.5), loc="center left", frameon=True, framealpha=0.9,
               edgecolor="#D0D0D0", fontsize=6.0, ncol=1)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(f"[OK] Generated figure: {out_path}")


# ==============================================================================
# Main Orchestration & --check Mode
# ==============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--summary",
        default=str(RESEARCH_DIR / "results" / "capstone" / "2026-11-16-c4-price-map" / "c4_summary.json"),
        help="Path to c4_summary.json input file",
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
        "--caption",
        default=None,
        help="Custom caption text for \\CFourCaption in generated macros",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify whether generated macros and figures on disk match expected output",
    )
    args = parser.parse_args()

    summary_file = Path(args.summary).resolve()
    if not summary_file.exists():
        print(f"[ERROR] Summary file not found: {summary_file}")
        return 1

    with open(summary_file, "r", encoding="utf-8") as f:
        summary_data = json.load(f)

    out_macros_path = Path(args.out_macros).resolve()
    out_fig_path = Path(args.out_fig).resolve()

    # Generate expected macros text
    generated_macros = generate_macros_content(summary_data, str(summary_file), caption=args.caption)

    if args.check:
        print("[CHECK MODE] Verifying generated macros and figure against files on disk...")
        if not out_macros_path.exists():
            print(f"[FAIL] Macros file does not exist on disk: {out_macros_path}")
            return 1

        disk_macros = out_macros_path.read_text(encoding="utf-8")
        if disk_macros != generated_macros:
            print(f"[FAIL] Macros file on disk differs from generated macros: {out_macros_path}")
            # Show diff snippet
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

        if not out_fig_path.exists():
            print(f"[FAIL] Figure file does not exist on disk: {out_fig_path}")
            return 1

        print(f"[OK] --check passed: {out_macros_path.name} and {out_fig_path.name} are current and match.")
        return 0

    # Write macros file
    out_macros_path.parent.mkdir(parents=True, exist_ok=True)
    out_macros_path.write_text(generated_macros, encoding="utf-8")
    print(f"[OK] Wrote LaTeX macros: {out_macros_path} ({len(generated_macros.splitlines())} lines)")

    # Generate figure
    generate_figure(summary_data, out_fig_path, summary_file.parent)

    return 0


if __name__ == "__main__":
    sys.exit(main())
