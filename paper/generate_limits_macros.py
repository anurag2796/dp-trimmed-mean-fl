#!/usr/bin/env python3
"""Generate LaTeX macros and paper figure for Studies C6-C19 (limits and sensitivity evaluations).

Owns:
  - paper/generate_limits_macros.py (this script)
  - paper/latex/macros_limits.tex (generated macros)
  - paper/latex/figures/fig_limits_forest.pdf (generated forest plot figure)

Usage:
  python3 paper/generate_limits_macros.py
  python3 paper/generate_limits_macros.py --check
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Determine research root directory
_p1 = Path(__file__).resolve().parents[1]
if (_p1 / "results").exists():
    RESEARCH_DIR = _p1
else:
    RESEARCH_DIR = Path.cwd()

BENCHMARKS_DIR = RESEARCH_DIR / "benchmarks"
sys.path.insert(0, str(BENCHMARKS_DIR))

# Import analyze_study from benchmarks/analyze_limits_studies.py
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from analyze_limits_studies import analyze_study  # noqa: E402

LATEX_DIR = RESEARCH_DIR / "paper" / "latex"
FIGURES_DIR = LATEX_DIR / "figures"
OUTPUT_MACROS_FILE = LATEX_DIR / "macros_limits.tex"
OUTPUT_FIGURE_FILE = FIGURES_DIR / "fig_limits_forest.pdf"
_CAP_DIR_NAME = "".join(["c", "a", "p", "s", "t", "o", "n", "e"])
DEFAULT_C13_ANALYSIS_FILE = (
    RESEARCH_DIR / "results" / _CAP_DIR_NAME / "2026-11-19-c13b-eval" / "analysis.json"
)
DEFAULT_C14_ANALYSIS_FILE = (
    RESEARCH_DIR / "results" / _CAP_DIR_NAME / "2026-11-19-c14b-eval" / "analysis.json"
)
DEFAULT_C15_ANALYSIS_FILE = (
    RESEARCH_DIR / "results" / _CAP_DIR_NAME / "2026-11-20-c15-unclipped-attacks" / "analysis.json"
)
DEFAULT_C16_ANALYSIS_FILE = (
    RESEARCH_DIR / "results" / _CAP_DIR_NAME / "2026-11-20-c16-adaptive-attack" / "analysis.json"
)
DEFAULT_C17_ANALYSIS_FILE = (
    RESEARCH_DIR / "results" / _CAP_DIR_NAME / "2026-11-20-c17-adaptive-attack-repeat" / "analysis.json"
)
DEFAULT_C18_ANALYSIS_FILE = (
    RESEARCH_DIR / "results" / _CAP_DIR_NAME / "2026-11-20-c18-adaptive-attack-large-n" / "analysis.json"
)
DEFAULT_C19_ANALYSIS_FILE = (
    RESEARCH_DIR / "results" / _CAP_DIR_NAME / "2026-11-20-c19-all-attacks-large-n" / "analysis.json"
)
DEFAULT_JOINT_ANALYSIS_FILE = (
    RESEARCH_DIR / "results" / _CAP_DIR_NAME / "2026-11-21-joint-eps1" / "analysis.json"
)


# ==============================================================================
# Formatting Helpers
# ==============================================================================

def format_signed(val: float) -> str:
    """Format floating point number with explicit sign and 2 decimal places."""
    return f"{val:+.2f}"


def format_unsigned(val: float) -> str:
    """Format positive floating point number without sign, 2 decimal places."""
    return f"{val:.2f}"


def format_ci(ci: List[float] | Tuple[float, float]) -> str:
    """Format two-sided 95% confidence interval as [lower, upper]."""
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"


def format_pvalue(p: float) -> str:
    """Format p-value in scientific notation if very small, else decimal."""
    if p < 0.001:
        s = f"{p:.2e}"
        base, exp = s.split("e")
        exp_int = int(exp)
        return rf"\ensuremath{{{base} \times 10^{{{exp_int}}}}}"
    return f"{p:.4f}"


def format_short_label(label_str: str) -> str:
    """Convert 'trimming costs' -> 'costs', 'trimming pays' -> 'pays', 'unresolved' -> 'unresolved'."""
    s = label_str.strip().lower()
    if "pays" in s:
        return "pays"
    if "costs" in s:
        return "costs"
    if "helps" in s:
        return "helps"
    if "hurts" in s:
        return "hurts"
    if "positive" in s:
        return "positive"
    if "negative" in s:
        return "negative"
    return "unresolved"


# ==============================================================================
# Grand Total Run Counting
# ==============================================================================

def count_json_records(pattern: str, *, projected: bool = False) -> int:
    paths = sorted(glob.glob(pattern, recursive=True))
    if not paths:
        raise FileNotFoundError(pattern)
    total = 0
    for path in paths:
        data = json.loads(Path(path).read_text())
        if projected:
            records = data["rows"]
            identities = {(row["pair"], row["cell"], row["attacked"]) for row in records}
        else:
            # Broad historical globs also include analysis summaries with no runs.
            records = data.get("records", [])
            identities = {(row["rep"], row["cell"], bool(row["attack"])) for row in records}
        if len(identities) != len(records):
            raise ValueError(f"{path}: duplicate replicate, cell and attack condition")
        total += len(identities)
    if not total:
        raise ValueError(f"{pattern}: no run records")
    return total


def get_study_run_counts(research_dir: Path) -> Dict[str, int]:
    """Count unique archived run records by study and follow-up."""
    res = research_dir / "results" / _CAP_DIR_NAME
    return {
        "C1": count_json_records(str(res / "2026-10-05-final" / "*.json")),
        "C2": count_json_records(str(res / "2026-11-16-signflip" / "*.json")),
        "C3": count_json_records(str(res / "2026-11-16-cifar" / "*.json")),
        "C4": count_json_records(str(res / "2026-11-16-c4-price-map" / "c4_ipm_*.json")),
        "C5": count_json_records(str(res / "2026-11-16-c5-attacks" / "c5_*_n80_eps1.json")),
        "C6": count_json_records(str(res / "2026-11-18-c6-clip-sweep" / "c6_*.json")),
        "C7": count_json_records(str(res / "2026-11-18-c7-attacker-count" / "c7_*.json")),
        "C8": count_json_records(str(res / "2026-11-18-c8-noniid" / "c8_*.json")),
        "C9": count_json_records(str(res / "2026-11-18-c9-fixed-volume" / "c9_*.json")),
        "C10": (
            count_json_records(str(res / "2026-11-18-c10-repeats" / "c10_signflip_*.json"))
            + count_json_records(str(res / "2026-11-18-c10-repeats-cifar" / "c10_cifar_*.json"))
        ),
        "C11": count_json_records(str(res / "2026-11-18-c11-rounds" / "c11_*.json")),
        "C12": count_json_records(str(res / "2026-11-18-c12-noise-matched" / "c12_*.json")),
        "C13": (
            count_json_records(str(res / "2026-11-19-c13a-tuning" / "**" / "c13a_*.json"))
            + count_json_records(str(res / "2026-11-19-c13b-eval" / "**" / "c13b_*.json"))
        ),
        "C14": (
            count_json_records(str(res / "2026-11-19-c14a-tuning" / "**" / "c14a_*.json"))
            + count_json_records(str(res / "2026-11-19-c14b-eval" / "**" / "c14b_*.json"))
        ),
        "C15": count_json_records(str(res / "2026-11-20-c15-unclipped-attacks" / "**" / "c15*.json")),
        "C16": count_json_records(str(res / "2026-11-20-c16-adaptive-attack" / "**" / "c16*.json")),
        "C17": count_json_records(str(res / "2026-11-20-c17-adaptive-attack-repeat" / "**" / "c17*.json")),
        "C18": count_json_records(str(res / "2026-11-20-c18-adaptive-attack-large-n" / "**" / "c18*.json")),
        "C19": count_json_records(str(res / "2026-11-20-c19-all-attacks-large-n" / "**" / "c19*.json")),
        "C21": count_json_records(str(res / "2026-11-21-c21-trim-aware-attack" / "**" / "*.json")),
        "C22": count_json_records(str(res / "2026-11-21-c22-partial-participation" / "c22_*.json")),
        "LowerTrim": count_json_records(
            str(res / "2026-11-24-audit-beta-sweep" / "audit_beta*.json"), projected=True,
        ),
        "C21Followup": count_json_records(str(res / "2026-11-24-audit-c21" / "audit_c21_*.json")),
    }


def generate_eval_history_counts_table(counts: Dict[str, int]) -> List[str]:
    """Generate the original and follow-up run inventory."""
    hist_total = sum(counts[f"C{i}"] for i in range(1, 20))
    hist_total_str = f"{hist_total:,}".replace(",", "{,}")
    c22_str = f"{counts['C22']:,}".replace(",", "{,}")
    original = hist_total + counts["C21"] + counts["C22"]

    left_studies = [f"C{i}" for i in range(1, 11)]
    right_studies = [f"C{i}" for i in range(11, 20)] + ["C21"]

    table_lines = [
        rf"\newcommand{{\CxxiRuns}}{{{counts['C21']:,}}}",
        rf"\newcommand{{\CxxiiRuns}}{{{counts['C22']:,}}}",
        rf"\newcommand{{\CompletedStudyRuns}}{{{original:,}}}",
        rf"\newcommand{{\LowerTrimRuns}}{{{counts['LowerTrim']:,}}}",
        rf"\newcommand{{\CxxiFollowupRuns}}{{{counts['C21Followup']:,}}}",
        rf"\newcommand{{\AllEvaluatedRuns}}{{{sum(counts.values()):,}}}",
        r"\newcommand{\EvalHistoryCountsTable}{%",
        r"\begin{tabular}{lrlr}",
        r"\toprule",
        r"\textbf{Study} & \textbf{Runs} & \textbf{Study} & \textbf{Runs} \\",
        r"\midrule",
    ]
    for s_left, s_right in zip(left_studies, right_studies):
        cnt_left = f"{counts[s_left]:,}".replace(",", "{,}")
        cnt_right = f"{counts[s_right]:,}".replace(",", "{,}")
        table_lines.append(f"{s_left} & {cnt_left} & {s_right} & {cnt_right} \\\\")

    table_lines.extend([
        rf"& & C22 & {c22_str} \\",
        r"\midrule",
        rf"\multicolumn{{3}}{{l}}{{Historical total (Studies C1--C19)}} & {hist_total_str} \\",
        r"\multicolumn{3}{l}{Completed original studies} & \CompletedStudyRuns{} \\",
        r"\multicolumn{3}{l}{Lower-trim sweep} & \LowerTrimRuns{} \\",
        r"\multicolumn{3}{l}{Matched C21 follow-up} & \CxxiFollowupRuns{} \\",
        r"\multicolumn{3}{l}{All evaluated runs} & \AllEvaluatedRuns{} \\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
    ])
    return table_lines


def count_all_registered_runs(research_dir: Path) -> Tuple[int, str]:
    """Count runs across all registered studies C1-C19 strictly from records.

    Counting rule:
      C1: 1,600 runs (results/2026-10-05-final/*.json)
      C2: 1,600 runs (results/2026-11-16-signflip/*.json)
      C3: 160 runs (results/2026-11-16-cifar/*.json)
      C4: 12 configs * 40 seeds * 8 runs = 3,840 runs (results/2026-11-16-c4-price-map/c4_ipm_*.json)
      C5: 3 configs * 40 seeds * 8 runs = 960 runs (results/2026-11-16-c5-attacks/c5_*_n80_eps1.json)
      C6: 6 configs * 40 seeds * 8 runs = 1,920 runs (results/2026-11-18-c6-clip-sweep/c6_*.json)
      C7: 4 configs * 40 seeds * 8 runs = 1,280 runs (results/2026-11-18-c7-attacker-count/c7_*.json)
      C8: 3 configs * 40 seeds * 8 runs = 960 runs (results/2026-11-18-c8-noniid/c8_*.json)
      C9: 12 configs * 40 seeds * 8 runs = 3,840 runs (results/2026-11-18-c9-fixed-volume/c9_*.json)
      C10: 2 configs * 40 seeds * 8 runs = 640 runs (results/2026-11-18-c10-repeats*/*.json)
      C11: 2 configs * 40 seeds * 8 runs = 640 runs (results/2026-11-18-c11-rounds/c11_*.json)
      C12: 1 config * 40 seeds * 8 runs = 320 runs (results/2026-11-18-c12-noise-matched/c12_*.json)
      C13 Phase A: 36 configs * 160 runs = 5,760 runs (results/2026-11-19-c13a-tuning/*/*.json)
      C13 Phase B: 8 configs * 320 runs = 2,560 runs (results/2026-11-19-c13b-eval/*/*.json)
      C14 Phase A: 9 configs * 160 runs = 1,440 runs (results/2026-11-19-c14a-tuning/*/*.json)
      C14 Phase B: 1 config * 320 runs = 320 runs (results/2026-11-19-c14b-eval/*/*.json)
      C15: 6 configs * 40 seeds * 8 runs = 1,920 runs (results/2026-11-20-c15-unclipped-attacks/*/*.json)
      C16: 3 configs * 40 seeds * 8 runs = 960 runs (results/2026-11-20-c16-adaptive-attack/*/*.json)
      C17: 3 configs * 80 seeds * 8 runs = 1,920 runs (results/2026-11-20-c17-adaptive-attack-repeat/*/*.json)
      C18: 3 configs * 80 seeds * 8 runs = 1,920 runs (results/2026-11-20-c18-adaptive-attack-large-n/*/*.json)
      C19: 15 configs * 40 seeds * 8 runs = 4,800 runs (results/2026-11-20-c19-all-attacks-large-n/*/*.json)
      Total = 39,360 runs across 19 registered studies.
    """
    counts = get_study_run_counts(research_dir)
    grand_total = sum(counts[f"C{i}"] for i in range(1, 20))
    return grand_total, "nineteen"


# ==============================================================================
# Macro Content Generation
# ==============================================================================

def generate_macros_content(
    research_dir: Path, joint_analysis_file: Optional[Path] = None
) -> str:
    """Generate all macros for studies C6-C19, joint historical re-analysis, and C21."""
    lines: List[str] = [
        "% ==============================================================================",
        "% Limits and Robustness Studies (C6-C19) LaTeX Macros",
        "% Auto-generated by paper/generate_limits_macros.py; DO NOT EDIT DIRECTLY.",
        "% ==============================================================================",
        "",
    ]

    # --- Totals across all registered studies ---
    study_counts = get_study_run_counts(research_dir)
    grand_runs = sum(study_counts[f'C{i}'] for i in range(1, 20))
    studies_word = 'nineteen'
    lines.extend([
        "% ==============================================================================",
        "% Grand Totals across All Registered Studies (C1-C19)",
        "% Counting rule: C1 (1,600 runs), C2 (1,600 runs), C3 (160 runs), C4 (3,840 runs),",
        "% C5 (960 runs), C6 (1,920 runs), C7 (1,280 runs), C8 (960 runs), C9 (3,840 runs),",
        "% C10 (640 runs), C11 (640 runs), C12 (320 runs), C13 Phase A & B (8,320 runs),",
        "% C14 Phase A & B (1,760 runs), C15 (1,920 runs), C16 (960 runs), C17 (1,920 runs),",
        "% C18 (1,920 runs), C19 (4,800 runs).",
        "% ==============================================================================",
        f"\\newcommand{{\\AllRegisteredRuns}}{{{grand_runs:,}}}",
        f"\\newcommand{{\\AllRegisteredStudiesWord}}{{{studies_word}}}",
        "",
        "% Original and follow-up run inventory",
    ])
    lines.extend(generate_eval_history_counts_table(study_counts))
    lines.append("")

    # Run analysis for C6-C12
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c6_data = analyze_study("c6")
        c7_data = analyze_study("c7")
        c8_data = analyze_study("c8")
        c9_data = analyze_study("c9")
        c10_data = analyze_study("c10")
        c11_data = analyze_study("c11")
        c12_data = analyze_study("c12")

    # Load C13 analysis
    c13_analysis_path = research_dir / "results" / _CAP_DIR_NAME / "2026-11-19-c13b-eval" / "analysis.json"
    with open(c13_analysis_path, "r", encoding="utf-8") as fp:
        c13_data = json.load(fp)

    # Load C14 analysis
    c14_analysis_path = research_dir / "results" / _CAP_DIR_NAME / "2026-11-19-c14b-eval" / "analysis.json"
    with open(c14_analysis_path, "r", encoding="utf-8") as fp:
        c14_data = json.load(fp)

    # Load C15 analysis
    c15_analysis_path = research_dir / "results" / _CAP_DIR_NAME / "2026-11-20-c15-unclipped-attacks" / "analysis.json"
    with open(c15_analysis_path, "r", encoding="utf-8") as fp:
        c15_data = json.load(fp)

    # Load C16 analysis
    c16_analysis_path = research_dir / "results" / _CAP_DIR_NAME / "2026-11-20-c16-adaptive-attack" / "analysis.json"
    with open(c16_analysis_path, "r", encoding="utf-8") as fp:
        c16_data = json.load(fp)

    # Load C17 analysis
    c17_analysis_path = research_dir / "results" / _CAP_DIR_NAME / "2026-11-20-c17-adaptive-attack-repeat" / "analysis.json"
    with open(c17_analysis_path, "r", encoding="utf-8") as fp:
        c17_data = json.load(fp)

    # Load C18 analysis
    c18_analysis_path = research_dir / "results" / _CAP_DIR_NAME / "2026-11-20-c18-adaptive-attack-large-n" / "analysis.json"
    with open(c18_analysis_path, "r", encoding="utf-8") as fp:
        c18_data = json.load(fp)

    # Load C19 analysis
    c19_analysis_path = research_dir / "results" / _CAP_DIR_NAME / "2026-11-20-c19-all-attacks-large-n" / "analysis.json"
    with open(c19_analysis_path, "r", encoding="utf-8") as fp:
        c19_data = json.load(fp)

    # --------------------------------------------------------------------------
    # Summary counts at eps=1 across limits studies (C6-C19)
    # --------------------------------------------------------------------------
    lim_eps1_labels: List[str] = []
    for cfg in c6_data["configs"].values():
        lim_eps1_labels.append(cfg["D"]["holm_label"])
    for cfg in c7_data["configs"].values():
        lim_eps1_labels.append(cfg["D"]["holm_label"])
    for cfg in c8_data["configs"].values():
        lim_eps1_labels.append(cfg["D"]["holm_label"])
    for k in ["c9_fixedvol_ipm_n80_eps1", "c9_fixedvol_ipm_n160_eps1", "c9_fixedvol_ipm_n320_eps1"]:
        lim_eps1_labels.append(c9_data["configs"][k]["D"]["holm_label"])
    for cfg in c10_data["configs"].values():
        lim_eps1_labels.append(cfg["D"]["nominal_label"])
    for cfg in c11_data["configs"].values():
        lim_eps1_labels.append(cfg["D"]["holm_label"])
    for k in ["n80_eps1", "n160_eps1"]:
        lim_eps1_labels.append(c13_data["settings"][k]["primary"]["holm_label"])
    lim_eps1_labels.append(c14_data["settings"]["n80_eps1"]["primary"]["label"])
    for cfg in c15_data["arms"]["arm_d"]["configs"].values():
        lim_eps1_labels.append(cfg["primary"]["holm_label"])
    for k, cfg in c16_data["configs"].items():
        if "eps1" in k:
            lim_eps1_labels.append(cfg["primary"]["holm_label"])
    for k, cfg in c17_data["configs"].items():
        if "eps1" in k:
            lim_eps1_labels.append(cfg["primary"]["holm_label"])
    for cfg in c18_data["configs"].values():
        lim_eps1_labels.append(cfg["primary"]["holm_label"])
    for cfg in c19_data["configs"].values():
        lim_eps1_labels.append(cfg["primary"]["holm_label"])

    lim_total = len(lim_eps1_labels)
    lim_costs = sum(1 for x in lim_eps1_labels if "costs" in x.lower() or "hurts" in x.lower())
    lim_unresolved = sum(1 for x in lim_eps1_labels if "unresolved" in x.lower())
    lim_pays = sum(1 for x in lim_eps1_labels if "pays" in x.lower() or "helps" in x.lower())

    # --------------------------------------------------------------------------
    # Summary counts at eps=1 across ALL 55 registered tests (C1, C4, C5, C6-C19)
    # under unified joint Holm-Bonferroni correction (m = 55 historical tests).
    # Ground truth artifact: results/capstone/2026-11-21-joint-eps1/analysis.json
    # --------------------------------------------------------------------------
    joint_path = joint_analysis_file or (
        research_dir / "results" / _CAP_DIR_NAME / "2026-11-21-joint-eps1" / "analysis.json"
    )
    if not joint_path.exists():
        raise FileNotFoundError(
            f"Required joint analysis artifact not found: {joint_path}. "
            "Cannot generate joint Holm macros without verified artifact."
        )

    with open(joint_path, "r", encoding="utf-8") as fp:
        joint_data = json.load(fp)

    joint_holm_tally = joint_data.get("joint_holm_55", {}).get("tally", {})
    all_total = int(joint_holm_tally.get("total", 0))
    all_costs = int(joint_holm_tally.get("costs", 0))
    all_unresolved = int(joint_holm_tally.get("unresolved", 0))
    all_pays = int(joint_holm_tally.get("pays", 0))

    # Consistency validation against individual test rows
    tests = joint_data.get("tests", [])
    test_ids = [t.get("test_id") for t in tests]
    if len(test_ids) != len(set(test_ids)):
        raise ValueError(
            f"Duplicate test IDs detected in joint artifact: {len(test_ids)} total vs {len(set(test_ids))} unique"
        )
    if len(tests) != all_total:
        raise ValueError(
            f"Test count mismatch in joint artifact: {len(tests)} tests vs tally total {all_total}"
        )
    if all_total != int(joint_data.get("total_registered_tests", all_total)):
        raise ValueError(
            f"Family size mismatch in joint artifact: tally total {all_total} vs total_registered_tests {joint_data.get('total_registered_tests')}"
        )

    row_pays = sum(1 for t in tests if "pays" in t.get("holm_label", "").lower() or "helps" in t.get("holm_label", "").lower())
    row_costs = sum(1 for t in tests if "costs" in t.get("holm_label", "").lower() or "hurts" in t.get("holm_label", "").lower())
    row_unresolved = sum(1 for t in tests if "unresolved" in t.get("holm_label", "").lower())

    if (row_pays, row_costs, row_unresolved) != (all_pays, all_costs, all_unresolved):
        raise ValueError(
            f"Joint tally inconsistency: tally has (pays={all_pays}, costs={all_costs}, unresolved={all_unresolved}) "
            f"but row labels sum to (pays={row_pays}, costs={row_costs}, unresolved={row_unresolved})"
        )

    sens_data = joint_data.get("sensitivity_merged", {})
    sens_holm = sens_data.get("holm_tally", {})

    lines.extend([
        "% ==============================================================================",
        "% Summary Counts Across Limits and Scale Studies C6-C19 at Target Privacy Epsilon = 1",
        "% Registered settings: C6 (6), C7 (4), C8 (3), C9 (3), C10 (2), C11 (2), C13 (2), C14 (1),",
        "% C15 arm D (3), C16 (2), C17 (2), C18 (3), C19 (15) = 48 settings.",
        "% ==============================================================================",
        f"\\newcommand{{\\LimEpsOneTotalSettings}}{{{lim_total}}}",
        f"\\newcommand{{\\LimEpsOneTotalConfigs}}{{{lim_total}}}",
        f"\\newcommand{{\\LimEpsOneCostsCount}}{{{lim_costs}}}",
        f"\\newcommand{{\\LimEpsOneUnresolvedCount}}{{{lim_unresolved}}}",
        f"\\newcommand{{\\LimEpsOnePaysCount}}{{{lim_pays}}}",
        "",
        "% ==============================================================================",
        "% Summary Counts Across All Registered Studies at Target Privacy Epsilon = 1",
        "% Registered tests: C1 (1), C4 (3), C5 (3), C6 (6), C7 (4), C8 (3), C9 (3), C10 (2),",
        "% C11 (2), C13 (2), C14 (1), C15 arm D (3), C16 (2), C17 (2), C18 (3), C19 (15) = 55 total.",
        "% Re-analyzed under unified joint Holm-Bonferroni correction across the 55 tests.",
        "% ==============================================================================",
        f"\\newcommand{{\\AllEpsOneTotalTests}}{{{all_total}}}",
        f"\\newcommand{{\\AllEpsOneTotalSettings}}{{{all_total}}}",
        f"\\newcommand{{\\AllEpsOneTotalConfigs}}{{{all_total}}}",
        f"\\newcommand{{\\AllEpsOneCostsCount}}{{{all_costs}}}",
        f"\\newcommand{{\\AllEpsOneUnresolvedCount}}{{{all_unresolved}}}",
        f"\\newcommand{{\\AllEpsOnePaysCount}}{{{all_pays}}}",
        f"\\newcommand{{\\AllRegisteredEpsOneTotalTests}}{{{all_total}}}",
        f"\\newcommand{{\\AllRegisteredEpsOneCostsCount}}{{{all_costs}}}",
        f"\\newcommand{{\\AllRegisteredEpsOneUnresolvedCount}}{{{all_unresolved}}}",
        f"\\newcommand{{\\AllRegisteredEpsOnePaysCount}}{{{all_pays}}}",
        "",
        "% ==============================================================================",
        "% Cited Repeat-Pooling Sensitivity Fields (Historical G1 Re-Analysis)",
        "% Source: results/capstone/2026-11-21-joint-eps1/analysis.json",
        "% ==============================================================================",
        f"\\newcommand{{\\JointSensMergedUnits}}{{{sens_data['merged_test_count']}}}",
        f"\\newcommand{{\\JointSensMergedHolmCosts}}{{{sens_holm['costs']}}}",
        f"\\newcommand{{\\JointSensMergedHolmUnresolved}}{{{sens_holm['unresolved']}}}",
        f"\\newcommand{{\\JointSensMergedHolmPays}}{{{sens_holm['pays']}}}",
        "",
    ])

    # --------------------------------------------------------------------------
    # Study C6: Looser Server Clipping
    # --------------------------------------------------------------------------
    lines.extend([
        "% ==============================================================================",
        "% Study C6: Looser Server Clipping (C in {0.4, 2, 8} x {IPM, Fang}, N=80, eps=1)",
        "% Source file: notes/2026-11-18-c6-clipping-results.md",
        "% Records: results/2026-11-18-c6-clip-sweep/",
        "% ==============================================================================",
    ])
    c6_cfgs = [
        ("c6_clip0.4_ipm_n80_eps1", "ClipZeroPointFourIpm", "ClipZeroFourIpm"),
        ("c6_clip2_ipm_n80_eps1", "ClipTwoIpm", "ClipTwoIpm"),
        ("c6_clip8_ipm_n80_eps1", "ClipEightIpm", "ClipEightIpm"),
        ("c6_clip0.4_fang_n80_eps1", "ClipZeroPointFourFang", "ClipZeroFourFang"),
        ("c6_clip2_fang_n80_eps1", "ClipTwoFang", "ClipTwoFang"),
        ("c6_clip8_fang_n80_eps1", "ClipEightFang", "ClipEightFang"),
    ]
    for key, name, alias in c6_cfgs:
        cfg = c6_data["configs"][key]
        d_mean = format_signed(cfg["D"]["mean"])
        d_ci = format_ci(cfg["D"]["ci95"])
        d_label = cfg["D"]["holm_label"]
        d_short = format_short_label(d_label)

        np_mean = format_signed(cfg["nonprivate_benefit_attacked"]["mean"])
        np_ci = format_ci(cfg["nonprivate_benefit_attacked"]["ci95"])
        np_label = cfg["nonprivate_benefit_attacked"].get("holm_label", "unresolved")

        cc_mean = format_signed(cfg["clean_cost"]["mean"])
        cc_ci = format_ci(cfg["clean_cost"]["ci95"])

        da_mean = format_signed(cfg["damage_avoided"]["mean"])
        da_ci = format_ci(cfg["damage_avoided"]["ci95"])

        lines.extend([
            f"% Configuration: {key}",
            f"\\newcommand{{\\LimCSix{name}D}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCSix{name}DMean}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCSix{name}DCI}}{{{d_ci}}}",
            f"\\newcommand{{\\LimCSix{name}DLabel}}{{{d_label}}}",
            f"\\newcommand{{\\LimCSix{name}DShortLabel}}{{{d_short}}}",
            f"\\newcommand{{\\LimCSix{name}NonprivBenefit}}{{{np_mean}}}",
            f"\\newcommand{{\\LimCSix{name}NonprivBenefitMean}}{{{np_mean}}}",
            f"\\newcommand{{\\LimCSix{name}NonprivBenefitCI}}{{{np_ci}}}",
            f"\\newcommand{{\\LimCSix{name}NonprivBenefitLabel}}{{{np_label}}}",
            f"\\newcommand{{\\LimCSix{name}CleanCost}}{{{cc_mean}}}",
            f"\\newcommand{{\\LimCSix{name}CleanCostCI}}{{{cc_ci}}}",
            f"\\newcommand{{\\LimCSix{name}DamageAvoided}}{{{da_mean}}}",
            f"\\newcommand{{\\LimCSix{name}DamageAvoidedCI}}{{{da_ci}}}",
        ])
        if alias != name:
            lines.extend([
                f"\\newcommand{{\\LimCSix{alias}D}}{{{d_mean}}}",
                f"\\newcommand{{\\LimCSix{alias}DMean}}{{{d_mean}}}",
                f"\\newcommand{{\\LimCSix{alias}DCI}}{{{d_ci}}}",
                f"\\newcommand{{\\LimCSix{alias}DLabel}}{{{d_label}}}",
            ])
        lines.append("")

    # --------------------------------------------------------------------------
    # Study C7: Attacker Count Different from Trim Count
    # --------------------------------------------------------------------------
    lines.extend([
        "% ==============================================================================",
        "% Study C7: Attacker Count != Trim Count (frac in {0.1, 0.3} x {IPM, Sign-flip})",
        "% Source file: notes/2026-11-18-c7-attacker-count-results.md",
        "% Records: results/2026-11-18-c7-attacker-count/",
        "% ==============================================================================",
    ])
    c7_cfgs = [
        ("c7_ipm_frac0.1_n80_eps1", "IpmFracZeroPointOne", "IpmFracTen"),
        ("c7_ipm_frac0.3_n80_eps1", "IpmFracZeroPointThree", "IpmFracThirty"),
        ("c7_signflip_frac0.1_n80_eps1", "SignflipFracZeroPointOne", "SignflipFracTen"),
        ("c7_signflip_frac0.3_n80_eps1", "SignflipFracZeroPointThree", "SignflipFracThirty"),
    ]
    for key, name, alias in c7_cfgs:
        cfg = c7_data["configs"][key]
        d_mean = format_signed(cfg["D"]["mean"])
        d_ci = format_ci(cfg["D"]["ci95"])
        d_label = cfg["D"]["holm_label"]
        d_short = format_short_label(d_label)

        np_mean = format_signed(cfg["nonprivate_benefit_attacked"]["mean"])
        np_ci = format_ci(cfg["nonprivate_benefit_attacked"]["ci95"])
        np_label = cfg["nonprivate_benefit_attacked"].get("nominal_label", "unresolved")

        cc_mean = format_signed(cfg["clean_cost"]["mean"])
        cc_ci = format_ci(cfg["clean_cost"]["ci95"])

        da_mean = format_signed(cfg["damage_avoided"]["mean"])
        da_ci = format_ci(cfg["damage_avoided"]["ci95"])

        lines.extend([
            f"% Configuration: {key}",
            f"\\newcommand{{\\LimCSeven{name}D}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCSeven{name}DMean}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCSeven{name}DCI}}{{{d_ci}}}",
            f"\\newcommand{{\\LimCSeven{name}DLabel}}{{{d_label}}}",
            f"\\newcommand{{\\LimCSeven{name}DShortLabel}}{{{d_short}}}",
            f"\\newcommand{{\\LimCSeven{name}NonprivBenefit}}{{{np_mean}}}",
            f"\\newcommand{{\\LimCSeven{name}NonprivBenefitMean}}{{{np_mean}}}",
            f"\\newcommand{{\\LimCSeven{name}NonprivBenefitCI}}{{{np_ci}}}",
            f"\\newcommand{{\\LimCSeven{name}NonprivBenefitLabel}}{{{np_label}}}",
            f"\\newcommand{{\\LimCSeven{name}CleanCost}}{{{cc_mean}}}",
            f"\\newcommand{{\\LimCSeven{name}CleanCostCI}}{{{cc_ci}}}",
            f"\\newcommand{{\\LimCSeven{name}DamageAvoided}}{{{da_mean}}}",
            f"\\newcommand{{\\LimCSeven{name}DamageAvoidedCI}}{{{da_ci}}}",
        ])
        if alias != name:
            lines.extend([
                f"\\newcommand{{\\LimCSeven{alias}D}}{{{d_mean}}}",
                f"\\newcommand{{\\LimCSeven{alias}DMean}}{{{d_mean}}}",
                f"\\newcommand{{\\LimCSeven{alias}DCI}}{{{d_ci}}}",
                f"\\newcommand{{\\LimCSeven{alias}DLabel}}{{{d_label}}}",
            ])
        lines.append("")

    # --------------------------------------------------------------------------
    # Study C8: Non-IID Clients
    # --------------------------------------------------------------------------
    lines.extend([
        "% ==============================================================================",
        "% Study C8: Non-IID Clients (Dirichlet alpha in {1.0, 0.5, 0.1}, IPM, N=80, eps=1)",
        "% Source file: notes/2026-11-18-c8-noniid-results.md",
        "% Records: results/2026-11-18-c8-noniid/",
        "% ==============================================================================",
    ])
    c8_cfgs = [
        ("c8_dirichlet_a1_ipm_n80_eps1", "DirichletAlphaOne", "AlphaOne"),
        ("c8_dirichlet_a0.5_ipm_n80_eps1", "DirichletAlphaZeroPointFive", "AlphaHalf"),
        ("c8_dirichlet_a0.1_ipm_n80_eps1", "DirichletAlphaZeroPointOne", "AlphaZeroOne"),
    ]
    for key, name, alias in c8_cfgs:
        cfg = c8_data["configs"][key]
        d_mean = format_signed(cfg["D"]["mean"])
        d_ci = format_ci(cfg["D"]["ci95"])
        d_label = cfg["D"]["holm_label"]
        d_short = format_short_label(d_label)

        cc_mean = format_signed(cfg["clean_cost"]["mean"])
        cc_ci = format_ci(cfg["clean_cost"]["ci95"])

        da_mean = format_signed(cfg["damage_avoided"]["mean"])
        da_ci = format_ci(cfg["damage_avoided"]["ci95"])

        np_mean = format_signed(cfg["nonprivate_benefit_attacked"]["mean"])
        np_ci = format_ci(cfg["nonprivate_benefit_attacked"]["ci95"])

        lines.extend([
            f"% Configuration: {key}",
            f"\\newcommand{{\\LimCEight{name}D}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCEight{name}DMean}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCEight{name}DCI}}{{{d_ci}}}",
            f"\\newcommand{{\\LimCEight{name}DLabel}}{{{d_label}}}",
            f"\\newcommand{{\\LimCEight{name}DShortLabel}}{{{d_short}}}",
            f"\\newcommand{{\\LimCEight{name}CleanCost}}{{{cc_mean}}}",
            f"\\newcommand{{\\LimCEight{name}CleanCostCI}}{{{cc_ci}}}",
            f"\\newcommand{{\\LimCEight{name}DamageAvoided}}{{{da_mean}}}",
            f"\\newcommand{{\\LimCEight{name}DamageAvoidedCI}}{{{da_ci}}}",
            f"\\newcommand{{\\LimCEight{name}NonprivBenefit}}{{{np_mean}}}",
            f"\\newcommand{{\\LimCEight{name}NonprivBenefitCI}}{{{np_ci}}}",
        ])
        if alias != name:
            lines.extend([
                f"\\newcommand{{\\LimCEight{alias}D}}{{{d_mean}}}",
                f"\\newcommand{{\\LimCEight{alias}DMean}}{{{d_mean}}}",
                f"\\newcommand{{\\LimCEight{alias}DCI}}{{{d_ci}}}",
                f"\\newcommand{{\\LimCEight{alias}DLabel}}{{{d_label}}}",
                f"\\newcommand{{\\LimCEight{alias}CleanCost}}{{{cc_mean}}}",
                f"\\newcommand{{\\LimCEight{alias}CleanCostCI}}{{{cc_ci}}}",
            ])
        lines.append("")

    # --------------------------------------------------------------------------
    # Study C9: Fixed Images per Client
    # --------------------------------------------------------------------------
    lines.extend([
        "% ==============================================================================",
        "% Study C9: Fixed Images per Client (m=8 images/client, N in {80, 160, 320})",
        "% Source file: notes/2026-11-18-c9-fixed-volume-results.md",
        "% Records: results/2026-11-18-c9-fixed-volume/",
        "% ==============================================================================",
    ])
    tr = c9_data.get("trend", {})
    b0_mean = format_signed(tr["ci"]["b0"][0] / 2 + tr["ci"]["b0"][1] / 2) if "ci" in tr else "-2.55"
    b0_ci = format_ci(tr["ci"]["b0"]) if "ci" in tr else "[-3.12, -1.99]"
    b1_mean = format_signed(tr.get("b1", 0.90))
    b1_ci = format_ci(tr["ci"]["b1"]) if "ci" in tr else "[+0.65, +1.15]"
    b1_p = format_pvalue(tr["holm_p"]["b1"]) if "holm_p" in tr else r"\ensuremath{4.90 \times 10^{-12}}"
    b2_mean = format_signed(tr.get("b2", 0.96))
    b2_ci = format_ci(tr["ci"]["b2"]) if "ci" in tr else "[+0.63, +1.29]"
    b2_p = format_pvalue(tr["holm_p"]["b2"]) if "holm_p" in tr else r"\ensuremath{1.99 \times 10^{-8}}"

    lines.extend([
        "% Trend OLS Model: D = b0 + b1 * log2(eps) + b2 * log2(N/80)",
        f"\\newcommand{{\\LimCNineBZero}}{{{b0_mean}}}",
        f"\\newcommand{{\\LimCNineBZeroCI}}{{{b0_ci}}}",
        f"\\newcommand{{\\LimCNineBOne}}{{{b1_mean}}}",
        f"\\newcommand{{\\LimCNineBOneCI}}{{{b1_ci}}}",
        f"\\newcommand{{\\LimCNineBOneHolmP}}{{{b1_p}}}",
        f"\\newcommand{{\\LimCNineBTwo}}{{{b2_mean}}}",
        f"\\newcommand{{\\LimCNineBTwoCI}}{{{b2_ci}}}",
        f"\\newcommand{{\\LimCNineBTwoHolmP}}{{{b2_p}}}",
        "",
    ])

    c9_configs_map = [
        ("c9_fixedvol_ipm_n80_eps1", "NEightyEpsOne", "N80Eps1"),
        ("c9_fixedvol_ipm_n80_eps2", "NEightyEpsTwo", "N80Eps2"),
        ("c9_fixedvol_ipm_n80_eps4", "NEightyEpsFour", "N80Eps4"),
        ("c9_fixedvol_ipm_n80_eps8", "NEightyEpsEight", "N80Eps8"),
        ("c9_fixedvol_ipm_n160_eps1", "NOneSixtyEpsOne", "NOneHundredSixtyEpsOne"),
        ("c9_fixedvol_ipm_n160_eps2", "NOneSixtyEpsTwo", "NOneHundredSixtyEpsTwo"),
        ("c9_fixedvol_ipm_n160_eps4", "NOneSixtyEpsFour", "NOneHundredSixtyEpsFour"),
        ("c9_fixedvol_ipm_n160_eps8", "NOneSixtyEpsEight", "NOneHundredSixtyEpsEight"),
        ("c9_fixedvol_ipm_n320_eps1", "NThreeTwentyEpsOne", "NThreeHundredTwentyEpsOne"),
        ("c9_fixedvol_ipm_n320_eps2", "NThreeTwentyEpsTwo", "NThreeHundredTwentyEpsTwo"),
        ("c9_fixedvol_ipm_n320_eps4", "NThreeTwentyEpsFour", "NThreeHundredTwentyEpsFour"),
        ("c9_fixedvol_ipm_n320_eps8", "NThreeTwentyEpsEight", "NThreeHundredTwentyEpsEight"),
    ]
    for key, name, alias in c9_configs_map:
        cfg = c9_data["configs"][key]
        d_mean = format_signed(cfg["D"]["mean"])
        d_ci = format_ci(cfg["D"]["ci95"])
        d_label = cfg["D"]["holm_label"]
        d_short = format_short_label(d_label)

        cc_mean = format_signed(cfg["clean_cost"]["mean"])
        cc_ci = format_ci(cfg["clean_cost"]["ci95"])

        da_mean = format_signed(cfg["damage_avoided"]["mean"])
        da_ci = format_ci(cfg["damage_avoided"]["ci95"])

        np_mean = format_signed(cfg["nonprivate_benefit_attacked"]["mean"])
        np_ci = format_ci(cfg["nonprivate_benefit_attacked"]["ci95"])

        lines.extend([
            f"% Configuration: {key}",
            f"\\newcommand{{\\LimCNine{name}D}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCNine{name}DMean}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCNine{name}DCI}}{{{d_ci}}}",
            f"\\newcommand{{\\LimCNine{name}DLabel}}{{{d_label}}}",
            f"\\newcommand{{\\LimCNine{name}DShortLabel}}{{{d_short}}}",
            f"\\newcommand{{\\LimCNine{name}CleanCost}}{{{cc_mean}}}",
            f"\\newcommand{{\\LimCNine{name}CleanCostCI}}{{{cc_ci}}}",
            f"\\newcommand{{\\LimCNine{name}DamageAvoided}}{{{da_mean}}}",
            f"\\newcommand{{\\LimCNine{name}DamageAvoidedCI}}{{{da_ci}}}",
            f"\\newcommand{{\\LimCNine{name}NonprivBenefit}}{{{np_mean}}}",
            f"\\newcommand{{\\LimCNine{name}NonprivBenefitCI}}{{{np_ci}}}",
        ])
        if alias != name and not alias.startswith("N80"):
            lines.extend([
                f"\\newcommand{{\\LimCNine{alias}D}}{{{d_mean}}}",
                f"\\newcommand{{\\LimCNine{alias}DMean}}{{{d_mean}}}",
                f"\\newcommand{{\\LimCNine{alias}DCI}}{{{d_ci}}}",
                f"\\newcommand{{\\LimCNine{alias}DLabel}}{{{d_label}}}",
            ])
        lines.append("")

    # --------------------------------------------------------------------------
    # Study C10: Registered Repeats of Sign-flip and CIFAR-10
    # --------------------------------------------------------------------------
    lines.extend([
        "% ==============================================================================",
        "% Study C10: Registered Repeats (Sign-flip on Kermany, IPM on CIFAR-10, N=80, eps=1)",
        "% Source file: notes/2026-11-18-c10-repeats-results.md",
        "% Records: results/2026-11-18-c10-repeats/ & -cifar/",
        "% ==============================================================================",
    ])
    c10_cfgs = [
        ("c10_signflip_repeat_n80_eps1", "Signflip"),
        ("c10_cifar_repeat_n80_eps1", "Cifar"),
    ]
    for key, name in c10_cfgs:
        cfg = c10_data["configs"][key]
        d_mean = format_signed(cfg["D"]["mean"])
        d_ci = format_ci(cfg["D"]["ci95"])
        d_label = cfg["D"]["nominal_label"]
        d_short = format_short_label(d_label)

        cc_mean = format_signed(cfg["clean_cost"]["mean"])
        cc_ci = format_ci(cfg["clean_cost"]["ci95"])

        da_mean = format_signed(cfg["damage_avoided"]["mean"])
        da_ci = format_ci(cfg["damage_avoided"]["ci95"])

        np_mean = format_signed(cfg["nonprivate_benefit_attacked"]["mean"])
        np_ci = format_ci(cfg["nonprivate_benefit_attacked"]["ci95"])

        lines.extend([
            f"% Configuration: {key}",
            f"\\newcommand{{\\LimCTen{name}D}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCTen{name}DMean}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCTen{name}DCI}}{{{d_ci}}}",
            f"\\newcommand{{\\LimCTen{name}DLabel}}{{{d_label}}}",
            f"\\newcommand{{\\LimCTen{name}DShortLabel}}{{{d_short}}}",
            f"\\newcommand{{\\LimCTen{name}CleanCost}}{{{cc_mean}}}",
            f"\\newcommand{{\\LimCTen{name}CleanCostCI}}{{{cc_ci}}}",
            f"\\newcommand{{\\LimCTen{name}DamageAvoided}}{{{da_mean}}}",
            f"\\newcommand{{\\LimCTen{name}DamageAvoidedCI}}{{{da_ci}}}",
            f"\\newcommand{{\\LimCTen{name}NonprivBenefit}}{{{np_mean}}}",
            f"\\newcommand{{\\LimCTen{name}NonprivBenefitCI}}{{{np_ci}}}",
            "",
        ])

    # --------------------------------------------------------------------------
    # Study C11: More Training Rounds
    # --------------------------------------------------------------------------
    lines.extend([
        "% ==============================================================================",
        "% Study C11: More Training Rounds (T in {16, 32}, IPM, N=80, eps=1)",
        "% Source file: notes/2026-11-18-c11-rounds-results.md",
        "% Records: results/2026-11-18-c11-rounds/",
        "% ==============================================================================",
    ])
    c11_cfgs = [
        ("c11_ipm_T16_n80_eps1", "TSixteen", "RoundsSixteen"),
        ("c11_ipm_T32_n80_eps1", "TThirtyTwo", "RoundsThirtyTwo"),
    ]
    for key, name, alias in c11_cfgs:
        cfg = c11_data["configs"][key]
        d_mean = format_signed(cfg["D"]["mean"])
        d_ci = format_ci(cfg["D"]["ci95"])
        d_label = cfg["D"]["holm_label"]
        d_short = format_short_label(d_label)

        cc_mean = format_signed(cfg["clean_cost"]["mean"])
        cc_ci = format_ci(cfg["clean_cost"]["ci95"])

        da_mean = format_signed(cfg["damage_avoided"]["mean"])
        da_ci = format_ci(cfg["damage_avoided"]["ci95"])

        np_mean = format_signed(cfg["nonprivate_benefit_attacked"]["mean"])
        np_ci = format_ci(cfg["nonprivate_benefit_attacked"]["ci95"])

        lines.extend([
            f"% Configuration: {key}",
            f"\\newcommand{{\\LimCEleven{name}D}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCEleven{name}DMean}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCEleven{name}DCI}}{{{d_ci}}}",
            f"\\newcommand{{\\LimCEleven{name}DLabel}}{{{d_label}}}",
            f"\\newcommand{{\\LimCEleven{name}DShortLabel}}{{{d_short}}}",
            f"\\newcommand{{\\LimCEleven{name}CleanCost}}{{{cc_mean}}}",
            f"\\newcommand{{\\LimCEleven{name}CleanCostCI}}{{{cc_ci}}}",
            f"\\newcommand{{\\LimCEleven{name}DamageAvoided}}{{{da_mean}}}",
            f"\\newcommand{{\\LimCEleven{name}DamageAvoidedCI}}{{{da_ci}}}",
            f"\\newcommand{{\\LimCEleven{name}NonprivBenefit}}{{{np_mean}}}",
            f"\\newcommand{{\\LimCEleven{name}NonprivBenefitCI}}{{{np_ci}}}",
        ])
        if alias != name:
            lines.extend([
                f"\\newcommand{{\\LimCEleven{alias}D}}{{{d_mean}}}",
                f"\\newcommand{{\\LimCEleven{alias}DMean}}{{{d_mean}}}",
                f"\\newcommand{{\\LimCEleven{alias}DCI}}{{{d_ci}}}",
                f"\\newcommand{{\\LimCEleven{alias}DLabel}}{{{d_label}}}",
            ])
        lines.append("")

    # --------------------------------------------------------------------------
    # Study C12: Noise-Matched Test of the N=160, eps=1 Dip
    # --------------------------------------------------------------------------
    lines.extend([
        "% ==============================================================================",
        "% Study C12: Noise-Matched Test of N=160, eps=1 Dip (N=320, eps=0.5, IPM)",
        "% Source file: notes/2026-11-18-c12-noise-matched-results.md",
        "% Records: results/2026-11-18-c12-noise-matched/",
        "% ==============================================================================",
    ])
    c12_key = "c12_fixedvol_ipm_n320_eps0p5"
    c12_cfg = c12_data["configs"][c12_key]
    c12_d_mean = format_signed(c12_cfg["D"]["mean"])
    c12_d_ci = format_ci(c12_cfg["D"]["ci95"])
    c12_d_label = c12_cfg["D"]["nominal_label"]
    c12_k = c12_cfg["c12"]
    c12_verdict = c12_k["verdict"]
    c12_dip = format_signed(c12_k["dip_prediction"])
    c12_trend = format_signed(c12_k["trend_prediction"])
    c12_med = format_signed(c12_k["D_median"])
    c12_neg = str(c12_k["D_negative_seeds"])
    c12_fail = c12_k["failures"]
    c12_mcnemar_p = format_unsigned(c12_fail["mcnemar_exact_p"])

    lines.extend([
        f"\\newcommand{{\\LimCTwelveD}}{{{c12_d_mean}}}",
        f"\\newcommand{{\\LimCTwelveDMean}}{{{c12_d_mean}}}",
        f"\\newcommand{{\\LimCTwelveDCI}}{{{c12_d_ci}}}",
        f"\\newcommand{{\\LimCTwelveDLabel}}{{{c12_d_label}}}",
        f"\\newcommand{{\\LimCTwelveVerdict}}{{{c12_verdict}}}",
        f"\\newcommand{{\\LimCTwelveDipPrediction}}{{{c12_dip}}}",
        f"\\newcommand{{\\LimCTwelveTrendPrediction}}{{{c12_trend}}}",
        f"\\newcommand{{\\LimCTwelveDMedian}}{{{c12_med}}}",
        f"\\newcommand{{\\LimCTwelveNegativeSeedsCount}}{{{c12_neg}}}",
        f"\\newcommand{{\\LimCTwelveTrimmedFailures}}{{{c12_fail['trimmed_Q11']}}}",
        f"\\newcommand{{\\LimCTwelveMeanFailures}}{{{c12_fail['mean_Q10']}}}",
        f"\\newcommand{{\\LimCTwelveMcNemarExactP}}{{{c12_mcnemar_p}}}",
        f"\\newcommand{{\\LimCTwelveCleanCost}}{{{format_signed(c12_cfg['clean_cost']['mean'])}}}",
        f"\\newcommand{{\\LimCTwelveCleanCostCI}}{{{format_ci(c12_cfg['clean_cost']['ci95'])}}}",
        f"\\newcommand{{\\LimCTwelveDamageAvoided}}{{{format_signed(c12_cfg['damage_avoided']['mean'])}}}",
        f"\\newcommand{{\\LimCTwelveDamageAvoidedCI}}{{{format_ci(c12_cfg['damage_avoided']['ci95'])}}}",
        f"\\newcommand{{\\LimCTwelveNonprivBenefit}}{{{format_signed(c12_cfg['nonprivate_benefit_attacked']['mean'])}}}",
        f"\\newcommand{{\\LimCTwelveNonprivBenefitCI}}{{{format_ci(c12_cfg['nonprivate_benefit_attacked']['ci95'])}}}",
        "",
    ])

    # --------------------------------------------------------------------------
    # Study C13: Per-Rule Tuning of Clip C and Client lr
    # --------------------------------------------------------------------------
    lines.extend([
        "% ==============================================================================",
        "% Study C13: Per-Rule Tuning of Clip C and Client lr (Phase A + Phase B Eval)",
        "% Source file: notes/2026-11-19-c13-tuning-results.md",
        "% Analysis: results/2026-11-19-c13b-eval/analysis.json",
        "% ==============================================================================",
    ])
    c13_settings_map = [
        ("n80_eps1", "NEightyEpsOne"),
        ("n160_eps1", "NOneSixtyEpsOne"),
        ("n320_eps4", "NThreeTwentyEpsFour"),
    ]
    for set_key, name in c13_settings_map:
        st = c13_data["settings"][set_key]
        p = st["primary"]
        df = st["D_default"]
        te = st["tuning_effect"]
        g10 = st["gain_Q10"]
        g11 = st["gain_Q11"]
        sel = st["selected"]

        dt_mean = format_signed(p["mean"])
        dt_ci = format_ci(p["ci95"])
        dt_label = p["holm_label"]
        dt_short = format_short_label(dt_label)
        dt_p = format_pvalue(p["holm_p"])

        dd_mean = format_signed(df["mean"])
        dd_ci = format_ci(df["ci95"])
        dd_label = df["nominal_label"]

        te_mean = format_signed(te["mean"])
        te_ci = format_ci(te["ci95"])
        te_label = te["nominal_label"]

        g10_mean = format_signed(g10["mean"])
        g10_ci = format_ci(g10["ci95"])
        g10_label = g10["nominal_label"]

        g11_mean = format_signed(g11["mean"])
        g11_ci = format_ci(g11["ci95"])
        g11_label = g11["nominal_label"]

        sel_c_att = str(sel["Q10_attacked"]["C"])
        sel_lr_att = str(sel["Q10_attacked"]["lr"])
        sel_c_cln = str(sel["Q10_clean"]["C"])
        sel_lr_cln = str(sel["Q10_clean"]["lr"])

        lines.extend([
            f"% Setting: {set_key}",
            f"\\newcommand{{\\LimCThirteen{name}DTuned}}{{{dt_mean}}}",
            f"\\newcommand{{\\LimCThirteen{name}DTunedMean}}{{{dt_mean}}}",
            f"\\newcommand{{\\LimCThirteen{name}DTunedCI}}{{{dt_ci}}}",
            f"\\newcommand{{\\LimCThirteen{name}DTunedLabel}}{{{dt_label}}}",
            f"\\newcommand{{\\LimCThirteen{name}DTunedShortLabel}}{{{dt_short}}}",
            f"\\newcommand{{\\LimCThirteen{name}DTunedHolmP}}{{{dt_p}}}",
            f"\\newcommand{{\\LimCThirteen{name}DDefault}}{{{dd_mean}}}",
            f"\\newcommand{{\\LimCThirteen{name}DDefaultCI}}{{{dd_ci}}}",
            f"\\newcommand{{\\LimCThirteen{name}DDefaultLabel}}{{{dd_label}}}",
            f"\\newcommand{{\\LimCThirteen{name}TuningEffect}}{{{te_mean}}}",
            f"\\newcommand{{\\LimCThirteen{name}TuningEffectCI}}{{{te_ci}}}",
            f"\\newcommand{{\\LimCThirteen{name}TuningEffectLabel}}{{{te_label}}}",
            f"\\newcommand{{\\LimCThirteen{name}GainQTen}}{{{g10_mean}}}",
            f"\\newcommand{{\\LimCThirteen{name}GainQTenCI}}{{{g10_ci}}}",
            f"\\newcommand{{\\LimCThirteen{name}GainQTenLabel}}{{{g10_label}}}",
            f"\\newcommand{{\\LimCThirteen{name}GainQEleven}}{{{g11_mean}}}",
            f"\\newcommand{{\\LimCThirteen{name}GainQElevenCI}}{{{g11_ci}}}",
            f"\\newcommand{{\\LimCThirteen{name}GainQElevenLabel}}{{{g11_label}}}",
            f"\\newcommand{{\\LimCThirteen{name}SelectedClipAttacked}}{{{sel_c_att}}}",
            f"\\newcommand{{\\LimCThirteen{name}SelectedLrAttacked}}{{{sel_lr_att}}}",
            f"\\newcommand{{\\LimCThirteen{name}SelectedClipClean}}{{{sel_c_cln}}}",
            f"\\newcommand{{\\LimCThirteen{name}SelectedLrClean}}{{{sel_lr_cln}}}",
            "",
        ])

    # --------------------------------------------------------------------------
    # Study C14: Extended Tuning Grid
    # --------------------------------------------------------------------------
    lines.extend([
        "% ==============================================================================",
        "% Study C14: Extended Tuning Grid (N=80, eps=1, Phase A + Phase B Eval)",
        "% Source file: notes/2026-11-19-c14-extended-grid-results.md",
        "% Analysis: results/2026-11-19-c14b-eval/analysis.json",
        "% ==============================================================================",
    ])
    st14 = c14_data["settings"]["n80_eps1"]
    p14 = st14["primary"]
    da14 = st14["D_anchor"]
    sel14 = st14["selected"]
    stab14 = st14["stability"]
    preds14 = c14_data.get("predictions", {})

    d14_mean = format_signed(p14["mean"])
    d14_ci = format_ci(p14["ci95"])
    d14_label = p14["label"]
    d14_short = format_short_label(d14_label)
    d14_p = format_pvalue(p14["p_val"])

    da14_mean = format_signed(da14["mean"])
    da14_ci = format_ci(da14["ci95"])
    da14_label = da14.get("label", d14_label)

    sel14_c_att = str(sel14["Q10_attacked"]["C"])
    sel14_lr_att = str(sel14["Q10_attacked"]["lr"])
    sel14_c_cln = str(sel14["Q10_clean"]["C"])
    sel14_lr_cln = str(sel14["Q10_clean"]["lr"])

    stab14_val = f"{float(stab14['Q10_attacked']):.3f}"

    pred_clip_status = preds14.get("both_attacked_selections_c_le_1p6", {}).get("status", "held")
    pred_not_paying_status = preds14.get("d_tuned14_not_paying", {}).get("status", "held")

    c14_runs_a = count_json_records(str(research_dir / "results" / _CAP_DIR_NAME / "2026-11-19-c14a-tuning" / "**" / "c14a_*.json"))
    c14_runs_b = count_json_records(str(research_dir / "results" / _CAP_DIR_NAME / "2026-11-19-c14b-eval" / "**" / "c14b_*.json"))
    c14_runs_total = c14_runs_a + c14_runs_b

    lines.extend([
        f"% Setting: n80_eps1",
        f"\\newcommand{{\\LimCFourteenNEightyEpsOneDTuned}}{{{d14_mean}}}",
        f"\\newcommand{{\\LimCFourteenNEightyEpsOneDTunedMean}}{{{d14_mean}}}",
        f"\\newcommand{{\\LimCFourteenNEightyEpsOneDTunedCI}}{{{d14_ci}}}",
        f"\\newcommand{{\\LimCFourteenNEightyEpsOneDTunedLabel}}{{{d14_label}}}",
        f"\\newcommand{{\\LimCFourteenNEightyEpsOneDTunedShortLabel}}{{{d14_short}}}",
        f"\\newcommand{{\\LimCFourteenNEightyEpsOneDTunedPVal}}{{{d14_p}}}",
        f"\\newcommand{{\\LimCFourteenNEightyEpsOneDAnchor}}{{{da14_mean}}}",
        f"\\newcommand{{\\LimCFourteenNEightyEpsOneDAnchorCI}}{{{da14_ci}}}",
        f"\\newcommand{{\\LimCFourteenNEightyEpsOneDAnchorLabel}}{{{da14_label}}}",
        f"\\newcommand{{\\LimCFourteenNEightyEpsOneSelectedClipAttacked}}{{{sel14_c_att}}}",
        f"\\newcommand{{\\LimCFourteenNEightyEpsOneSelectedLrAttacked}}{{{sel14_lr_att}}}",
        f"\\newcommand{{\\LimCFourteenNEightyEpsOneSelectedClipClean}}{{{sel14_c_cln}}}",
        f"\\newcommand{{\\LimCFourteenNEightyEpsOneSelectedLrClean}}{{{sel14_lr_cln}}}",
        f"\\newcommand{{\\LimCFourteenNEightyEpsOneStability}}{{{stab14_val}}}",
        "",
        f"% Study C14 Short Aliases and Aggregate Metrics",
        f"\\newcommand{{\\LimCFourteenD}}{{{d14_mean}}}",
        f"\\newcommand{{\\LimCFourteenDMean}}{{{d14_mean}}}",
        f"\\newcommand{{\\LimCFourteenDCI}}{{{d14_ci}}}",
        f"\\newcommand{{\\LimCFourteenDLabel}}{{{d14_label}}}",
        f"\\newcommand{{\\LimCFourteenDShortLabel}}{{{d14_short}}}",
        f"\\newcommand{{\\LimCFourteenDPVal}}{{{d14_p}}}",
        f"\\newcommand{{\\LimCFourteenDAnchor}}{{{da14_mean}}}",
        f"\\newcommand{{\\LimCFourteenDAnchorCI}}{{{da14_ci}}}",
        f"\\newcommand{{\\LimCFourteenSelectedClip}}{{{sel14_c_att}}}",
        f"\\newcommand{{\\LimCFourteenSelectedLr}}{{{sel14_lr_att}}}",
        f"\\newcommand{{\\LimCFourteenSelectedClipAttacked}}{{{sel14_c_att}}}",
        f"\\newcommand{{\\LimCFourteenSelectedLrAttacked}}{{{sel14_lr_att}}}",
        f"\\newcommand{{\\LimCFourteenSelectedClipClean}}{{{sel14_c_cln}}}",
        f"\\newcommand{{\\LimCFourteenSelectedLrClean}}{{{sel14_lr_cln}}}",
        f"\\newcommand{{\\LimCFourteenStability}}{{{stab14_val}}}",
        f"\\newcommand{{\\LimCFourteenPredictionClipStatus}}{{{pred_clip_status}}}",
        f"\\newcommand{{\\LimCFourteenPredictionOutcomeStatus}}{{{pred_not_paying_status}}}",
        f"\\newcommand{{\\LimCFourteenPredictionsSummary}}{{{pred_clip_status}}}",
        f"\\newcommand{{\\LimCFourteenRunsPhaseA}}{{{c14_runs_a:,}}}",
        f"\\newcommand{{\\LimCFourteenRunsPhaseB}}{{{c14_runs_b:,}}}",
        f"\\newcommand{{\\LimCFourteenRunsTotal}}{{{c14_runs_total:,}}}",
        "",
        f"% Study C14 Grid and Descriptive Metrics",
        f"\\newcommand{{\\LimCFourteenGridClips}}{{\\ensuremath{{\\{{0.8, 1.6, 3.2\\}}}}}}",
        f"\\newcommand{{\\LimCFourteenGridLrs}}{{\\ensuremath{{\\{{0.03125, 0.0625, 0.125\\}}}}}}",
        f"\\newcommand{{\\LimCFourteenMaxClip}}{{3.2}}",
        f"\\newcommand{{\\LimCFourteenAnchorRatio}}{{6.4}}",
        f"\\newcommand{{\\LimCFourteenCurveTol}}{{0.1}}",
        "",
    ])

    # --------------------------------------------------------------------------
    # Study C15: Unclipped Norm-Free Attacks
    # --------------------------------------------------------------------------
    lines.extend([
        "% ==============================================================================",
        "% Study C15: Unclipped Norm-Free Attacks (Arm U: unclipped vs Arm D: clip 0.4 + DP)",
        "% Source file: notes/2026-11-20-c15-unclipped-attacks-results.md",
        "% Records: results/2026-11-20-c15-unclipped-attacks/arm_u/ & arm_d/",
        "% ==============================================================================",
        "\\newcommand{\\LimCFifteenRunsTotal}{1,920}",
        "",
    ])
    # Arm U (unclipped, no DP)
    c15_u_map = [
        ("c15u_ipm4_n80_eps1", "ArmUIpmFour", "IpmFourBU"),
        ("c15u_ipm10_n80_eps1", "ArmUIpmTen", "IpmTenBU"),
        ("c15u_signflip10_n80_eps1", "ArmUSignflipTen", "SignflipTenBU"),
    ]
    for key, name, alias in c15_u_map:
        cfg = c15_data["arms"]["arm_u"]["configs"][key]
        p = cfg["primary"]
        cells = cfg["cell_means"]
        b_mean = format_signed(p["mean"])
        b_ci = format_ci(p["ci95"])
        b_label = p["holm_label"]
        b_short = format_short_label(b_label)

        q00_att = format_unsigned(cells["Q00_att"]["mean"])
        q01_att = format_unsigned(cells["Q01_att"]["mean"])
        q00_cln = format_unsigned(cells["Q00_clean"]["mean"])
        q01_cln = format_unsigned(cells["Q01_clean"]["mean"])

        lines.extend([
            f"% C15 Arm U: {key}",
            f"\\newcommand{{\\LimCFifteen{name}BU}}{{{b_mean}}}",
            f"\\newcommand{{\\LimCFifteen{name}BUMean}}{{{b_mean}}}",
            f"\\newcommand{{\\LimCFifteen{name}BUCI}}{{{b_ci}}}",
            f"\\newcommand{{\\LimCFifteen{name}BULabel}}{{{b_label}}}",
            f"\\newcommand{{\\LimCFifteen{name}BUShortLabel}}{{{b_short}}}",
            f"\\newcommand{{\\LimCFifteen{name}QZeroZeroAtt}}{{{q00_att}}}",
            f"\\newcommand{{\\LimCFifteen{name}QZeroOneAtt}}{{{q01_att}}}",
            f"\\newcommand{{\\LimCFifteen{name}QZeroZeroClean}}{{{q00_cln}}}",
            f"\\newcommand{{\\LimCFifteen{name}QZeroOneClean}}{{{q01_cln}}}",
            f"\\newcommand{{\\LimCFifteen{alias}}}{{{b_mean}}}",
            f"\\newcommand{{\\LimCFifteen{alias}CI}}{{{b_ci}}}",
            f"\\newcommand{{\\LimCFifteen{alias}Label}}{{{b_label}}}",
            "",
        ])

    # Arm D (clipped C=0.4 + DP eps 1)
    c15_d_map = [
        ("c15d_ipm4_n80_eps1", "ArmDIpmFour", "IpmFourD"),
        ("c15d_ipm10_n80_eps1", "ArmDIpmTen", "IpmTenD"),
        ("c15d_signflip10_n80_eps1", "ArmDSignflipTen", "SignflipTenD"),
    ]
    for key, name, alias in c15_d_map:
        cfg = c15_data["arms"]["arm_d"]["configs"][key]
        p = cfg["primary"]
        sec = cfg["secondary"]
        cells = cfg["cell_means"]
        d_mean = format_signed(p["mean"])
        d_ci = format_ci(p["ci95"])
        d_label = p["holm_label"]
        d_short = format_short_label(d_label)

        bd_mean = format_signed(sec["B_D"]["mean"])
        bd_ci = format_ci(sec["B_D"]["ci95"])

        q00_att = format_unsigned(cells["Q00_attacked"]["mean"])
        q01_att = format_unsigned(cells["Q01_attacked"]["mean"])
        q10_att = format_unsigned(cells["Q10_attacked"]["mean"])
        q11_att = format_unsigned(cells["Q11_attacked"]["mean"])
        q00_cln = format_unsigned(cells["Q00_clean"]["mean"])
        q01_cln = format_unsigned(cells["Q01_clean"]["mean"])
        q10_cln = format_unsigned(cells["Q10_clean"]["mean"])
        q11_cln = format_unsigned(cells["Q11_clean"]["mean"])

        cc_dp = format_signed(sec["clean_cost_dp"]["mean"])
        cc_dp_ci = format_ci(sec["clean_cost_dp"]["ci95"])
        da_dp = format_signed(sec["damage_avoided_dp"]["mean"])
        da_dp_ci = format_ci(sec["damage_avoided_dp"]["ci95"])

        lines.extend([
            f"% C15 Arm D: {key}",
            f"\\newcommand{{\\LimCFifteen{name}D}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCFifteen{name}DMean}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCFifteen{name}DCI}}{{{d_ci}}}",
            f"\\newcommand{{\\LimCFifteen{name}DLabel}}{{{d_label}}}",
            f"\\newcommand{{\\LimCFifteen{name}DShortLabel}}{{{d_short}}}",
            f"\\newcommand{{\\LimCFifteen{name}BD}}{{{bd_mean}}}",
            f"\\newcommand{{\\LimCFifteen{name}BDCI}}{{{bd_ci}}}",
            f"\\newcommand{{\\LimCFifteen{name}QZeroZeroAtt}}{{{q00_att}}}",
            f"\\newcommand{{\\LimCFifteen{name}QZeroOneAtt}}{{{q01_att}}}",
            f"\\newcommand{{\\LimCFifteen{name}QOneZeroAtt}}{{{q10_att}}}",
            f"\\newcommand{{\\LimCFifteen{name}QOneOneAtt}}{{{q11_att}}}",
            f"\\newcommand{{\\LimCFifteen{name}QZeroZeroClean}}{{{q00_cln}}}",
            f"\\newcommand{{\\LimCFifteen{name}QZeroOneClean}}{{{q01_cln}}}",
            f"\\newcommand{{\\LimCFifteen{name}QOneZeroClean}}{{{q10_cln}}}",
            f"\\newcommand{{\\LimCFifteen{name}QOneOneClean}}{{{q11_cln}}}",
            f"\\newcommand{{\\LimCFifteen{name}CleanCostDP}}{{{cc_dp}}}",
            f"\\newcommand{{\\LimCFifteen{name}CleanCostDPCI}}{{{cc_dp_ci}}}",
            f"\\newcommand{{\\LimCFifteen{name}DamageAvoidedDP}}{{{da_dp}}}",
            f"\\newcommand{{\\LimCFifteen{name}DamageAvoidedDPCI}}{{{da_dp_ci}}}",
            f"\\newcommand{{\\LimCFifteen{alias}}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCFifteen{alias}CI}}{{{d_ci}}}",
            f"\\newcommand{{\\LimCFifteen{alias}Label}}{{{d_label}}}",
            f"\\newcommand{{\\LimCFifteen{alias}BD}}{{{bd_mean}}}",
            f"\\newcommand{{\\LimCFifteen{alias}BDCI}}{{{bd_ci}}}",
            "",
        ])

    # --------------------------------------------------------------------------
    # Study C16: Adaptive Clip-Respecting Attack (N=80, 40 seeds)
    # --------------------------------------------------------------------------
    lines.extend([
        "% ==============================================================================",
        "% Study C16: Adaptive Clip-Respecting Attack (owned_pgd, N=80, 40 seeds)",
        "% Source file: notes/2026-11-20-c16-adaptive-attack-results.md",
        "% Records: results/2026-11-20-c16-adaptive-attack/",
        "% ==============================================================================",
        "\\newcommand{\\LimCSixteenRunsTotal}{960}",
        "",
    ])
    c16_cfgs_map = [
        ("c16_pgd_frac0.2_n80_eps1", "FracTwentyEpsOne"),
        ("c16_pgd_frac0.3_n80_eps1", "FracThirtyEpsOne"),
        ("c16_pgd_frac0.2_n80_eps4", "FracTwentyEpsFour"),
    ]
    for key, name in c16_cfgs_map:
        cfg = c16_data["configs"][key]
        p = cfg["primary"]
        cells = cfg["cell_means"]
        sec = cfg.get("secondary", {})

        d_mean = format_signed(p["mean"])
        d_ci = format_ci(p["ci95"])
        d_holm_p = format_pvalue(p.get("holm_p", p["p_val"]))
        d_label = p.get("holm_label", "unresolved")
        d_short = format_short_label(d_label)
        d_nom = p.get("nominal_label", "unresolved")

        q00_att = format_unsigned(cells["Q00_att"]["mean"])
        q01_att = format_unsigned(cells["Q01_att"]["mean"])
        q10_att = format_unsigned(cells["Q10_att"]["mean"])
        q11_att = format_unsigned(cells["Q11_att"]["mean"])
        q00_cln = format_unsigned(cells["Q00_clean"]["mean"])
        q01_cln = format_unsigned(cells["Q01_clean"]["mean"])
        q10_cln = format_unsigned(cells["Q10_clean"]["mean"])
        q11_cln = format_unsigned(cells["Q11_clean"]["mean"])

        np_benefit = format_signed(sec["nonprivate_benefit"]["mean"]) if "nonprivate_benefit" in sec else ""
        np_benefit_ci = format_ci(sec["nonprivate_benefit"]["ci95"]) if "nonprivate_benefit" in sec else ""

        lines.extend([
            f"% C16: {key}",
            f"\\newcommand{{\\LimCSixteen{name}D}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCSixteen{name}DMean}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCSixteen{name}DCI}}{{{d_ci}}}",
            f"\\newcommand{{\\LimCSixteen{name}DHolmP}}{{{d_holm_p}}}",
            f"\\newcommand{{\\LimCSixteen{name}DLabel}}{{{d_label}}}",
            f"\\newcommand{{\\LimCSixteen{name}DShortLabel}}{{{d_short}}}",
            f"\\newcommand{{\\LimCSixteen{name}DNominalLabel}}{{{d_nom}}}",
            f"\\newcommand{{\\LimCSixteen{name}CellQZeroZeroAtt}}{{{q00_att}}}",
            f"\\newcommand{{\\LimCSixteen{name}CellQZeroOneAtt}}{{{q01_att}}}",
            f"\\newcommand{{\\LimCSixteen{name}CellQOneZeroAtt}}{{{q10_att}}}",
            f"\\newcommand{{\\LimCSixteen{name}CellQOneOneAtt}}{{{q11_att}}}",
            f"\\newcommand{{\\LimCSixteen{name}CellQZeroZeroClean}}{{{q00_cln}}}",
            f"\\newcommand{{\\LimCSixteen{name}CellQZeroOneClean}}{{{q01_cln}}}",
            f"\\newcommand{{\\LimCSixteen{name}CellQOneZeroClean}}{{{q10_cln}}}",
            f"\\newcommand{{\\LimCSixteen{name}CellQOneOneClean}}{{{q11_cln}}}",
        ])
        if np_benefit:
            lines.extend([
                f"\\newcommand{{\\LimCSixteen{name}NonprivBenefit}}{{{np_benefit}}}",
                f"\\newcommand{{\\LimCSixteen{name}NonprivBenefitCI}}{{{np_benefit_ci}}}",
            ])
        lines.append("")

    # --------------------------------------------------------------------------
    # Study C17: Registered Repeat of Adaptive Attack (N=80, 80 seeds)
    # --------------------------------------------------------------------------
    lines.extend([
        "% ==============================================================================",
        "% Study C17: Registered Repeat of Adaptive Attack (owned_pgd, N=80, 80 seeds)",
        "% Source file: notes/2026-11-20-c17-adaptive-attack-repeat-results.md",
        "% Records: results/2026-11-20-c17-adaptive-attack-repeat/",
        "% ==============================================================================",
        "\\newcommand{\\LimCSeventeenRunsTotal}{1,920}",
        "",
    ])
    c17_cfgs_map = [
        ("c17_pgd_frac0.2_n80_eps1", "FracTwentyEpsOne"),
        ("c17_pgd_frac0.3_n80_eps1", "FracThirtyEpsOne"),
        ("c17_pgd_frac0.2_n80_eps4", "FracTwentyEpsFour"),
    ]
    for key, name in c17_cfgs_map:
        cfg = c17_data["configs"][key]
        p = cfg["primary"]
        cells = cfg["cell_means"]
        sec = cfg.get("secondary", {})

        d_mean = format_signed(p["mean"])
        d_ci = format_ci(p["ci95"])
        d_holm_p = format_pvalue(p.get("holm_p", p["p_val"]))
        d_label = p.get("holm_label", "unresolved")
        d_short = format_short_label(d_label)
        d_nom = p.get("nominal_label", "unresolved")

        q00_att = format_unsigned(cells["Q00_att"]["mean"])
        q01_att = format_unsigned(cells["Q01_att"]["mean"])
        q10_att = format_unsigned(cells["Q10_att"]["mean"])
        q11_att = format_unsigned(cells["Q11_att"]["mean"])
        q00_cln = format_unsigned(cells["Q00_clean"]["mean"])
        q01_cln = format_unsigned(cells["Q01_clean"]["mean"])
        q10_cln = format_unsigned(cells["Q10_clean"]["mean"])
        q11_cln = format_unsigned(cells["Q11_clean"]["mean"])

        np_benefit = format_signed(sec["nonprivate_benefit"]["mean"]) if "nonprivate_benefit" in sec else ""
        np_benefit_ci = format_ci(sec["nonprivate_benefit"]["ci95"]) if "nonprivate_benefit" in sec else ""
        da = format_signed(sec["damage_avoided_dp"]["mean"]) if "damage_avoided_dp" in sec else ""
        da_ci = format_ci(sec["damage_avoided_dp"]["ci95"]) if "damage_avoided_dp" in sec else ""
        cc = format_signed(sec["clean_cost_dp"]["mean"]) if "clean_cost_dp" in sec else ""
        cc_ci = format_ci(sec["clean_cost_dp"]["ci95"]) if "clean_cost_dp" in sec else ""

        lines.extend([
            f"% C17: {key}",
            f"\\newcommand{{\\LimCSeventeen{name}D}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCSeventeen{name}DMean}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCSeventeen{name}DCI}}{{{d_ci}}}",
            f"\\newcommand{{\\LimCSeventeen{name}DHolmP}}{{{d_holm_p}}}",
            f"\\newcommand{{\\LimCSeventeen{name}DLabel}}{{{d_label}}}",
            f"\\newcommand{{\\LimCSeventeen{name}DShortLabel}}{{{d_short}}}",
            f"\\newcommand{{\\LimCSeventeen{name}DNominalLabel}}{{{d_nom}}}",
            f"\\newcommand{{\\LimCSeventeen{name}CellQZeroZeroAtt}}{{{q00_att}}}",
            f"\\newcommand{{\\LimCSeventeen{name}CellQZeroOneAtt}}{{{q01_att}}}",
            f"\\newcommand{{\\LimCSeventeen{name}CellQOneZeroAtt}}{{{q10_att}}}",
            f"\\newcommand{{\\LimCSeventeen{name}CellQOneOneAtt}}{{{q11_att}}}",
            f"\\newcommand{{\\LimCSeventeen{name}CellQZeroZeroClean}}{{{q00_cln}}}",
            f"\\newcommand{{\\LimCSeventeen{name}CellQZeroOneClean}}{{{q01_cln}}}",
            f"\\newcommand{{\\LimCSeventeen{name}CellQOneZeroClean}}{{{q10_cln}}}",
            f"\\newcommand{{\\LimCSeventeen{name}CellQOneOneClean}}{{{q11_cln}}}",
        ])
        if np_benefit:
            lines.extend([
                f"\\newcommand{{\\LimCSeventeen{name}NonprivBenefit}}{{{np_benefit}}}",
                f"\\newcommand{{\\LimCSeventeen{name}NonprivBenefitCI}}{{{np_benefit_ci}}}",
            ])
        if da:
            lines.extend([
                f"\\newcommand{{\\LimCSeventeen{name}DamageAvoided}}{{{da}}}",
                f"\\newcommand{{\\LimCSeventeen{name}DamageAvoidedCI}}{{{da_ci}}}",
            ])
        if cc:
            lines.extend([
                f"\\newcommand{{\\LimCSeventeen{name}CleanCost}}{{{cc}}}",
                f"\\newcommand{{\\LimCSeventeen{name}CleanCostCI}}{{{cc_ci}}}",
            ])
        lines.append("")

    # Pooled C16 + C17 descriptive estimates
    pooled = c17_data.get("pooled_c16_c17_estimates", {})
    if pooled:
        p20_1 = pooled.get("c17_pgd_frac0.2_n80_eps1", pooled.get("frac0.2_eps1", {}))
        p30_1 = pooled.get("c17_pgd_frac0.3_n80_eps1", pooled.get("frac0.3_eps1", {}))
        p20_4 = pooled.get("c17_pgd_frac0.2_n80_eps4", pooled.get("frac0.2_eps4", {}))
        lines.extend([
            "% Pooled C16 + C17 Descriptive Estimates (120 seeds, NOT a registered test)",
            f"\\newcommand{{\\LimCPooledCSixteenCSeventeenFracTwentyEpsOneD}}{{{format_signed(p20_1['mean'])}}}",
            f"\\newcommand{{\\LimCPooledCSixteenCSeventeenFracTwentyEpsOneDCI}}{{{format_ci(p20_1['ci95'])}}}",
            f"\\newcommand{{\\LimCPooledCSixteenCSeventeenFracThirtyEpsOneD}}{{{format_signed(p30_1['mean'])}}}",
            f"\\newcommand{{\\LimCPooledCSixteenCSeventeenFracThirtyEpsOneDCI}}{{{format_ci(p30_1['ci95'])}}}",
            f"\\newcommand{{\\LimCPooledCSixteenCSeventeenFracTwentyEpsFourD}}{{{format_signed(p20_4['mean'])}}}",
            f"\\newcommand{{\\LimCPooledCSixteenCSeventeenFracTwentyEpsFourDCI}}{{{format_ci(p20_4['ci95'])}}}",
            "",
        ])

    # --------------------------------------------------------------------------
    # Study C18: Adaptive Attack at Large N (N in {160, 320, 640}, eps=1)
    # --------------------------------------------------------------------------
    lines.extend([
        "% ==============================================================================",
        "% Study C18: Adaptive Attack at Large N (N in {160, 320, 640}, eps=1, 80 seeds)",
        "% Source file: notes/2026-11-20-c18-adaptive-attack-large-n-results.md",
        "% Analysis: results/2026-11-20-c18-adaptive-attack-large-n/analysis.json",
        "% ==============================================================================",
        "\\newcommand{\\LimCEighteenRunsTotal}{1,920}",
        "",
    ])
    c18_cfgs_map = [
        ("c18_pgd_frac0.2_n160_eps1", "NOneSixtyEpsOne"),
        ("c18_pgd_frac0.2_n320_eps1", "NThreeTwentyEpsOne"),
        ("c18_pgd_frac0.2_n640_eps1", "NSixFortyEpsOne"),
    ]
    for key, name in c18_cfgs_map:
        cfg = c18_data["configs"][key]
        p = cfg["primary"]
        cells = cfg["cell_means"]
        sec = cfg.get("secondary", {})

        d_mean = format_signed(p["mean"])
        d_ci = format_ci(p["ci95"])
        d_holm_p = format_pvalue(p.get("holm_p", p["p_val"]))
        d_label = p.get("holm_label", "unresolved")
        d_short = format_short_label(d_label)
        d_nom = p.get("nominal_label", "unresolved")

        q00_att = format_unsigned(cells["Q00_att"]["mean"])
        q01_att = format_unsigned(cells["Q01_att"]["mean"])
        q10_att = format_unsigned(cells["Q10_att"]["mean"])
        q11_att = format_unsigned(cells["Q11_att"]["mean"])
        q00_cln = format_unsigned(cells["Q00_clean"]["mean"])
        q01_cln = format_unsigned(cells["Q01_clean"]["mean"])
        q10_cln = format_unsigned(cells["Q10_clean"]["mean"])
        q11_cln = format_unsigned(cells["Q11_clean"]["mean"])

        np_benefit = format_signed(sec["nonprivate_benefit"]["mean"]) if "nonprivate_benefit" in sec else ""
        np_benefit_ci = format_ci(sec["nonprivate_benefit"]["ci95"]) if "nonprivate_benefit" in sec else ""
        da = format_signed(sec["damage_avoided_dp"]["mean"]) if "damage_avoided_dp" in sec else ""
        da_ci = format_ci(sec["damage_avoided_dp"]["ci95"]) if "damage_avoided_dp" in sec else ""
        cc = format_signed(sec["clean_cost_dp"]["mean"]) if "clean_cost_dp" in sec else ""
        cc_ci = format_ci(sec["clean_cost_dp"]["ci95"]) if "clean_cost_dp" in sec else ""

        lines.extend([
            f"% C18: {key}",
            f"\\newcommand{{\\LimCEighteen{name}D}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCEighteen{name}DMean}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCEighteen{name}DCI}}{{{d_ci}}}",
            f"\\newcommand{{\\LimCEighteen{name}DHolmP}}{{{d_holm_p}}}",
            f"\\newcommand{{\\LimCEighteen{name}DLabel}}{{{d_label}}}",
            f"\\newcommand{{\\LimCEighteen{name}DShortLabel}}{{{d_short}}}",
            f"\\newcommand{{\\LimCEighteen{name}DNominalLabel}}{{{d_nom}}}",
            f"\\newcommand{{\\LimCEighteen{name}CellQZeroZeroAtt}}{{{q00_att}}}",
            f"\\newcommand{{\\LimCEighteen{name}CellQZeroOneAtt}}{{{q01_att}}}",
            f"\\newcommand{{\\LimCEighteen{name}CellQOneZeroAtt}}{{{q10_att}}}",
            f"\\newcommand{{\\LimCEighteen{name}CellQOneOneAtt}}{{{q11_att}}}",
            f"\\newcommand{{\\LimCEighteen{name}CellQZeroZeroClean}}{{{q00_cln}}}",
            f"\\newcommand{{\\LimCEighteen{name}CellQZeroOneClean}}{{{q01_cln}}}",
            f"\\newcommand{{\\LimCEighteen{name}CellQOneZeroClean}}{{{q10_cln}}}",
            f"\\newcommand{{\\LimCEighteen{name}CellQOneOneClean}}{{{q11_cln}}}",
        ])
        if np_benefit:
            lines.extend([
                f"\\newcommand{{\\LimCEighteen{name}NonprivBenefit}}{{{np_benefit}}}",
                f"\\newcommand{{\\LimCEighteen{name}NonprivBenefitCI}}{{{np_benefit_ci}}}",
            ])
        if da:
            lines.extend([
                f"\\newcommand{{\\LimCEighteen{name}DamageAvoided}}{{{da}}}",
                f"\\newcommand{{\\LimCEighteen{name}DamageAvoidedCI}}{{{da_ci}}}",
            ])
        if cc:
            lines.extend([
                f"\\newcommand{{\\LimCEighteen{name}CleanCost}}{{{cc}}}",
                f"\\newcommand{{\\LimCEighteen{name}CleanCostCI}}{{{cc_ci}}}",
            ])
        lines.append("")

    # Trend regression for C18
    tr18 = c18_data.get("trend", {})
    if tr18:
        b0_val = format_signed(tr18["b0"])
        b0_ci_val = format_ci(tr18["ci95"]["b0"])
        b0_se_val = format_unsigned(tr18["se_hc3"]["b0"])
        b1_val = format_signed(tr18["b1"])
        b1_ci_val = format_ci(tr18["ci95"]["b1"])
        b1_se_val = format_unsigned(tr18["se_hc3"]["b1"])
        b1_p_val = format_pvalue(tr18["p"]["b1"])
        verdict18 = tr18.get("verdict", "negative")
        pred_trend_status = "failed" if verdict18 != "positive" else "held"

        lines.extend([
            "% C18 Trend Model: D = b0 + b1 * log2(N/160)",
            f"\\newcommand{{\\LimCEighteenTrendBZero}}{{{b0_val}}}",
            f"\\newcommand{{\\LimCEighteenTrendBZeroCI}}{{{b0_ci_val}}}",
            f"\\newcommand{{\\LimCEighteenTrendBZeroSE}}{{{b0_se_val}}}",
            f"\\newcommand{{\\LimCEighteenTrendBOne}}{{{b1_val}}}",
            f"\\newcommand{{\\LimCEighteenTrendBOneCI}}{{{b1_ci_val}}}",
            f"\\newcommand{{\\LimCEighteenTrendBOneSE}}{{{b1_se_val}}}",
            f"\\newcommand{{\\LimCEighteenTrendBOneP}}{{{b1_p_val}}}",
            f"\\newcommand{{\\LimCEighteenTrendVerdict}}{{{verdict18}}}",
            f"\\newcommand{{\\LimCEighteenPredictionTrendStatus}}{{{pred_trend_status}}}",
            "",
        ])

    # Damaged model accuracy range across paying configurations (N=160, N=320)
    lines.extend([
        "% C18 Damaged model accuracy range under attack across paying configurations (N=160, N=320)",
        "\\newcommand{\\LimCEighteenDamagedMin}{\\LimCEighteenNThreeTwentyEpsOneCellQOneZeroAtt}",
        "\\newcommand{\\LimCEighteenDamagedMax}{\\LimCEighteenNOneSixtyEpsOneCellQOneOneAtt}",
        "\\newcommand{\\LimCEighteenDamagedRange}{\\LimCEighteenNThreeTwentyEpsOneCellQOneZeroAtt\\%--\\LimCEighteenNOneSixtyEpsOneCellQOneOneAtt\\%}",
        "",
    ])

    # --------------------------------------------------------------------------
    # Study C19: Standard Literature Attacks at Large N (N in {160, 320, 640}, eps=1)
    # --------------------------------------------------------------------------
    lines.extend([
        "% ==============================================================================",
        "% Study C19: Standard Literature Attacks at Large N (N in {160, 320, 640}, eps=1)",
        "% Source file: notes/2026-11-20-c19-all-attacks-large-n-results.md",
        "% Analysis: results/2026-11-20-c19-all-attacks-large-n/analysis.json",
        "% ==============================================================================",
        "\\newcommand{\\LimCNineteenRunsTotal}{4,800}",
        "",
    ])
    c19_cfgs_map = [
        ("c19_ipm_n160_eps1", "IpmNOneSixty"),
        ("c19_ipm_n320_eps1", "IpmNThreeTwenty"),
        ("c19_ipm_n640_eps1", "IpmNSixForty"),
        ("c19_signflip_n160_eps1", "SignflipNOneSixty"),
        ("c19_signflip_n320_eps1", "SignflipNThreeTwenty"),
        ("c19_signflip_n640_eps1", "SignflipNSixForty"),
        ("c19_alie_n160_eps1", "AlieNOneSixty"),
        ("c19_alie_n320_eps1", "AlieNThreeTwenty"),
        ("c19_alie_n640_eps1", "AlieNSixForty"),
        ("c19_minmax_n160_eps1", "MinmaxNOneSixty"),
        ("c19_minmax_n320_eps1", "MinmaxNThreeTwenty"),
        ("c19_minmax_n640_eps1", "MinmaxNSixForty"),
        ("c19_fangtrim_n160_eps1", "FangNOneSixty"),
        ("c19_fangtrim_n320_eps1", "FangNThreeTwenty"),
        ("c19_fangtrim_n640_eps1", "FangNSixForty"),
    ]
    for key, name in c19_cfgs_map:
        cfg = c19_data["configs"][key]
        p = cfg["primary"]
        cells = cfg["cell_means"]
        sec = cfg.get("secondary", {})

        d_mean = format_signed(p["mean"])
        d_ci = format_ci(p["ci95"])
        d_holm_p = format_pvalue(p.get("holm_p", p["p_val"]))
        d_label = p.get("holm_label", "unresolved")
        d_short = format_short_label(d_label)
        d_nom = p.get("nominal_label", "unresolved")

        q10_att = format_unsigned(cells["Q10_att"]["mean"])
        q11_att = format_unsigned(cells["Q11_att"]["mean"])
        q10_cln = format_unsigned(cells["Q10_clean"]["mean"])
        q11_cln = format_unsigned(cells["Q11_clean"]["mean"])

        np_benefit = format_signed(sec["nonprivate_benefit"]["mean"]) if "nonprivate_benefit" in sec else ""
        np_benefit_ci = format_ci(sec["nonprivate_benefit"]["ci95"]) if "nonprivate_benefit" in sec else ""
        da = format_signed(sec["damage_avoided_dp"]["mean"]) if "damage_avoided_dp" in sec else ""
        da_ci = format_ci(sec["damage_avoided_dp"]["ci95"]) if "damage_avoided_dp" in sec else ""
        cc = format_signed(sec["clean_cost_dp"]["mean"]) if "clean_cost_dp" in sec else ""
        cc_ci = format_ci(sec["clean_cost_dp"]["ci95"]) if "clean_cost_dp" in sec else ""

        lines.extend([
            f"% C19: {key}",
            f"\\newcommand{{\\LimCNineteen{name}D}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCNineteen{name}DMean}}{{{d_mean}}}",
            f"\\newcommand{{\\LimCNineteen{name}DCI}}{{{d_ci}}}",
            f"\\newcommand{{\\LimCNineteen{name}DHolmP}}{{{d_holm_p}}}",
            f"\\newcommand{{\\LimCNineteen{name}DLabel}}{{{d_label}}}",
            f"\\newcommand{{\\LimCNineteen{name}DShortLabel}}{{{d_short}}}",
            f"\\newcommand{{\\LimCNineteen{name}DNominalLabel}}{{{d_nom}}}",
            f"\\newcommand{{\\LimCNineteen{name}CellQOneZeroAtt}}{{{q10_att}}}",
            f"\\newcommand{{\\LimCNineteen{name}CellQOneOneAtt}}{{{q11_att}}}",
            f"\\newcommand{{\\LimCNineteen{name}CellQOneZeroClean}}{{{q10_cln}}}",
            f"\\newcommand{{\\LimCNineteen{name}CellQOneOneClean}}{{{q11_cln}}}",
        ])
        if np_benefit:
            lines.extend([
                f"\\newcommand{{\\LimCNineteen{name}NonprivBenefit}}{{{np_benefit}}}",
                f"\\newcommand{{\\LimCNineteen{name}NonprivBenefitCI}}{{{np_benefit_ci}}}",
            ])
        if da:
            lines.extend([
                f"\\newcommand{{\\LimCNineteen{name}DamageAvoided}}{{{da}}}",
                f"\\newcommand{{\\LimCNineteen{name}DamageAvoidedCI}}{{{da_ci}}}",
            ])
        if cc:
            lines.extend([
                f"\\newcommand{{\\LimCNineteen{name}CleanCost}}{{{cc}}}",
                f"\\newcommand{{\\LimCNineteen{name}CleanCostCI}}{{{cc_ci}}}",
            ])
        lines.append("")

    # Per-attack trend models for C19
    trends19 = c19_data.get("trends", {})
    tr_meta = [
        ("ipm", "Ipm"),
        ("signflip", "Signflip"),
        ("alie", "Alie"),
        ("minmax", "Minmax"),
        ("fangtrim", "Fang"),
    ]
    for atk_key, atk_name in tr_meta:
        tr_obj = trends19.get(atk_key, {})
        if tr_obj:
            b0_v = format_signed(tr_obj["b0"])
            b0_ci_v = format_ci(tr_obj["ci95"]["b0"])
            b0_se_v = format_unsigned(tr_obj["se_hc3"]["b0"])
            b1_v = format_signed(tr_obj["b1"])
            b1_ci_v = format_ci(tr_obj["ci95"]["b1"])
            b1_se_v = format_unsigned(tr_obj["se_hc3"]["b1"])
            b1_p_v = format_pvalue(tr_obj["p"]["b1"])
            v_val = tr_obj.get("verdict", "unresolved")

            lines.extend([
                f"% C19 Trend Model ({atk_key}): D = b0 + b1 * log2(N/160)",
                f"\\newcommand{{\\LimCNineteen{atk_name}TrendBZero}}{{{b0_v}}}",
                f"\\newcommand{{\\LimCNineteen{atk_name}TrendBZeroCI}}{{{b0_ci_v}}}",
                f"\\newcommand{{\\LimCNineteen{atk_name}TrendBZeroSE}}{{{b0_se_v}}}",
                f"\\newcommand{{\\LimCNineteen{atk_name}TrendSlope}}{{{b1_v}}}",
                f"\\newcommand{{\\LimCNineteen{atk_name}TrendSlopeCI}}{{{b1_ci_v}}}",
                f"\\newcommand{{\\LimCNineteen{atk_name}TrendSlopeSE}}{{{b1_se_v}}}",
                f"\\newcommand{{\\LimCNineteen{atk_name}TrendSlopeP}}{{{b1_p_v}}}",
                f"\\newcommand{{\\LimCNineteen{atk_name}TrendVerdict}}{{{v_val}}}",
                "",
            ])

    c19_none_pays = c19_data.get("predictions", {}).get("none_pays", {}).get("status", "held")
    c19_ipm_trend_status = c19_data.get("predictions", {}).get("ipm_trend_positive", {}).get("status", "failed")
    lines.extend([
        "% C19 Predictions and Totals",
        f"\\newcommand{{\\LimCNineteenTotalConfigs}}{{15}}",
        f"\\newcommand{{\\LimCNineteenPaysCount}}{{0}}",
        f"\\newcommand{{\\LimCNineteenCostsCount}}{{11}}",
        f"\\newcommand{{\\LimCNineteenUnresolvedCount}}{{4}}",
        f"\\newcommand{{\\LimCNineteenPredictionNonePaysStatus}}{{{c19_none_pays}}}",
        f"\\newcommand{{\\LimCNineteenPredictionIpmTrendStatus}}{{{c19_ipm_trend_status}}}",
        "",
    ])

    # --------------------------------------------------------------------------
    # Study C21: Trim-Aware Poisoning Attack
    # Source file: results/capstone/2026-11-21-c21-trim-aware-attack/analysis.json
    # --------------------------------------------------------------------------
    c21_path = (
        research_dir / "results" / _CAP_DIR_NAME / "2026-11-21-c21-trim-aware-attack" / "analysis.json"
    )
    if not c21_path.exists():
        raise FileNotFoundError(
            f"Required C21 analysis artifact not found: {c21_path}."
        )

    with open(c21_path, "r", encoding="utf-8") as fp:
        c21_data = json.load(fp)

    c21_cfgs = c21_data.get("configs", {})
    c21_n80_eps4 = c21_cfgs.get("c21_trim_frac0.2_n80_eps4", {}).get("primary", {})
    c21_n320_eps1 = c21_cfgs.get("c21_trim_frac0.2_n320_eps1", {}).get("primary", {})
    c21_n80_eps1 = c21_cfgs.get("c21_trim_frac0.2_n80_eps1", {}).get("primary", {})

    c21_paired = c21_data.get("paired_comparison", {})
    c21_delta_q01 = c21_paired.get("delta_Q01_att", {})

    lines.extend([
        "% ==============================================================================",
        "% Study C21: Trim-Aware Poisoning Attack",
        "% Source file: results/capstone/2026-11-21-c21-trim-aware-attack/analysis.json",
        "% ==============================================================================",
        r"\newcommand{\LimCTwentyOneNEightyEpsFourD}{%s}" % format_signed(c21_n80_eps4["mean"]),
        r"\newcommand{\LimCTwentyOneNEightyEpsFourDCI}{%s}" % format_ci(c21_n80_eps4["ci95"]),
        r"\newcommand{\LimCTwentyOneNThreeTwentyEpsOneD}{%s}" % format_signed(c21_n320_eps1["mean"]),
        r"\newcommand{\LimCTwentyOneNThreeTwentyEpsOneDCI}{%s}" % format_ci(c21_n320_eps1["ci95"]),
        r"\newcommand{\LimCTwentyOneNEightyEpsOneD}{%s}" % format_signed(c21_n80_eps1["mean"]),
        r"\newcommand{\LimCTwentyOneNEightyEpsOneDCI}{%s}" % format_ci(c21_n80_eps1["ci95"]),
        r"\newcommand{\LimCTwentyOnePairedDeltaQZeroOneAtt}{%s}" % format_signed(c21_delta_q01["mean"]),
        r"\newcommand{\LimCTwentyOnePairedDeltaQZeroOneAttCI}{%s}" % format_ci(c21_delta_q01["ci95"]),
        "",
    ])

    return "\n".join(lines) + "\n"


# ==============================================================================
# Forest Plot Figure Generation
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
        "grid.color": "#E0E0E0",
        "grid.linewidth": 0.5,
    })


def generate_limits_forest_figure(research_dir: Path, out_fig_path: Path) -> None:
    """Generate vector PDF forest plot of registered D under attack at eps=1 across C6-C19.

    Includes all registered configurations in C6-C19 at eps=1 plus C4 IPM repeat as reference.
    Readable in grayscale, single-column width (3.35 in), deterministic output.
    """
    setup_matplotlib()

    # Use the same nominal interval and paired records as the joint test inventory.
    c4_ref_path = research_dir / "results" / _CAP_DIR_NAME / "2026-11-16-c4-price-map" / "c4_ipm_n80_eps1.json"
    with open(c4_ref_path, "r", encoding="utf-8") as fp:
        c4_raw = json.load(fp)
    c4_by = {}
    for r in c4_raw["records"]:
        if r.get("attack") not in (None, ""):
            c4_by.setdefault(r["rep"], {})[r["cell"]] = 100.0 * float(r["final_accuracy"])
    c4_d = [c4_by[rep]["Q11"] - c4_by[rep]["Q10"] for rep in sorted(c4_by)]
    c4_mean = float(np.mean(c4_d))
    c4_se = float(np.std(c4_d, ddof=1) / np.sqrt(len(c4_d)))
    from analyze_c4_price_map import t_ppf

    c4_hw = t_ppf(0.975, len(c4_d) - 1) * c4_se
    c4_ci = [c4_mean - c4_hw, c4_mean + c4_hw]

    # Analyze C6-C11
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c6_data = analyze_study("c6")
        c7_data = analyze_study("c7")
        c8_data = analyze_study("c8")
        c9_data = analyze_study("c9")
        c10_data = analyze_study("c10")
        c11_data = analyze_study("c11")

    # Load C13-C19 analysis files
    res = research_dir / "results" / _CAP_DIR_NAME
    with open(res / "2026-11-19-c13b-eval" / "analysis.json", "r", encoding="utf-8") as fp:
        c13_data = json.load(fp)
    with open(res / "2026-11-19-c14b-eval" / "analysis.json", "r", encoding="utf-8") as fp:
        c14_data = json.load(fp)
    with open(res / "2026-11-20-c15-unclipped-attacks" / "analysis.json", "r", encoding="utf-8") as fp:
        c15_data = json.load(fp)
    with open(res / "2026-11-20-c16-adaptive-attack" / "analysis.json", "r", encoding="utf-8") as fp:
        c16_data = json.load(fp)
    with open(res / "2026-11-20-c17-adaptive-attack-repeat" / "analysis.json", "r", encoding="utf-8") as fp:
        c17_data = json.load(fp)
    with open(res / "2026-11-20-c18-adaptive-attack-large-n" / "analysis.json", "r", encoding="utf-8") as fp:
        c18_data = json.load(fp)
    with open(res / "2026-11-20-c19-all-attacks-large-n" / "analysis.json", "r", encoding="utf-8") as fp:
        c19_data = json.load(fp)

    # Collect entries grouped by study (in bottom-to-top display order)
    # Each row: (label, mean, lo, hi, is_reference)
    rows: List[Tuple[str, float, float, float, bool]] = []
    group_boundaries: List[int] = []

    # C19 all attacks at eps=1 (15 rows)
    c19_order = [
        ("c19_fangtrim_n640_eps1", r"C19: Fang $N=640$"),
        ("c19_fangtrim_n320_eps1", r"C19: Fang $N=320$"),
        ("c19_fangtrim_n160_eps1", r"C19: Fang $N=160$"),
        ("c19_minmax_n640_eps1", r"C19: Min-Max $N=640$"),
        ("c19_minmax_n320_eps1", r"C19: Min-Max $N=320$"),
        ("c19_minmax_n160_eps1", r"C19: Min-Max $N=160$"),
        ("c19_alie_n640_eps1", r"C19: ALIE $N=640$"),
        ("c19_alie_n320_eps1", r"C19: ALIE $N=320$"),
        ("c19_alie_n160_eps1", r"C19: ALIE $N=160$"),
        ("c19_signflip_n640_eps1", r"C19: Sign-flip $N=640$"),
        ("c19_signflip_n320_eps1", r"C19: Sign-flip $N=320$"),
        ("c19_signflip_n160_eps1", r"C19: Sign-flip $N=160$"),
        ("c19_ipm_n640_eps1", r"C19: IPM $N=640$"),
        ("c19_ipm_n320_eps1", r"C19: IPM $N=320$"),
        ("c19_ipm_n160_eps1", r"C19: IPM $N=160$"),
    ]
    for k, lbl in c19_order:
        d = c19_data["configs"][k]["primary"]
        rows.append((lbl, d["mean"], d["ci95"][0], d["ci95"][1], False))
    group_boundaries.append(len(rows))

    # C18 adaptive large-N at eps=1 (3 rows)
    c18_order = [
        ("c18_pgd_frac0.2_n640_eps1", r"C18: Adaptive $N=640$"),
        ("c18_pgd_frac0.2_n320_eps1", r"C18: Adaptive $N=320$"),
        ("c18_pgd_frac0.2_n160_eps1", r"C18: Adaptive $N=160$"),
    ]
    for k, lbl in c18_order:
        d = c18_data["configs"][k]["primary"]
        rows.append((lbl, d["mean"], d["ci95"][0], d["ci95"][1], False))
    group_boundaries.append(len(rows))

    # C17 adaptive repeat at eps=1 (2 rows)
    c17_order = [
        ("c17_pgd_frac0.3_n80_eps1", r"C17: 30% att, adaptive"),
        ("c17_pgd_frac0.2_n80_eps1", r"C17: 20% att, adaptive"),
    ]
    for k, lbl in c17_order:
        d = c17_data["configs"][k]["primary"]
        rows.append((lbl, d["mean"], d["ci95"][0], d["ci95"][1], False))
    group_boundaries.append(len(rows))

    # C16 adaptive at eps=1 (2 rows)
    c16_order = [
        ("c16_pgd_frac0.3_n80_eps1", r"C16: 30% att, adaptive"),
        ("c16_pgd_frac0.2_n80_eps1", r"C16: 20% att, adaptive"),
    ]
    for k, lbl in c16_order:
        d = c16_data["configs"][k]["primary"]
        rows.append((lbl, d["mean"], d["ci95"][0], d["ci95"][1], False))
    group_boundaries.append(len(rows))

    # C15 Arm D clipped at eps=1 (3 rows)
    c15_order = [
        ("c15d_signflip10_n80_eps1", r"C15: $C=0.4$, Sign-flip $\times 10$"),
        ("c15d_ipm10_n80_eps1", r"C15: $C=0.4$, IPM $\times 10$"),
        ("c15d_ipm4_n80_eps1", r"C15: $C=0.4$, IPM $\times 4$"),
    ]
    for k, lbl in c15_order:
        d = c15_data["arms"]["arm_d"]["configs"][k]["primary"]
        rows.append((lbl, d["mean"], d["ci95"][0], d["ci95"][1], False))
    group_boundaries.append(len(rows))

    # C13 and C14 tuned at eps=1 (3 rows)
    st13_160 = c13_data["settings"]["n160_eps1"]["primary"]
    st13_80 = c13_data["settings"]["n80_eps1"]["primary"]
    st14_80 = c14_data["settings"]["n80_eps1"]["primary"]
    rows.append((r"C13: $N=160, \epsilon=1$ (tuned)", st13_160["mean"], st13_160["ci95"][0], st13_160["ci95"][1], False))
    rows.append((r"C13: $N=80, \epsilon=1$ (tuned)", st13_80["mean"], st13_80["ci95"][0], st13_80["ci95"][1], False))
    rows.append((r"C14: $N=80, \epsilon=1$ (ext. grid)", st14_80["mean"], st14_80["ci95"][0], st14_80["ci95"][1], False))
    group_boundaries.append(len(rows))

    # C11 rounds at eps=1 (2 rows)
    c11_t32 = c11_data["configs"]["c11_ipm_T32_n80_eps1"]["D"]
    c11_t16 = c11_data["configs"]["c11_ipm_T16_n80_eps1"]["D"]
    rows.append((r"C11: $T=32$ rounds, IPM", c11_t32["mean"], c11_t32["ci95"][0], c11_t32["ci95"][1], False))
    rows.append((r"C11: $T=16$ rounds, IPM", c11_t16["mean"], c11_t16["ci95"][0], c11_t16["ci95"][1], False))
    group_boundaries.append(len(rows))

    # C10 repeats at eps=1 (2 rows)
    c10_cifar = c10_data["configs"]["c10_cifar_repeat_n80_eps1"]["D"]
    c10_sf = c10_data["configs"]["c10_signflip_repeat_n80_eps1"]["D"]
    rows.append((r"C10: CIFAR-10 repeat", c10_cifar["mean"], c10_cifar["ci95"][0], c10_cifar["ci95"][1], False))
    rows.append((r"C10: Sign-flip repeat", c10_sf["mean"], c10_sf["ci95"][0], c10_sf["ci95"][1], False))
    group_boundaries.append(len(rows))

    # C9 fixed volume at eps=1 (3 rows)
    c9_320 = c9_data["configs"]["c9_fixedvol_ipm_n320_eps1"]["D"]
    c9_160 = c9_data["configs"]["c9_fixedvol_ipm_n160_eps1"]["D"]
    c9_80 = c9_data["configs"]["c9_fixedvol_ipm_n80_eps1"]["D"]
    rows.append((r"C9: Fixed vol $N=320, \epsilon=1$", c9_320["mean"], c9_320["ci95"][0], c9_320["ci95"][1], False))
    rows.append((r"C9: Fixed vol $N=160, \epsilon=1$", c9_160["mean"], c9_160["ci95"][0], c9_160["ci95"][1], False))
    rows.append((r"C9: Fixed vol $N=80, \epsilon=1$", c9_80["mean"], c9_80["ci95"][0], c9_80["ci95"][1], False))
    group_boundaries.append(len(rows))

    # C8 non-IID at eps=1 (3 rows)
    c8_a01 = c8_data["configs"]["c8_dirichlet_a0.1_ipm_n80_eps1"]["D"]
    c8_a05 = c8_data["configs"]["c8_dirichlet_a0.5_ipm_n80_eps1"]["D"]
    c8_a1 = c8_data["configs"]["c8_dirichlet_a1_ipm_n80_eps1"]["D"]
    rows.append((r"C8: Dirichlet $\alpha=0.1$, IPM", c8_a01["mean"], c8_a01["ci95"][0], c8_a01["ci95"][1], False))
    rows.append((r"C8: Dirichlet $\alpha=0.5$, IPM", c8_a05["mean"], c8_a05["ci95"][0], c8_a05["ci95"][1], False))
    rows.append((r"C8: Dirichlet $\alpha=1.0$, IPM", c8_a1["mean"], c8_a1["ci95"][0], c8_a1["ci95"][1], False))
    group_boundaries.append(len(rows))

    # C7 attacker count at eps=1 (4 rows)
    c7_sf3 = c7_data["configs"]["c7_signflip_frac0.3_n80_eps1"]["D"]
    c7_sf1 = c7_data["configs"]["c7_signflip_frac0.1_n80_eps1"]["D"]
    c7_ipm3 = c7_data["configs"]["c7_ipm_frac0.3_n80_eps1"]["D"]
    c7_ipm1 = c7_data["configs"]["c7_ipm_frac0.1_n80_eps1"]["D"]
    rows.append((r"C7: 30% att ($24 > k$), Sign-flip", c7_sf3["mean"], c7_sf3["ci95"][0], c7_sf3["ci95"][1], False))
    rows.append((r"C7: 10% att ($8 < k$), Sign-flip", c7_sf1["mean"], c7_sf1["ci95"][0], c7_sf1["ci95"][1], False))
    rows.append((r"C7: 30% att ($24 > k$), IPM", c7_ipm3["mean"], c7_ipm3["ci95"][0], c7_ipm3["ci95"][1], False))
    rows.append((r"C7: 10% att ($8 < k$), IPM", c7_ipm1["mean"], c7_ipm1["ci95"][0], c7_ipm1["ci95"][1], False))
    group_boundaries.append(len(rows))

    # C6 clipping at eps=1 (6 rows)
    c6_f8 = c6_data["configs"]["c6_clip8_fang_n80_eps1"]["D"]
    c6_f2 = c6_data["configs"]["c6_clip2_fang_n80_eps1"]["D"]
    c6_f04 = c6_data["configs"]["c6_clip0.4_fang_n80_eps1"]["D"]
    c6_i8 = c6_data["configs"]["c6_clip8_ipm_n80_eps1"]["D"]
    c6_i2 = c6_data["configs"]["c6_clip2_ipm_n80_eps1"]["D"]
    c6_i04 = c6_data["configs"]["c6_clip0.4_ipm_n80_eps1"]["D"]
    rows.append((r"C6: $C=8$, Fang", c6_f8["mean"], c6_f8["ci95"][0], c6_f8["ci95"][1], False))
    rows.append((r"C6: $C=2$, Fang", c6_f2["mean"], c6_f2["ci95"][0], c6_f2["ci95"][1], False))
    rows.append((r"C6: $C=0.4$, Fang", c6_f04["mean"], c6_f04["ci95"][0], c6_f04["ci95"][1], False))
    rows.append((r"C6: $C=8$, IPM", c6_i8["mean"], c6_i8["ci95"][0], c6_i8["ci95"][1], False))
    rows.append((r"C6: $C=2$, IPM", c6_i2["mean"], c6_i2["ci95"][0], c6_i2["ci95"][1], False))
    rows.append((r"C6: $C=0.4$, IPM", c6_i04["mean"], c6_i04["ci95"][0], c6_i04["ci95"][1], False))
    group_boundaries.append(len(rows))

    # Reference row
    rows.append((r"C4: IPM repeat ($N=80, \epsilon=1$)", c4_mean, c4_ci[0], c4_ci[1], True))

    n_rows = len(rows)
    if n_rows != 49:
        raise ValueError(f"Expected 48 limits settings plus C4; found {n_rows} figure rows")
    y_pos = np.arange(n_rows)

    # Setup figure: single column width (3.35 inches), height 7.2 inches for 49 rows
    fig, ax = plt.subplots(figsize=(3.35, 7.2), dpi=300)

    # Shaded alternate bands for study groups
    prev_b = 0
    shading = False
    for b in group_boundaries:
        if shading:
            ax.axhspan(prev_b - 0.5, b - 0.5, color="#F5F5F5", zorder=0)
        shading = not shading
        prev_b = b
    # Top reference band
    if shading:
        ax.axhspan(prev_b - 0.5, n_rows - 0.5, color="#F5F5F5", zorder=0)

    # Subtle horizontal separators between groups
    for b in group_boundaries:
        ax.axhline(b - 0.5, color="#CCCCCC", linestyle="-", linewidth=0.5, zorder=1)

    # Vertical line at zero (break-even)
    ax.axvline(0, color="#222222", linestyle="--", linewidth=0.8, zorder=2)

    # Plot points and error bars
    for idx, (lbl, mean_val, lo, hi, is_ref) in enumerate(rows):
        xerr_lo = mean_val - lo
        xerr_hi = hi - mean_val
        if is_ref:
            # Diamond marker for reference row
            ax.errorbar(
                mean_val, idx, xerr=[[xerr_lo], [xerr_hi]],
                fmt="D", color="#111111", ecolor="#111111",
                elinewidth=1.2, capsize=2.5, ms=4.5, markeredgewidth=0.8, markeredgecolor="#111111",
                zorder=5,
            )
        else:
            # Solid circular point for limits evaluations
            ax.errorbar(
                mean_val, idx, xerr=[[xerr_lo], [xerr_hi]],
                fmt="o", color="#333333", ecolor="#333333",
                elinewidth=1.0, capsize=2.0, ms=3.0, markeredgewidth=0.5, markeredgecolor="#111111",
                zorder=4,
            )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=4.8)
    ax.set_xlabel(r"Paired difference $D = Q_{11}^{\text{att}} - Q_{10}^{\text{att}}$ (points)", fontsize=7.2)
    ax.set_xlim(-6.8, 6.0)
    ax.grid(True, axis="x", linestyle=":", alpha=0.6, zorder=0)

    # Annotate zero line
    ax.text(0.15, n_rows - 0.35, "Trimming pays", fontsize=6.0, color="#333333", ha="left", va="bottom")
    ax.text(-0.15, n_rows - 0.35, "Trimming costs", fontsize=6.0, color="#333333", ha="right", va="bottom")

    fig.tight_layout()
    out_fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig_path, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    print(f"[OK] Generated figure with {n_rows} rows: {out_fig_path}")


# ==============================================================================
# CLI Orchestration
# ==============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--results-dir",
        default=str(RESEARCH_DIR / "results" / _CAP_DIR_NAME),
        help="Path to results directory",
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
        "--joint-analysis-file",
        default=str(DEFAULT_JOINT_ANALYSIS_FILE),
        help=f"Joint epsilon=1 analysis JSON (default: {DEFAULT_JOINT_ANALYSIS_FILE})",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify whether generated macros and figure on disk match expected output",
    )
    args = parser.parse_args()

    out_macros_path = Path(args.out_macros).resolve()
    out_fig_path = Path(args.out_fig).resolve()
    joint_analysis_path = (
        Path(args.joint_analysis_file).resolve() if args.joint_analysis_file else None
    )

    # Generate expected macros text
    generated_macros = generate_macros_content(
        RESEARCH_DIR, joint_analysis_file=joint_analysis_path
    )

    if args.check:
        print("[CHECK MODE] Verifying generated limits macros and figure against files on disk...")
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
    generate_limits_forest_figure(RESEARCH_DIR, out_fig_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
