#!/usr/bin/env python3
"""Pre-registered joint re-analysis of all 55 historical epsilon = 1 tests.

Registration: notes/capstone/2026-11-21-joint-eps1-preregistration.md.

Replaces the paper's omnibus vote-counting tally ("2 of 55 tests pay") with a
statistically valid joint multiple-testing correction and hierarchical random-effects
meta-analysis across all 55 historical tests evaluated at target privacy epsilon = 1.0.

Core analyses:
  1. Recompute D = Q11_att - Q10_att paired t-statistic and two-sided p-value
     directly from raw records for each of the 55 tests (using pure Python Student-t CDF
     via the regularised incomplete beta; no scipy).
  2. Joint Holm-Bonferroni correction across all 55 tests (FWER <= 0.05).
  3. Joint Benjamini-Hochberg correction across all 55 tests (FDR <= 0.05).
  4. Registered sensitivity analysis: pool repeated configurations with different seeds
     by inverse variance before Holm and BH adjustments, stating the merged tests.
  5. DerSimonian-Laird random-effects meta-analysis pooled D, 95% CI, Cochran's Q,
     tau^2, and I^2 separately for standard attacks (48 tests) and adaptive attack (7 tests).

Predictions (stated before any computation on real records):
  (1) Under joint Holm across 55, C18 N = 320 still resolves as paying.
  (2) Under joint Holm across 55, C18 N = 160 does not resolve as paying.
  (3) The pooled standard-attack D is below 0 with 95% CI excluding 0.
  (4) No directional prediction for the pooled adaptive-attack D.

Decision text to register:
  The paper's "2 of 55" tally is replaced by the joint-Holm count.

Usage:
  python3.12 benchmarks/analyze_joint_eps1.py --out results/capstone/joint_eps1_analysis.json
  python3.12 benchmarks/analyze_joint_eps1.py --verify-t
"""
from __future__ import annotations
import sys
from pathlib import Path
_BUNDLE_FW = Path(__file__).resolve().parent.parent / 'framework' / 'src'
if _BUNDLE_FW.exists() and str(_BUNDLE_FW) not in sys.path:
    sys.path.insert(0, str(_BUNDLE_FW))


import argparse
import json
import math
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
RESEARCH_DIR = HERE.parent
sys.path.insert(0, str(HERE))
# Canonical test specifications are explicitly defined in get_registered_eps1_test_specs()
# and synchronized with the 55 tests selected across studies C1, C4-C11, C13-C19
# in paper/generate_limits_macros.py (LaTeX macro definitions \AllEpsOneTotalTests / \LimEpsOneTotalSettings).


# ==============================================================================
# Student-t Distribution via Regularised Incomplete Beta (No SciPy)
# ==============================================================================

def betacf(a: float, b: float, x: float, max_iter: int = 500, eps: float = 1e-15) -> float:
    """Continued fraction for incomplete beta function via modified Lentz method."""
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


def ibeta(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * betacf(a, b, x) / a
    else:
        return 1.0 - front * betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: int | float) -> float:
    """Cumulative distribution function of Student-t distribution with df degrees of freedom."""
    if t == 0.0:
        return 0.5
    df_f = float(df)
    x = df_f / (df_f + t * t)
    prob = 0.5 * ibeta(0.5 * df_f, 0.5, x)
    return 1.0 - prob if t > 0 else prob


def t_ppf(p: float, df: int | float) -> float:
    """Percent point function (quantile / inverse CDF) of Student-t distribution via bisection."""
    if p <= 0.0 or p >= 1.0:
        raise ValueError(f"p must be strictly in (0, 1), got {p}")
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


def t_pvalue(t_stat: float, df: int | float) -> float:
    """Two-sided p-value for Student-t statistic against zero."""
    if df <= 0:
        return 1.0
    cdf_val = t_cdf(abs(t_stat), df)
    return max(0.0, min(1.0, 2.0 * (1.0 - cdf_val)))


def verify_student_t_implementation() -> Dict[str, Any]:
    """Verify Student-t quantiles and CDF against known mathematical and reference table values."""
    # Critical two-sided 95% values: t_{0.975, df}
    reference_checks = [
        (19, 2.093024),
        (39, 2.022691),
        (79, 1.990450),
        (477, 1.964940),
    ]
    results = []
    all_pass = True
    for df, expected in reference_checks:
        computed = t_ppf(0.975, df)
        diff = abs(computed - expected)
        passed = diff <= 1.5e-5
        if not passed:
            all_pass = False
        results.append({
            "df": df,
            "expected_t0975": expected,
            "computed_t0975": computed,
            "diff": diff,
            "passed": passed,
        })

    # Exact mathematical values
    # For df=1 (Cauchy distribution): CDF(1.0) = 0.5 + arctan(1)/pi = 0.75
    cauchy_cdf = t_cdf(1.0, 1)
    cauchy_pass = abs(cauchy_cdf - 0.75) < 1e-7
    if not cauchy_pass:
        all_pass = False

    # Symmetry check
    sym_pass = abs(t_cdf(1.5, 10) + t_cdf(-1.5, 10) - 1.0) < 1e-10
    if not sym_pass:
        all_pass = False

    return {
        "all_pass": all_pass,
        "reference_checks": results,
        "cauchy_exact_passed": cauchy_pass,
        "symmetry_passed": sym_pass,
    }


# ==============================================================================
# Record Reading and Strict Paired Difference Recomputation
# ==============================================================================

def validate_and_extract_paired_diffs(
    records: List[Dict[str, Any]],
    expected_reps: Optional[int] = None,
    test_id: str = "",
) -> List[float]:
    """Strictly validate records and extract per-replicate D = Q11_att - Q10_att.

    Validation rules:
      1. records must be a non-empty list of dicts.
      2. No duplicate rows: (rep, cell, is_attacked) must be unique.
      3. For each record, rep must be a non-negative integer.
      4. final_accuracy must be numeric, finite, and in [0.0, 1.0].
      5. Complete pairs: for each rep with attack, both Q10 and Q11 must exist.
      6. Non-empty matching seed dicts: attacked records must contain a non-empty dict
         of seeds, and for each rep, Q10 and Q11 seed dicts must be identical.
      7. Exact registered rep range: if expected_reps is given, the replicate indices
         must match range(expected_reps) exactly (i.e. [0, 1, ..., expected_reps - 1]).
      8. Invariant to row ordering: sorted by rep deterministically.
    """
    if not isinstance(records, list) or len(records) == 0:
        raise ValueError(f"Malformed records for {test_id}: must be a non-empty list of dicts")

    seen_keys: set = set()
    by_rep: Dict[int, Dict[str, Tuple[float, Dict[str, Any]]]] = {}

    for idx, r in enumerate(records):
        if not isinstance(r, dict):
            raise ValueError(f"Record {idx} in {test_id} is not an object: {r}")
        rep = r.get("rep")
        if rep is None or not isinstance(rep, int) or rep < 0:
            raise ValueError(f"Record {idx} in {test_id} has invalid rep: {rep}")
        cell = r.get("cell")
        if cell not in ("Q00", "Q01", "Q10", "Q11"):
            raise ValueError(f"Record {idx} in {test_id} has invalid cell: {cell}")

        is_attacked = (r.get("attack") is not None and r.get("attack") != "")
        key = (rep, cell, is_attacked)
        if key in seen_keys:
            raise ValueError(f"Duplicate record detected for key {key} in {test_id}")
        seen_keys.add(key)

        acc = r.get("final_accuracy")
        if acc is None or not isinstance(acc, (int, float)) or not math.isfinite(acc) or acc < 0.0 or acc > 1.0:
            raise ValueError(f"Invalid final_accuracy {acc} at {key} in {test_id}")

        if is_attacked:
            seeds = r.get("seeds") or r.get("seed")
            if seeds is None or not isinstance(seeds, dict) or len(seeds) == 0:
                raise ValueError(f"Missing or empty seeds dict in record {idx} for {key} in {test_id}: {seeds}")
            by_rep.setdefault(rep, {})[cell] = (float(acc), seeds)

    if expected_reps is not None:
        reps_found = sorted(by_rep.keys())
        expected_range = list(range(expected_reps))
        if len(reps_found) != expected_reps:
            raise ValueError(f"Incomplete seeds in {test_id}: found {len(reps_found)} paired seeds, expected {expected_reps}")
        if reps_found != expected_range:
            raise ValueError(f"Replicate indices for {test_id} do not match exact registered range 0..{expected_reps - 1}: found {reps_found}")

    diffs: List[float] = []
    for rep in sorted(by_rep.keys()):
        cells = by_rep[rep]
        has_q10 = "Q10" in cells
        has_q11 = "Q11" in cells
        if has_q10 != has_q11:
            raise ValueError(f"Mismatched pair for rep {rep} in {test_id}: has Q10={has_q10}, Q11={has_q11}")
        if has_q10 and has_q11:
            acc10, seeds10 = cells["Q10"]
            acc11, seeds11 = cells["Q11"]
            if seeds10 != seeds11:
                raise ValueError(f"Mismatched seeds for rep {rep} in {test_id}: Q10 seeds {seeds10} != Q11 seeds {seeds11}")
            diffs.append(100.0 * (acc11 - acc10))

    return diffs


def extract_paired_diffs_from_records(
    records: List[Dict[str, Any]],
    expected_reps: Optional[int] = None,
    test_id: str = "",
) -> List[float]:
    """Compatibility wrapper delegating to validate_and_extract_paired_diffs."""
    return validate_and_extract_paired_diffs(records, expected_reps=expected_reps, test_id=test_id)


def compute_paired_stats(diffs: List[float]) -> Dict[str, Any]:
    """Compute mean, SD, SE, df, paired t-stat, two-sided 95% Student-t CI, and two-sided p-value."""
    n = len(diffs)
    if n == 0:
        return {
            "mean": 0.0, "sd": 0.0, "se": 0.0, "n": 0, "df": 0,
            "t_stat": 0.0, "ci95": [0.0, 0.0], "p_val": 1.0,
        }
    mean = statistics.fmean(diffs)
    if n == 1:
        return {
            "mean": mean, "sd": 0.0, "se": 0.0, "n": 1, "df": 0,
            "t_stat": 0.0, "ci95": [mean, mean], "p_val": 1.0,
        }
    sd = statistics.stdev(diffs)
    se = sd / math.sqrt(n)
    df = n - 1
    t_crit = t_ppf(0.975, df)
    ci95 = [mean - t_crit * se, mean + t_crit * se]
    t_stat = mean / se if se > 0 else 0.0
    p_val = t_pvalue(t_stat, df)
    return {
        "mean": mean,
        "sd": sd,
        "se": se,
        "n": n,
        "df": df,
        "t_stat": t_stat,
        "ci95": ci95,
        "p_val": p_val,
    }


# ==============================================================================
# Multiple-Testing Corrections: Holm and Benjamini-Hochberg
# ==============================================================================

def holm_adjust_pvalues(p_values: List[float]) -> List[float]:
    """Compute Holm-Bonferroni step-down adjusted p-values with monotonicity enforcement."""
    m = len(p_values)
    if m == 0:
        return []
    sorted_indices = sorted(range(m), key=lambda idx: p_values[idx])
    raw_adjusted: List[float] = [0.0] * m
    for rank, idx in enumerate(sorted_indices):
        multiplier = m - rank
        raw_adjusted[idx] = min(1.0, p_values[idx] * multiplier)

    # Monotonicity enforcement from lowest to highest p-value
    running_max = 0.0
    adjusted: List[float] = [0.0] * m
    for idx in sorted_indices:
        running_max = max(running_max, raw_adjusted[idx])
        adjusted[idx] = min(1.0, running_max)
    return adjusted


def benjamini_hochberg_adjust_pvalues(p_values: List[float]) -> List[float]:
    """Compute Benjamini-Hochberg FDR-adjusted p-values (q-values) with monotonicity enforcement."""
    m = len(p_values)
    if m == 0:
        return []
    sorted_indices = sorted(range(m), key=lambda idx: p_values[idx])
    raw_q: List[float] = [0.0] * m
    for rank, idx in enumerate(sorted_indices):
        k = rank + 1
        raw_q[idx] = min(1.0, p_values[idx] * (m / k))

    # Monotonicity enforcement from highest rank down to 1
    running_min = 1.0
    adjusted_q: List[float] = [0.0] * m
    for idx in reversed(sorted_indices):
        running_min = min(running_min, raw_q[idx])
        adjusted_q[idx] = running_min
    return adjusted_q


def classify_outcome(mean_val: float, adj_p: float, alpha: float = 0.05) -> str:
    """Classify test into 'trimming pays', 'trimming costs', or 'unresolved'."""
    if adj_p < alpha:
        return "trimming pays" if mean_val > 0 else "trimming costs"
    return "unresolved"


# ==============================================================================
# Historical 55 Tests Specification (Coupled to Canonical Macros)
# ==============================================================================

@dataclass
class TestSpec:
    test_id: str
    study: str
    config_name: str
    attack_category: str  # "standard" or "adaptive"
    attack_name: str
    cohort_size: int
    relative_path: str
    expected_reps: int = 40
    repeat_key: Optional[str] = None  # Non-None if repeats a configuration


def get_registered_eps1_test_specs() -> List[TestSpec]:
    """Return canonical specifications for all 55 historical tests evaluated at epsilon = 1.0.

    Coupled to paper/generate_limits_macros.py counting:
      C1 (1), C4 (3), C5 (3), C6 (6), C7 (4), C8 (3), C9 (3), C10 (2),
      C11 (2), C13 (2), C14 (1), C15 arm D (3), C16 (2), C17 (2), C18 (3), C19 (15) = 55 total.
    """
    specs: List[TestSpec] = []

    # C1: Initial registered benchmark (1)
    # Excluded from pooling with C4/C6/C15d: legacy harness, older seed schema (20 reps),
    # omitted attack_scale metadata field, and unhashed features path.
    specs.append(TestSpec(
        test_id="c1_main_n80_eps1",
        study="c1",
        config_name="main_n80_eps1",
        attack_category="standard",
        attack_name="ipm",
        cohort_size=80,
        relative_path="results/capstone/2026-10-05-final/main_n80_eps1.json",
        expected_reps=20,
        repeat_key=None,
    ))

    # C4: Price map at epsilon = 1 (3)
    for n in (80, 160, 320):
        if n == 80:
            rep_k = "ipm_kermany_n80_clip0.4_eps1"
        elif n == 160:
            rep_k = "ipm_kermany_n160_clip0.4_eps1"
        else:
            rep_k = "ipm_kermany_n320_clip0.4_eps1"
        specs.append(TestSpec(
            test_id=f"c4_ipm_n{n}_eps1",
            study="c4",
            config_name=f"c4_ipm_n{n}_eps1",
            attack_category="standard",
            attack_name="ipm",
            cohort_size=n,
            relative_path=f"results/capstone/2026-11-16-c4-price-map/c4_ipm_n{n}_eps1.json",
            expected_reps=40,
            repeat_key=rep_k,
        ))

    # C5: Standard attack suite at epsilon = 1 (3)
    c5_attacks = [
        ("c5_alie_n80_eps1", "alie", None),
        ("c5_minmax_n80_eps1", "minmax", None),
        ("c5_fangtrim_n80_eps1", "fang", "fang_kermany_n80_clip0.4_eps1"),
    ]
    for cfg, att, rep_k in c5_attacks:
        specs.append(TestSpec(
            test_id=cfg,
            study="c5",
            config_name=cfg,
            attack_category="standard",
            attack_name=att,
            cohort_size=80,
            relative_path=f"results/capstone/2026-11-16-c5-attacks/{cfg}.json",
            expected_reps=40,
            repeat_key=rep_k,
        ))

    # C6: Looser server clipping sweep (6)
    c6_cfgs = [
        ("c6_clip0.4_fang_n80_eps1", "fang", "fang_kermany_n80_clip0.4_eps1"),
        ("c6_clip0.4_ipm_n80_eps1", "ipm", "ipm_kermany_n80_clip0.4_eps1"),
        ("c6_clip2_fang_n80_eps1", "fang", None),
        ("c6_clip2_ipm_n80_eps1", "ipm", None),
        ("c6_clip8_fang_n80_eps1", "fang", None),
        ("c6_clip8_ipm_n80_eps1", "ipm", None),
    ]
    for cfg, att, rep_k in c6_cfgs:
        specs.append(TestSpec(
            test_id=cfg,
            study="c6",
            config_name=cfg,
            attack_category="standard",
            attack_name=att,
            cohort_size=80,
            relative_path=f"results/capstone/2026-11-18-c6-clip-sweep/{cfg}.json",
            expected_reps=40,
            repeat_key=rep_k,
        ))

    # C7: Attacker count different from trim count (4)
    c7_cfgs = [
        ("c7_ipm_frac0.1_n80_eps1", "ipm"),
        ("c7_ipm_frac0.3_n80_eps1", "ipm"),
        ("c7_signflip_frac0.1_n80_eps1", "signflip"),
        ("c7_signflip_frac0.3_n80_eps1", "signflip"),
    ]
    for cfg, att in c7_cfgs:
        specs.append(TestSpec(
            test_id=cfg,
            study="c7",
            config_name=cfg,
            attack_category="standard",
            attack_name=att,
            cohort_size=80,
            relative_path=f"results/capstone/2026-11-18-c7-attacker-count/{cfg}.json",
            expected_reps=40,
            repeat_key=None,
        ))

    # C8: Dirichlet non-IID partition (3)
    c8_cfgs = ["c8_dirichlet_a0.1_ipm_n80_eps1", "c8_dirichlet_a0.5_ipm_n80_eps1", "c8_dirichlet_a1_ipm_n80_eps1"]
    for cfg in c8_cfgs:
        specs.append(TestSpec(
            test_id=cfg,
            study="c8",
            config_name=cfg,
            attack_category="standard",
            attack_name="ipm",
            cohort_size=80,
            relative_path=f"results/capstone/2026-11-18-c8-noniid/{cfg}.json",
            expected_reps=40,
            repeat_key=None,
        ))

    # C9: Fixed-volume per-client features (3)
    for n in (80, 160, 320):
        specs.append(TestSpec(
            test_id=f"c9_fixedvol_ipm_n{n}_eps1",
            study="c9",
            config_name=f"c9_fixedvol_ipm_n{n}_eps1",
            attack_category="standard",
            attack_name="ipm",
            cohort_size=n,
            relative_path=f"results/capstone/2026-11-18-c9-fixed-volume/c9_fixedvol_ipm_n{n}_eps1.json",
            expected_reps=40,
            repeat_key=None,
        ))

    # C10: Registered repeats of sign-flip and CIFAR-10 (2)
    # Repeats exploratory C3 runs which are unregistered and outside the 55 canonical tests.
    specs.append(TestSpec(
        test_id="c10_signflip_repeat_n80_eps1",
        study="c10",
        config_name="c10_signflip_repeat_n80_eps1",
        attack_category="standard",
        attack_name="signflip",
        cohort_size=80,
        relative_path="results/capstone/2026-11-18-c10-repeats/c10_signflip_repeat_n80_eps1.json",
        expected_reps=40,
        repeat_key=None,
    ))
    specs.append(TestSpec(
        test_id="c10_cifar_repeat_n80_eps1",
        study="c10",
        config_name="c10_cifar_repeat_n80_eps1",
        attack_category="standard",
        attack_name="ipm",
        cohort_size=80,
        relative_path="results/capstone/2026-11-18-c10-repeats-cifar/c10_cifar_repeat_n80_eps1.json",
        expected_reps=40,
        repeat_key=None,
    ))

    # C11: Communication horizon rounds T in {16, 32} (2)
    for t in (16, 32):
        specs.append(TestSpec(
            test_id=f"c11_ipm_T{t}_n80_eps1",
            study="c11",
            config_name=f"c11_ipm_T{t}_n80_eps1",
            attack_category="standard",
            attack_name="ipm",
            cohort_size=80,
            relative_path=f"results/capstone/2026-11-18-c11-rounds/c11_ipm_T{t}_n80_eps1.json",
            expected_reps=40,
            repeat_key=None,
        ))

    # C13: Tuned parameters Phase B evaluations (2)
    specs.append(TestSpec(
        test_id="c13_n80_eps1",
        study="c13",
        config_name="c13b_n80_eps1_C0p8_lr0p125",
        attack_category="standard",
        attack_name="ipm",
        cohort_size=80,
        relative_path="results/capstone/2026-11-19-c13b-eval/n80_eps1/c13b_n80_eps1_C0p8_lr0p125.json",
        expected_reps=40,
        repeat_key="tuned_ipm_kermany_n80_clip0.8_eps1",
    ))
    specs.append(TestSpec(
        test_id="c13_n160_eps1",
        study="c13",
        config_name="c13b_n160_eps1_C0p8_lr0p125",
        attack_category="standard",
        attack_name="ipm",
        cohort_size=160,
        relative_path="results/capstone/2026-11-19-c13b-eval/n160_eps1/c13b_n160_eps1_C0p8_lr0p125.json",
        expected_reps=40,
        repeat_key=None,
    ))

    # C14: Extended grid tuning Phase B evaluation (1)
    specs.append(TestSpec(
        test_id="c14_n80_eps1",
        study="c14",
        config_name="c14b_n80_eps1_C0p8_lr0p125",
        attack_category="standard",
        attack_name="ipm",
        cohort_size=80,
        relative_path="results/capstone/2026-11-19-c14b-eval/n80_eps1/c14b_n80_eps1_C0p8_lr0p125.json",
        expected_reps=40,
        repeat_key="tuned_ipm_kermany_n80_clip0.8_eps1",
    ))

    # C15: Unclipped attacks arm D (3)
    c15_cfgs = [
        ("c15d_ipm4_n80_eps1", "ipm", "ipm_kermany_n80_clip0.4_eps1"),
        ("c15d_ipm10_n80_eps1", "ipm", None),
        ("c15d_signflip10_n80_eps1", "signflip", None),
    ]
    for cfg, att, rep_k in c15_cfgs:
        specs.append(TestSpec(
            test_id=cfg,
            study="c15",
            config_name=cfg,
            attack_category="standard",
            attack_name=att,
            cohort_size=80,
            relative_path=f"results/capstone/2026-11-20-c15-unclipped-attacks/arm_d/{cfg}.json",
            expected_reps=40,
            repeat_key=rep_k,
        ))

    # C16: Adaptive attack (2)
    for f in ("0.2", "0.3"):
        specs.append(TestSpec(
            test_id=f"c16_pgd_frac{f}_n80_eps1",
            study="c16",
            config_name=f"c16_pgd_frac{f}_n80_eps1",
            attack_category="adaptive",
            attack_name="owned_pgd",
            cohort_size=80,
            relative_path=f"results/capstone/2026-11-20-c16-adaptive-attack/c16_pgd_frac{f}_n80_eps1/c16_pgd_frac{f}_n80_eps1.json",
            expected_reps=40,
            repeat_key=f"adaptive_pgd_frac{f}_n80_eps1",
        ))

    # C17: Adaptive attack repeat with 80 fresh seeds (2)
    for f in ("0.2", "0.3"):
        specs.append(TestSpec(
            test_id=f"c17_pgd_frac{f}_n80_eps1",
            study="c17",
            config_name=f"c17_pgd_frac{f}_n80_eps1",
            attack_category="adaptive",
            attack_name="owned_pgd",
            cohort_size=80,
            relative_path=f"results/capstone/2026-11-20-c17-adaptive-attack-repeat/c17_pgd_frac{f}_n80_eps1/c17_pgd_frac{f}_n80_eps1.json",
            expected_reps=80,
            repeat_key=f"adaptive_pgd_frac{f}_n80_eps1",
        ))

    # C18: Adaptive attack at larger cohort sizes N in {160, 320, 640} (3)
    for n in (160, 320, 640):
        specs.append(TestSpec(
            test_id=f"c18_pgd_frac0.2_n{n}_eps1",
            study="c18",
            config_name=f"c18_pgd_frac0.2_n{n}_eps1",
            attack_category="adaptive",
            attack_name="owned_pgd",
            cohort_size=n,
            relative_path=f"results/capstone/2026-11-20-c18-adaptive-attack-large-n/c18_pgd_frac0.2_n{n}_eps1/c18_pgd_frac0.2_n{n}_eps1.json",
            expected_reps=80,
            repeat_key=None,
        ))

    # C19: Standard attack portfolio across cohort sizes N in {160, 320, 640} (15)
    for att in ["ipm", "signflip", "alie", "minmax", "fangtrim"]:
        for n in (160, 320, 640):
            rep_k = None
            if att == "ipm" and n == 160:
                rep_k = "ipm_kermany_n160_clip0.4_eps1"
            elif att == "ipm" and n == 320:
                rep_k = "ipm_kermany_n320_clip0.4_eps1"
            specs.append(TestSpec(
                test_id=f"c19_{att}_n{n}_eps1",
                study="c19",
                config_name=f"c19_{att}_n{n}_eps1",
                attack_category="standard",
                attack_name=att,
                cohort_size=n,
                relative_path=f"results/capstone/2026-11-20-c19-all-attacks-large-n/c19_{att}_n{n}_eps1/c19_{att}_n{n}_eps1.json",
                expected_reps=40,
                repeat_key=rep_k,
            ))

    return specs


# ==============================================================================
# Sensitivity Analysis: Inverse-Variance Pooling of Replications
# ==============================================================================

def pool_inverse_variance(estimates: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pool multiple independent estimates of the same parameter by fixed-effect inverse variance."""
    weights = []
    weighted_sum = 0.0
    total_df = 0
    total_n = 0
    for est in estimates:
        se = est["se"]
        if se <= 0:
            raise ValueError(f"Standard error must be strictly positive, got {se}")
        w = 1.0 / (se * se)
        weights.append(w)
        weighted_sum += w * est["mean"]
        total_df += est.get("df", est.get("n", 1) - 1)
        total_n += est.get("n", 0)

    sum_weights = sum(weights)
    pooled_mean = weighted_sum / sum_weights
    pooled_se = math.sqrt(1.0 / sum_weights)
    t_stat = pooled_mean / pooled_se if pooled_se > 0 else 0.0
    df = max(1, total_df)
    p_val = t_pvalue(t_stat, df)
    t_crit = t_ppf(0.975, df)
    ci95 = [pooled_mean - t_crit * pooled_se, pooled_mean + t_crit * pooled_se]

    return {
        "mean": pooled_mean,
        "se": pooled_se,
        "sd": pooled_se * math.sqrt(total_n) if total_n > 0 else 0.0,
        "n": total_n,
        "df": df,
        "t_stat": t_stat,
        "ci95": ci95,
        "p_val": p_val,
        "pooled_k": len(estimates),
    }


def run_sensitivity_merged_analysis(
    individual_results: List[Dict[str, Any]],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Sensitivity analysis: pool repeated configurations before joint Holm and BH corrections."""
    groups: Dict[str, List[Dict[str, Any]]] = {}
    singles: List[Dict[str, Any]] = []

    for item in individual_results:
        rep_key = item.get("repeat_key")
        if rep_key is not None:
            groups.setdefault(rep_key, []).append(item)
        else:
            singles.append(item)

    merged_units: List[Dict[str, Any]] = []
    merged_description: List[Dict[str, Any]] = []

    # Pool each group
    for rep_key, items in sorted(groups.items()):
        if len(items) > 1:
            pooled = pool_inverse_variance([it["stats"] for it in items])
            unit_id = f"pooled_{rep_key}"
            merged_units.append({
                "unit_id": unit_id,
                "is_pooled": True,
                "source_test_ids": [it["test_id"] for it in items],
                "attack_category": items[0]["attack_category"],
                "stats": pooled,
            })
            merged_description.append({
                "repeat_key": rep_key,
                "source_tests": [it["test_id"] for it in items],
                "studies": [it["study"] for it in items],
                "total_seeds": sum(it["stats"]["n"] for it in items),
                "pooled_mean": pooled["mean"],
                "pooled_ci95": pooled["ci95"],
                "pooled_pval": pooled["p_val"],
            })
        else:
            merged_units.append({
                "unit_id": items[0]["test_id"],
                "is_pooled": False,
                "source_test_ids": [items[0]["test_id"]],
                "attack_category": items[0]["attack_category"],
                "stats": items[0]["stats"],
            })

    # Add unrepeated items
    for item in singles:
        merged_units.append({
            "unit_id": item["test_id"],
            "is_pooled": False,
            "source_test_ids": [item["test_id"]],
            "attack_category": item["attack_category"],
            "stats": item["stats"],
        })

    # Joint corrections across the merged set
    p_vals = [u["stats"]["p_val"] for u in merged_units]
    holm_p = holm_adjust_pvalues(p_vals)
    bh_q = benjamini_hochberg_adjust_pvalues(p_vals)

    for u, hp, bq in zip(merged_units, holm_p, bh_q):
        m_val = u["stats"]["mean"]
        u["holm_p"] = hp
        u["holm_label"] = classify_outcome(m_val, hp, alpha)
        u["bh_q"] = bq
        u["bh_label"] = classify_outcome(m_val, bq, alpha)

    def tally(labels: List[str]) -> Dict[str, int]:
        return {
            "pays": sum(1 for x in labels if x == "trimming pays"),
            "costs": sum(1 for x in labels if x == "trimming costs"),
            "unresolved": sum(1 for x in labels if x == "unresolved"),
            "total": len(labels),
        }

    exclusions = [
        {
            "test_id": "c1_main_n80_eps1",
            "study": "c1",
            "candidate_pool_with": [
                "c4_ipm_n80_eps1",
                "c6_clip0.4_ipm_n80_eps1",
                "c15d_ipm4_n80_eps1",
            ],
            "reason": (
                "Excluded from pooling: legacy harness (capstone_matched_study.py), "
                "older seed schema (seed_base 5000, 20 reps), omitted attack_scale "
                "metadata field (records ipm_epsilon: 4.0), and unhashed feature paths."
            ),
        },
        {
            "test_id": "c10_signflip_repeat_n80_eps1",
            "study": "c10",
            "candidate_pool_with": None,
            "reason": (
                "Excluded from pooling: repeats exploratory C3 sign-flip run which is "
                "unregistered and outside the 55 canonical tests."
            ),
        },
        {
            "test_id": "c10_cifar_repeat_n80_eps1",
            "study": "c10",
            "candidate_pool_with": None,
            "reason": (
                "Excluded from pooling: repeats exploratory C3 CIFAR-10 run which is "
                "unregistered and outside the 55 canonical tests."
            ),
        },
    ]

    return {
        "merged_test_count": len(merged_units),
        "merged_groups": merged_description,
        "exclusions": exclusions,
        "holm_tally": tally([u["holm_label"] for u in merged_units]),
        "bh_tally": tally([u["bh_label"] for u in merged_units]),
        "units": merged_units,
    }


# ==============================================================================
# DerSimonian-Laird Random-Effects Meta-Analysis
# ==============================================================================

def normal_cdf(z: float) -> float:
    """Standard normal cumulative distribution function via math.erf."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def dersimonian_laird_meta_analysis(
    effects: List[float],
    se_list: List[float],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """DerSimonian-Laird random-effects meta-analysis computing pooled D, 95% CI, Cochran's Q, tau^2, and I^2."""
    k = len(effects)
    if k == 0:
        return {
            "k": 0, "mu_re": 0.0, "se_re": 0.0, "ci95": [0.0, 0.0],
            "p_val": 1.0, "Q": 0.0, "df_Q": 0, "I2": 0.0, "tau2": 0.0,
        }
    if k == 1:
        y, s = effects[0], se_list[0]
        z_crit = 1.959963984540054
        return {
            "k": 1, "mu_re": y, "se_re": s, "ci95": [y - z_crit * s, y + z_crit * s],
            "p_val": 2.0 * (1.0 - normal_cdf(abs(y / s))) if s > 0 else 1.0,
            "Q": 0.0, "df_Q": 0, "I2": 0.0, "tau2": 0.0,
        }

    variances = [s * s for s in se_list]
    weights_fe = [1.0 / v for v in variances]
    sum_w = sum(weights_fe)
    sum_w_sq = sum(w * w for w in weights_fe)

    # Fixed effect estimate for heterogeneity calculation
    mu_fe = sum(w * y for w, y in zip(weights_fe, effects)) / sum_w

    # Cochran's Q
    q = sum(w * ((y - mu_fe) ** 2) for w, y in zip(weights_fe, effects))
    df_q = k - 1

    # Higgins & Thompson's I^2
    i2 = max(0.0, (q - df_q) / q * 100.0) if q > 0 else 0.0

    # DerSimonian-Laird tau^2
    c = sum_w - (sum_w_sq / sum_w)
    tau2 = max(0.0, (q - df_q) / c) if c > 0 else 0.0

    # Random-effects weights and pooled estimate
    weights_re = [1.0 / (v + tau2) for v in variances]
    sum_w_re = sum(weights_re)
    mu_re = sum(w * y for w, y in zip(weights_re, effects)) / sum_w_re
    se_re = math.sqrt(1.0 / sum_w_re)

    z_crit = 1.959963984540054
    ci95 = [mu_re - z_crit * se_re, mu_re + z_crit * se_re]
    z_stat = mu_re / se_re if se_re > 0 else 0.0
    p_val = 2.0 * (1.0 - normal_cdf(abs(z_stat)))

    return {
        "k": k,
        "mu_re": mu_re,
        "se_re": se_re,
        "z_stat": z_stat,
        "ci95": ci95,
        "p_val": p_val,
        "Q": q,
        "df_Q": df_q,
        "I2": i2,
        "tau2": tau2,
    }


# ==============================================================================
# Main Joint Re-Analysis Orchestrator
# ==============================================================================

def run_joint_eps1_analysis(
    research_dir: Path = RESEARCH_DIR,
    records_dir_override: Optional[Path] = None,
    synthetic_records_map: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Execute complete joint re-analysis across all 55 historical epsilon = 1 tests.

    Can operate in three modes:
      1. Default mode: reads raw records from research_dir.
      2. Directory override mode: reads raw records from records_dir_override.
      3. In-memory synthetic mode: uses synthetic_records_map (test_id -> records list)
         for unit and integration tests without touching any real results files.
    """
    specs = get_registered_eps1_test_specs()
    assert len(specs) == 55, f"Expected 55 test specifications, got {len(specs)}"

    test_results: List[Dict[str, Any]] = []

    for spec in specs:
        if synthetic_records_map is not None:
            records = synthetic_records_map[spec.test_id]
        else:
            base_dir = records_dir_override if records_dir_override is not None else research_dir
            rec_path = base_dir / spec.relative_path
            if not rec_path.is_file():
                raise FileNotFoundError(f"Missing raw record for test '{spec.test_id}': {rec_path}")
            with open(rec_path, "r", encoding="utf-8") as fp:
                data = json.load(fp)
            records = data.get("records", [])

        diffs = validate_and_extract_paired_diffs(records, expected_reps=spec.expected_reps, test_id=spec.test_id)
        stats = compute_paired_stats(diffs)

        test_results.append({
            "test_id": spec.test_id,
            "study": spec.study,
            "config_name": spec.config_name,
            "attack_category": spec.attack_category,
            "attack_name": spec.attack_name,
            "cohort_size": spec.cohort_size,
            "relative_path": spec.relative_path,
            "repeat_key": spec.repeat_key,
            "stats": stats,
        })

    # Step (a): Multiple testing across all 55 jointly
    p_values_55 = [t["stats"]["p_val"] for t in test_results]
    holm_p_55 = holm_adjust_pvalues(p_values_55)
    bh_q_55 = benjamini_hochberg_adjust_pvalues(p_values_55)

    for item, hp, bq in zip(test_results, holm_p_55, bh_q_55):
        m = item["stats"]["mean"]
        item["holm_p"] = hp
        item["holm_label"] = classify_outcome(m, hp, 0.05)
        item["bh_q"] = bq
        item["bh_label"] = classify_outcome(m, bq, 0.05)

    def count_labels(labels: List[str]) -> Dict[str, int]:
        return {
            "pays": sum(1 for x in labels if x == "trimming pays"),
            "costs": sum(1 for x in labels if x == "trimming costs"),
            "unresolved": sum(1 for x in labels if x == "unresolved"),
            "total": len(labels),
        }

    joint_holm_tally = count_labels([t["holm_label"] for t in test_results])
    joint_bh_tally = count_labels([t["bh_label"] for t in test_results])

    holm_results = [
        {
            "test_id": t["test_id"],
            "raw_p": t["stats"]["p_val"],
            "holm_p": t["holm_p"],
            "holm_label": t["holm_label"],
        }
        for t in test_results
    ]

    bh_results = [
        {
            "test_id": t["test_id"],
            "raw_p": t["stats"]["p_val"],
            "bh_q": t["bh_q"],
            "bh_label": t["bh_label"],
        }
        for t in test_results
    ]

    # Step (b): Registered sensitivity analysis with inverse-variance pooling of repeats
    sensitivity_result = run_sensitivity_merged_analysis(test_results, alpha=0.05)

    # Step (c): DerSimonian-Laird random effects separately for standard and adaptive attacks
    standard_tests = [t for t in test_results if t["attack_category"] == "standard"]
    adaptive_tests = [t for t in test_results if t["attack_category"] == "adaptive"]

    assert len(standard_tests) == 48, f"Expected 48 standard attack tests, got {len(standard_tests)}"
    assert len(adaptive_tests) == 7, f"Expected 7 adaptive attack tests, got {len(adaptive_tests)}"

    meta_standard = dersimonian_laird_meta_analysis(
        effects=[t["stats"]["mean"] for t in standard_tests],
        se_list=[t["stats"]["se"] for t in standard_tests],
    )
    meta_adaptive = dersimonian_laird_meta_analysis(
        effects=[t["stats"]["mean"] for t in adaptive_tests],
        se_list=[t["stats"]["se"] for t in adaptive_tests],
    )

    # Pre-registered predictions verification
    # 1. C18 N = 320 still resolves as paying under joint Holm
    c18_320 = next(t for t in test_results if t["test_id"] == "c18_pgd_frac0.2_n320_eps1")
    pred_1_passes = (c18_320["holm_label"] == "trimming pays")

    # 2. C18 N = 160 does not resolve as paying under joint Holm
    c18_160 = next(t for t in test_results if t["test_id"] == "c18_pgd_frac0.2_n160_eps1")
    pred_2_passes = (c18_160["holm_label"] != "trimming pays")

    # 3. Pooled standard-attack D is below 0 with CI excluding 0
    pred_3_passes = (meta_standard["mu_re"] < 0.0 and meta_standard["ci95"][1] < 0.0)

    # 4. No directional prediction for pooled adaptive-attack D (always recorded as evaluated)
    pred_4_evaluated = True

    predictions = {
        "prediction_1_c18_n320_pays_joint_holm": {
            "prediction": "C18 N = 320 resolves as 'trimming pays' under joint Holm across 55",
            "observed_mean": c18_320["stats"]["mean"],
            "observed_holm_p": c18_320["holm_p"],
            "observed_label": c18_320["holm_label"],
            "confirmed": pred_1_passes,
        },
        "prediction_2_c18_n160_not_paying_joint_holm": {
            "prediction": "C18 N = 160 does not resolve as 'trimming pays' under joint Holm across 55",
            "observed_mean": c18_160["stats"]["mean"],
            "observed_holm_p": c18_160["holm_p"],
            "observed_label": c18_160["holm_label"],
            "confirmed": pred_2_passes,
        },
        "prediction_3_standard_attacks_pooled_d_strictly_negative": {
            "prediction": "Pooled standard-attack D is below 0 with 95% CI excluding 0",
            "observed_pooled_mean": meta_standard["mu_re"],
            "observed_ci95": meta_standard["ci95"],
            "confirmed": pred_3_passes,
        },
        "prediction_4_adaptive_attack_pooled_d_no_direction": {
            "prediction": "No directional prediction for pooled adaptive-attack D",
            "observed_pooled_mean": meta_adaptive["mu_re"],
            "observed_ci95": meta_adaptive["ci95"],
            "confirmed": pred_4_evaluated,
        },
    }

    decision_text = (
        f"The paper's '2 of 55' tally is replaced by the joint-Holm count: "
        f"{joint_holm_tally['pays']} pay, {joint_holm_tally['costs']} cost, "
        f"{joint_holm_tally['unresolved']} unresolved (across {joint_holm_tally['total']} historical tests at epsilon = 1.0)."
    )

    return {
        "analysis_id": "joint_eps1_reanalysis",
        "total_registered_tests": 55,
        "joint_holm_55": {
            "family_size": len(p_values_55),
            "tally": joint_holm_tally,
            "alpha": 0.05,
            "results": holm_results,
        },
        "joint_bh_55": {
            "family_size": len(p_values_55),
            "tally": joint_bh_tally,
            "fdr": 0.05,
            "results": bh_results,
        },
        "sensitivity_merged": sensitivity_result,
        "random_effects_standard": meta_standard,
        "random_effects_adaptive": meta_adaptive,
        "predictions": predictions,
        "statistical_assumptions": {
            "holm_fwer": {
                "validity": "Valid under arbitrary dependence (Bonferroni inequality holds for arbitrary joint distributions).",
                "notes": "Shared seed streams across arms within studies do not compromise the nominal FWER <= 0.05 guarantee.",
            },
            "benjamini_hochberg_fdr": {
                "validity": "Controls FDR <= 0.05 under independence and Positive Regression Dependency on each test from the subset of true nulls (PRDS; Benjamini & Yekutieli 2001).",
                "notes": "Shared seed streams can correlate test statistics. PRDS has not been established for these two-sided tests, so this is a sensitivity analysis.",
            },
            "dersimonian_laird_meta_analysis": {
                "validity": "Standard DerSimonian-Laird model assumes independent effect estimates (Cov(y_i, y_j) = 0 for i != j).",
                "violation": "Multi-arm studies share random seeds across settings (C19, C18, C15 arm D, and within C16 and C17).",
                "consequence": "The standard errors omit cross-test covariance, so the nominal intervals and heterogeneity statistics can be miscalibrated.",
                "role": "Treated strictly as exploratory descriptive summaries of central tendency and heterogeneity across the benchmark suite, not confirmatory inferential statistics.",
            },
            "hc3_covariance": {
                "validity": "HC3 heteroskedasticity-consistent estimators assume independent residuals (Cov(e_i, e_j) = 0).",
                "violation": "Common random numbers induce clustering across seeds and cohort sizes.",
                "role": "Not applied for primary inference; cluster-robust variance or linear mixed models would be required if fitting meta-regressions.",
            },
            "shared_seed_families": [
                {"study": "c19", "shared_seeds": "All 15 tests across all 3 cohort sizes N in {160, 320, 640} and all 5 attack types share identical seed_base 270000 and identical first seed vector {'partition': 270000, 'init': 270000, 'client': 270000, 'attack': 271000, 'noise': 272000}."},
                {"study": "c18", "shared_seeds": "Cohort sizes N in {160, 320, 640} share seed base 260000 and first seed vector {'partition': 260000, 'init': 260000, 'client': 260000, 'attack': 261000, 'noise': 262000}."},
                {"study": "c15", "shared_seeds": "Arm D tests (ipm4, ipm10, signflip10) share seed base 234000 and first seed vector {'partition': 234000, 'init': 234000, 'client': 234000, 'attack': 235000, 'noise': 236000}."},
                {"study": "c16_c17", "shared_seeds": "C16 frac 0.2 and frac 0.3 share seed base 240000; C17 frac 0.2 and frac 0.3 share seed base 250000."},
            ],
        },
        "decision_text": decision_text,
        "tests": test_results,
    }


# ==============================================================================
# CLI Entry Point
# ==============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-dir", type=Path, default=RESEARCH_DIR, help="Path to research repository root.")
    parser.add_argument("--records-dir", type=Path, default=None, help="Optional override for raw records root.")
    parser.add_argument("--out", type=Path, default=None, help="Output path for JSON analysis results.")
    parser.add_argument("--verify-t", action="store_true", help="Run Student-t numerical verification.")
    args = parser.parse_args()

    if args.verify_t:
        v = verify_student_t_implementation()
        print("Student-t Verification Results:")
        for chk in v["reference_checks"]:
            status = "PASS" if chk["passed"] else "FAIL"
            print(f"  df={chk['df']:3d}: computed={chk['computed_t0975']:.6f}, expected={chk['expected_t0975']:.6f} [{status}]")
        print(f"Cauchy exact CDF: {'PASS' if v['cauchy_exact_passed'] else 'FAIL'}")
        print(f"Symmetry: {'PASS' if v['symmetry_passed'] else 'FAIL'}")
        print(f"Overall status: {'PASS' if v['all_pass'] else 'FAIL'}")
        return 0 if v["all_pass"] else 1

    results = run_joint_eps1_analysis(research_dir=args.research_dir, records_dir_override=args.records_dir)

    print("\n" + "=" * 80)
    print("JOINT RE-ANALYSIS OF ALL 55 HISTORICAL TESTS AT EPSILON = 1.0")
    print("=" * 80)
    print(f"Decision text: {results['decision_text']}")
    print("-" * 80)
    print(f"Joint Holm (FWER 0.05): {results['joint_holm_55']['tally']}")
    print(f"Joint BH   (FDR  0.05): {results['joint_bh_55']['tally']}")
    print("-" * 80)
    print(f"Sensitivity Analysis (Repeats Merged by Inverse Variance, N={results['sensitivity_merged']['merged_test_count']}):")
    print(f"  Holm: {results['sensitivity_merged']['holm_tally']}")
    print(f"  BH:   {results['sensitivity_merged']['bh_tally']}")
    print("-" * 80)
    print("Random-Effects Meta-Analysis (DerSimonian-Laird):")
    std = results["random_effects_standard"]
    print(f"  Standard attacks (k={std['k']}): pooled D = {std['mu_re']:+.2f} [{std['ci95'][0]:+.2f}, {std['ci95'][1]:+.2f}], I^2 = {std['I2']:.1f}%, tau^2 = {std['tau2']:.4f}")
    adp = results["random_effects_adaptive"]
    print(f"  Adaptive attack  (k={adp['k']}): pooled D = {adp['mu_re']:+.2f} [{adp['ci95'][0]:+.2f}, {adp['ci95'][1]:+.2f}], I^2 = {adp['I2']:.1f}%, tau^2 = {adp['tau2']:.4f}")
    print("=" * 80 + "\n")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fp:
            json.dump(results, fp, indent=2)
        print(f"[OK] Wrote results to {args.out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
