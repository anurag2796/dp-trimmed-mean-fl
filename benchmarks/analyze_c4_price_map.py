#!/usr/bin/env python3
"""Pre-registered analysis for study C4: where does trimming start to pay under client-level DP?

Pre-registration: research/notes/capstone/2026-11-16-c4-price-map-preregistration.md
Sections: "Outcome", "Hypotheses and decision rules", "Reported regardless of outcome".

Primary hypothesis H1 (trend):
  D = b0 + b1 * log2(eps) + b2 * log2(N / 80) + error
  Fit via ordinary least squares over all per-seed values of D with HC3 heteroskedasticity-robust
  standard errors.
  H1a: b1 > 0. H1b: b2 > 0.
  Each slope is claimed positive only if its two-sided 95% CI, Holm-adjusted across the two slopes,
  lies above zero; a CI containing zero is reported as unresolved, and below zero as opposite direction.

Secondary hypothesis H2 (the map):
  Two-sided 95% Student-t CI for each configuration over its values of D.
  Label: "trimming pays" if CI is above 0, "trimming costs" if below 0, otherwise "unresolved".
  Report nominal labels and confirmatory labels after Holm adjustment across configurations.

Secondary hypothesis H3 (mechanism):
  Clean-condition cost of trimming under DP: Q11 - Q10 without attack, with 95% CI.
  Attack damage avoided: [Q10 clean - Q10 attacked] - [Q11 clean - Q11 attacked], with 95% CI.

Reported regardless of outcome:
  Every configuration, every cell mean, fitted slopes, and any failed / non-finite runs.
"""
from __future__ import annotations
import sys
from pathlib import Path
_BUNDLE_FW = Path(__file__).resolve().parent.parent / 'framework' / 'src'
if _BUNDLE_FW.exists() and str(_BUNDLE_FW) not in sys.path:
    sys.path.insert(0, str(_BUNDLE_FW))


import argparse
import glob
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

CELLS = ("Q00", "Q10", "Q01", "Q11")


# ==============================================================================
# Student-t Distribution Implementation via Regularised Incomplete Beta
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
    """Percent point function (quantile / inverse CDF) of Student-t distribution."""
    if p <= 0.0 or p >= 1.0:
        raise ValueError(f"p must be in (0, 1), got {p}")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -t_ppf(1.0 - p, df)

    # Monotonic binary search bracket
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


def verify_t_quantiles() -> bool:
    """Verify Student-t quantiles against pre-registered verification values."""
    checks = [
        (19, 2.093024),
        (39, 2.022691),
        (477, 1.964940),
    ]
    all_pass = True
    print("\n" + "=" * 80)
    print("STUDENT-T QUANTILE VERIFICATION (two-sided 95% critical values: t_{0.975, df})")
    print("=" * 80)
    for df, expected in checks:
        computed = t_ppf(0.975, df)
        diff = abs(computed - expected)
        # Check agreement to 5 decimals
        passed = diff <= 1.5e-5
        if not passed:
            all_pass = False
        status = "PASS" if passed else "FAIL"
        print(f"  df={df:3d}: computed={computed:.6f}, expected={expected:.6f}, diff={diff:.6f} [{status}]")
    print("-" * 80)
    print(f"Quantile verification status: {'PASS' if all_pass else 'FAIL'}")
    print("=" * 80 + "\n")
    return all_pass


# ==============================================================================
# Statistical Calculations
# ==============================================================================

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
    t_stat = mean / se if se > 0 else 0.0
    p_val = 2.0 * (1.0 - t_cdf(abs(t_stat), df))
    return {
        "mean": mean,
        "sd": sd,
        "se": se,
        "n": n,
        "df": df,
        "ci95": ci95,
        "p_val": p_val,
    }


def holm_adjust_pvalues(p_values: List[float], family_size: Optional[int] = None) -> List[float]:
    """Compute Holm-Bonferroni adjusted p-values with monotonicity enforcement."""
    m = family_size if family_size is not None else len(p_values)
    if len(p_values) == 0:
        return []
    sorted_order = sorted(range(len(p_values)), key=lambda idx: p_values[idx])
    raw_adj: List[float] = [0.0] * len(p_values)
    for rank, idx in enumerate(sorted_order):
        multiplier = m - rank
        raw_adj[idx] = p_values[idx] * multiplier

    # Enforce monotonicity in sorted order
    running_max = 0.0
    holm_p: List[float] = [0.0] * len(p_values)
    for idx in sorted_order:
        running_max = max(running_max, raw_adj[idx])
        holm_p[idx] = min(1.0, running_max)

    return holm_p


# ==============================================================================
# Record Reading and Incomplete Config Detection
# ==============================================================================

def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def inspect_config_file(
    path: str | Path,
    expected_reps: Optional[int] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Inspect and load a config JSON file.

    Returns (parsed_data, None) if complete and readable, or (None, reason) if incomplete/corrupted.
    """
    path_str = str(path)
    if not os.path.isfile(path_str):
        return None, f"File does not exist: {path_str}"

    try:
        with open(path_str, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        return None, f"JSON decoding failed ({e})"

    if not isinstance(data, dict):
        return None, "Top-level JSON is not an object"

    meta = data.get("meta")
    records = data.get("records")
    if not isinstance(meta, dict) or not isinstance(records, list):
        return None, "Missing 'meta' or 'records' in JSON"

    cfg_reps = meta.get("reps")
    if cfg_reps is not None:
        target_reps = int(cfg_reps)
    elif expected_reps is not None:
        target_reps = expected_reps
    else:
        target_reps = 40

    found_reps = len({r.get("rep") for r in records if "rep" in r})
    expected_records = target_reps * 8  # 4 cells * 2 conditions (clean, attacked)

    # If the file has fewer reps or fewer records than registered, it is incomplete
    if found_reps < target_reps or len(records) < expected_records:
        return None, f"Incomplete run: found {found_reps}/{target_reps} reps ({len(records)}/{expected_records} records)"

    return data, None


def analyze_single_config(data: Dict[str, Any], config_name: str) -> Dict[str, Any]:
    """Perform pre-registered analysis for a single completed configuration file."""
    meta = data["meta"]
    records = data["records"]

    n_clients = int(meta.get("clients", 0))
    target_eps = float(meta.get("target_epsilon", 0.0))
    reps_expected = int(meta.get("reps", 40))

    by: Dict[Tuple[int, bool, str], Dict[str, Any]] = {}
    for r in records:
        rep = r.get("rep")
        att = (r.get("attack") is not None and r.get("attack") != "")
        cell = r.get("cell")
        if rep is not None and cell is not None:
            by[(rep, att, cell)] = r

    reps = sorted({r.get("rep") for r in records if "rep" in r})

    # Track missing runs and non-finite accuracy values
    failures: List[Dict[str, Any]] = []
    valid_reps: List[int] = []

    for rep in reps:
        rep_ok = True
        for att in (False, True):
            for cell in CELLS:
                key = (rep, att, cell)
                rec = by.get(key)
                cond_str = "attacked" if att else "clean"
                if rec is None:
                    rep_ok = False
                    failures.append({
                        "rep": rep,
                        "condition": cond_str,
                        "cell": cell,
                        "reason": "missing record",
                    })
                else:
                    acc = rec.get("final_accuracy")
                    if acc is None or not math.isfinite(acc):
                        rep_ok = False
                        failures.append({
                            "rep": rep,
                            "condition": cond_str,
                            "cell": cell,
                            "reason": f"non-finite accuracy: {acc}",
                        })
        if rep_ok:
            valid_reps.append(rep)

    def acc_pct(rep: int, att: bool, cell: str) -> float:
        return 100.0 * float(by[(rep, att, cell)]["final_accuracy"])

    # Cell means (accuracy in percentage points) across complete seeds
    cell_means: Dict[str, Dict[str, float]] = {
        "clean": {},
        "attacked": {},
    }
    for cell in CELLS:
        cell_means["clean"][cell] = (
            statistics.fmean([acc_pct(r, False, cell) for r in valid_reps]) if valid_reps else 0.0
        )
        cell_means["attacked"][cell] = (
            statistics.fmean([acc_pct(r, True, cell) for r in valid_reps]) if valid_reps else 0.0
        )

    # Per-seed paired outcomes
    # D = accuracy(Q11) - accuracy(Q10) under attack (in percentage points)
    d_values = [acc_pct(r, True, "Q11") - acc_pct(r, True, "Q10") for r in valid_reps]
    d_stats = compute_t_stats(d_values)

    # Clean-condition cost: accuracy(Q11) - accuracy(Q10) without attack
    clean_cost_values = [acc_pct(r, False, "Q11") - acc_pct(r, False, "Q10") for r in valid_reps]
    clean_cost_stats = compute_t_stats(clean_cost_values)

    # Damage avoided: [Q10 clean - Q10 attacked] - [Q11 clean - Q11 attacked]
    damage_avoided_values = [
        (acc_pct(r, False, "Q10") - acc_pct(r, True, "Q10")) - (acc_pct(r, False, "Q11") - acc_pct(r, True, "Q11"))
        for r in valid_reps
    ]
    damage_avoided_stats = compute_t_stats(damage_avoided_values)

    # Decision rule for nominal label:
    # "trimming pays" if CI is strictly above 0, "trimming costs" if strictly below 0, else "unresolved"
    ci95 = d_stats["ci95"]
    if ci95[0] > 0:
        nom_label = "trimming pays"
    elif ci95[1] < 0:
        nom_label = "trimming costs"
    else:
        nom_label = "unresolved"

    return {
        "config_name": config_name,
        "n": n_clients,
        "eps": target_eps,
        "reps_found": len(valid_reps),
        "reps_total_present": len(reps),
        "reps_expected": reps_expected,
        "failures": failures,
        "cell_means": cell_means,
        "D": {
            "mean": d_stats["mean"],
            "sd": d_stats["sd"],
            "se": d_stats["se"],
            "df": d_stats["df"],
            "ci95": d_stats["ci95"],
            "p_val": d_stats["p_val"],
            "nominal_label": nom_label,
            # holm_p and holm_label populated after family adjustment
            "holm_p": 1.0,
            "holm_label": "unresolved",
            "per_seed": [round(v, 6) for v in d_values],
        },
        "clean_cost": {
            "mean": clean_cost_stats["mean"],
            "sd": clean_cost_stats["sd"],
            "ci95": clean_cost_stats["ci95"],
        },
        "damage_avoided": {
            "mean": damage_avoided_stats["mean"],
            "sd": damage_avoided_stats["sd"],
            "ci95": damage_avoided_stats["ci95"],
        },
        "meta": {
            "partition": meta.get("partition"),
            "attack_fraction": meta.get("attack_fraction"),
            "attack_scale": meta.get("attack_scale"),
            "noise_multiplier": meta.get("noise_multiplier"),
            "role": meta.get("role", "confirmatory"),
        },
    }


# ==============================================================================
# Primary Trend OLS with HC3 Robust Standard Errors
# ==============================================================================

def fit_ols_hc3(
    points: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Fit OLS model D = b0 + b1 * log2(eps) + b2 * log2(N / 80) with HC3 robust standard errors."""
    if len(points) < 4:
        return {
            "status": "insufficient design",
            "reason": f"Insufficient sample size: {len(points)} observations (need >= 4)",
        }

    # Construct X = [1, log2(eps), log2(N / 80)]
    x_rows = []
    y_vals = []
    for p in points:
        eps = float(p["eps"])
        n = float(p["n"])
        if eps <= 0.0 or n <= 0.0:
            continue
        x_rows.append([1.0, math.log2(eps), math.log2(n / 80.0)])
        y_vals.append(float(p["D"]))

    if len(x_rows) < 4:
        return {
            "status": "insufficient design",
            "reason": f"Insufficient valid observations: {len(x_rows)}",
        }

    X = np.array(x_rows, dtype=np.float64)
    y = np.array(y_vals, dtype=np.float64)

    # Check rank of design matrix
    rank = np.linalg.matrix_rank(X)
    if rank < 3:
        return {
            "status": "insufficient design",
            "reason": f"Design matrix rank is {rank} < 3 (insufficient variation in eps or N)",
        }

    try:
        XtX = X.T @ X
        XtX_inv = np.linalg.inv(XtX)
        beta = XtX_inv @ X.T @ y
    except np.linalg.LinAlgError as e:
        return {
            "status": "insufficient design",
            "reason": f"Linear algebra inversion error: {e}",
        }

    y_pred = X @ beta
    residuals = y - y_pred

    # Leverage h_ii = diag(X (X'X)^-1 X')
    h_ii = np.sum((X @ XtX_inv) * X, axis=1)

    # Avoid division by zero if any h_ii == 1.0 (exact interpolation)
    denom = 1.0 - h_ii
    denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)

    # HC3 = (X'X)^-1 X' diag(e_i^2 / (1 - h_ii)^2) X (X'X)^-1
    omega = (residuals / denom) ** 2
    middle = X.T @ (X * omega[:, np.newaxis])
    cov_hc3 = XtX_inv @ middle @ XtX_inv
    se_hc3 = np.sqrt(np.maximum(0.0, np.diag(cov_hc3)))

    n_obs = len(y)
    df = n_obs - 3
    t_crit = t_ppf(0.975, df)

    p_vals: List[float] = []
    ci_list: List[List[float]] = []
    t_stats: List[float] = []

    for j in range(3):
        se = float(se_hc3[j])
        b = float(beta[j])
        t_stat = b / se if se > 0 else 0.0
        p_val = 2.0 * (1.0 - t_cdf(abs(t_stat), df))
        ci = [b - t_crit * se, b + t_crit * se]
        p_vals.append(p_val)
        ci_list.append(ci)
        t_stats.append(t_stat)

    # Holm adjustment across the two slope p-values (b1 for log2(eps), b2 for log2(N/80))
    slope_pvals = [p_vals[1], p_vals[2]]
    holm_slopes = holm_adjust_pvalues(slope_pvals, family_size=2)
    holm_p1, holm_p2 = holm_slopes[0], holm_slopes[1]

    # Pre-registered decision rules for H1a and H1b:
    # "Each slope is claimed positive only if its two-sided 95% CI, Holm-adjusted across the two slopes,
    #  lies above zero; a CI containing zero is reported as unresolved, and a CI below zero is reported
    #  as the opposite direction."
    # With Holm adjustment, testing at FWER alpha=0.05 is equivalent to holm_p < 0.05.
    if holm_p1 < 0.05:
        verdict_h1a = "positive" if beta[1] > 0 else "negative"
    else:
        verdict_h1a = "unresolved"

    if holm_p2 < 0.05:
        verdict_h1b = "positive" if beta[2] > 0 else "negative"
    else:
        verdict_h1b = "unresolved"

    return {
        "status": "success",
        "n_obs": n_obs,
        "df": df,
        "b0": float(beta[0]),
        "b1": float(beta[1]),
        "b2": float(beta[2]),
        "se_hc3": {
            "b0": float(se_hc3[0]),
            "b1": float(se_hc3[1]),
            "b2": float(se_hc3[2]),
        },
        "ci": {
            "b0": ci_list[0],
            "b1": ci_list[1],
            "b2": ci_list[2],
        },
        "t_stat": {
            "b0": t_stats[0],
            "b1": t_stats[1],
            "b2": t_stats[2],
        },
        "p": {
            "b0": p_vals[0],
            "b1": p_vals[1],
            "b2": p_vals[2],
        },
        "holm_p": {
            "b1": holm_p1,
            "b2": holm_p2,
        },
        "verdict": {
            "H1a": verdict_h1a,
            "H1b": verdict_h1b,
        },
        "verdict_H1a": verdict_h1a,
        "verdict_H1b": verdict_h1b,
    }


# ==============================================================================
# Pretty Printing to Stdout
# ==============================================================================

def print_summary_tables(
    configs: Dict[str, Dict[str, Any]],
    trend: Dict[str, Any],
    incomplete_configs: List[Dict[str, str]],
) -> None:
    """Print compact tables of configuration outcomes, cell means, and trend fit."""
    print("=" * 140)
    print("STUDY C4 PRICE MAP: PRE-REGISTERED ANALYSIS SUMMARY")
    print("=" * 140)

    if incomplete_configs:
        print("\nINCOMPLETE / SKIPPED CONFIGURATIONS (runs in progress or partial):")
        for inc in incomplete_configs:
            print(f"  - {inc['config']}: {inc['reason']}")
        print()

    if not configs:
        print("\nNo complete configuration files found to analyze.\n")
        return

    # Configuration summary table
    print("\n" + "-" * 140)
    print(f"{'Config Name':<32} {'N':>4} {'eps':>5} {'Reps':>5} {'D (mean)':>9} {'95% CI':>18} {'Nominal Label':<16} {'Holm p':>8} {'Holm Label':<16} {'Clean Cost (95% CI)':>23}")
    print("-" * 140)
    for name, c in configs.items():
        d_info = c["D"]
        ci_str = f"[{d_info['ci95'][0]:+6.2f}, {d_info['ci95'][1]:+6.2f}]"
        cc = c["clean_cost"]
        cc_str = f"{cc['mean']:+5.2f} [{cc['ci95'][0]:+5.2f}, {cc['ci95'][1]:+5.2f}]"
        print(
            f"{name:<32} {c['n']:>4d} {c['eps']:>5.1f} {c['reps_found']:>5d} "
            f"{d_info['mean']:>+9.2f} {ci_str:>18} {d_info['nominal_label']:<16} "
            f"{d_info['holm_p']:>8.4f} {d_info['holm_label']:<16} {cc_str:>23}"
        )
    print("-" * 140)

    # Detailed Mechanism table (H3)
    print("\n" + "-" * 140)
    print(f"{'Config Name':<32} {'Clean Cost (Q11 - Q10 clean)':<35} {'Damage Avoided ([ΔQ10] - [ΔQ11])':<35} {'Failures':>8}")
    print("-" * 140)
    for name, c in configs.items():
        cc = c["clean_cost"]
        da = c["damage_avoided"]
        cc_str = f"{cc['mean']:+6.2f} 95% CI [{cc['ci95'][0]:+6.2f}, {cc['ci95'][1]:+6.2f}]"
        da_str = f"{da['mean']:+6.2f} 95% CI [{da['ci95'][0]:+6.2f}, {da['ci95'][1]:+6.2f}]"
        n_fails = len(c.get("failures", []))
        print(f"{name:<32} {cc_str:<35} {da_str:<35} {n_fails:>8d}")
    print("-" * 140)

    # Cell means table
    print("\n" + "-" * 140)
    print(f"{'Config Name':<32} | {'Clean Q00':>9} {'Clean Q10':>9} {'Clean Q01':>9} {'Clean Q11':>9} | {'Att Q00':>9} {'Att Q10':>9} {'Att Q01':>9} {'Att Q11':>9}")
    print("-" * 140)
    for name, c in configs.items():
        cm = c["cell_means"]
        cl = cm["clean"]
        at = cm["attacked"]
        print(
            f"{name:<32} | {cl['Q00']:9.2f} {cl['Q10']:9.2f} {cl['Q01']:9.2f} {cl['Q11']:9.2f} | "
            f"{at['Q00']:9.2f} {at['Q10']:9.2f} {at['Q01']:9.2f} {at['Q11']:9.2f}"
        )
    print("-" * 140)

    # Primary Trend Fit Table
    print("\n" + "=" * 140)
    print("PRIMARY TREND FIT H1: OLS with HC3 Robust Standard Errors")
    print("Model: D = b0 + b1 * log2(eps) + b2 * log2(N / 80) + error")
    print("=" * 140)
    if trend.get("status") != "success":
        print(f"Status: {trend.get('status', 'unknown')}")
        print(f"Reason: {trend.get('reason', 'N/A')}")
        print("=" * 140 + "\n")
        return

    print(f"Observations: {trend['n_obs']} per-seed values | Degrees of freedom: {trend['df']}")
    print("-" * 140)
    print(f"{'Coefficient':<20} {'Estimate':>12} {'SE (HC3)':>12} {'95% CI':>24} {'t-stat':>10} {'p-val':>10} {'Holm p':>10} {'Verdict':<15}")
    print("-" * 140)

    b0_ci = f"[{trend['ci']['b0'][0]:+9.4f}, {trend['ci']['b0'][1]:+9.4f}]"
    b1_ci = f"[{trend['ci']['b1'][0]:+9.4f}, {trend['ci']['b1'][1]:+9.4f}]"
    b2_ci = f"[{trend['ci']['b2'][0]:+9.4f}, {trend['ci']['b2'][1]:+9.4f}]"

    print(f"{'b0 (intercept)':<20} {trend['b0']:>+12.4f} {trend['se_hc3']['b0']:>12.4f} {b0_ci:>24} {trend['t_stat']['b0']:>10.3f} {trend['p']['b0']:>10.4f} {'-':>10} {'-':<15}")
    print(f"{'b1 (log2 eps)':<20} {trend['b1']:>+12.4f} {trend['se_hc3']['b1']:>12.4f} {b1_ci:>24} {trend['t_stat']['b1']:>10.3f} {trend['p']['b1']:>10.4f} {trend['holm_p']['b1']:>10.4f} {'H1a: ' + trend['verdict']['H1a']:<15}")
    print(f"{'b2 (log2 N/80)':<20} {trend['b2']:>+12.4f} {trend['se_hc3']['b2']:>12.4f} {b2_ci:>24} {trend['t_stat']['b2']:>10.3f} {trend['p']['b2']:>10.4f} {trend['holm_p']['b2']:>10.4f} {'H1b: ' + trend['verdict']['H1b']:<15}")
    print("=" * 140 + "\n")


# ==============================================================================
# Main Orchestration
# ==============================================================================

def get_git_commit(cwd: str | Path) -> str:
    """Retrieve git HEAD commit hash of the research repository."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "UNKNOWN"


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse C4 price map study against pre-registration.")
    parser.add_argument(
        "--results-dir",
        default="results/capstone/2026-11-16-c4-price-map",
        help="Directory containing configuration record JSON files",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Path to output JSON summary file (default: <results-dir>/c4_summary.json)",
    )
    args = parser.parse_args()

    # Step 1: Verify Student-t quantiles
    quantiles_ok = verify_t_quantiles()
    if not quantiles_ok:
        print("[WARNING] Student-t quantile check had deviations > 1.5e-5.")

    results_dir = os.path.abspath(args.results_dir)
    out_file = (
        os.path.abspath(args.out)
        if args.out
        else os.path.join(results_dir, "c4_summary.json")
    )
    os.makedirs(os.path.dirname(out_file), exist_ok=True)

    research_dir = Path(__file__).resolve().parents[1]
    git_commit = get_git_commit(research_dir)

    print(f"Results Directory: {results_dir}")
    print(f"Output File:       {out_file}")
    print(f"Research Git HEAD: {git_commit}")

    # Discover JSON files in results_dir, skipping summary files
    candidate_files = sorted(glob.glob(os.path.join(results_dir, "*.json")))
    config_files: List[str] = [
        f for f in candidate_files
        if not os.path.basename(f).endswith("summary.json") and "summary" not in os.path.basename(f)
    ]

    configs: Dict[str, Dict[str, Any]] = {}
    incomplete_configs: List[Dict[str, str]] = []
    input_file_sha256s: Dict[str, str] = {}

    for fpath in config_files:
        bname = os.path.basename(fpath)
        cfg_name = bname[:-5]
        data, err = inspect_config_file(fpath)
        if err is not None:
            incomplete_configs.append({"config": cfg_name, "reason": err})
            print(f"Skipping incomplete config: {bname} ({err})")
            continue

        input_file_sha256s[bname] = sha256_file(fpath)
        cfg_summary = analyze_single_config(data, cfg_name)
        configs[cfg_name] = cfg_summary

    # Step 2: Holm adjustment across the configurations for H2 (the map)
    # Registered design family is the 12 configurations of C4.
    # If analyzing C4, family size is 12 (pre-registered).
    # If analyzing another fixture, family size is the number of grid configs or total configs.
    is_c4 = any(k.startswith("c4_") for k in configs.keys()) or "c4-price-map" in results_dir

    # Filter grid configs (standard IPM/signflip with IID and 20% fraction)
    grid_configs = {
        k: v for k, v in configs.items()
        if v["meta"].get("partition") == "iid" and abs(float(v["meta"].get("attack_fraction", 0.2)) - 0.2) < 1e-5
    }
    target_family = grid_configs if grid_configs else configs

    family_size = 12 if is_c4 else len(target_family)
    p_values = [v["D"]["p_val"] for v in target_family.values()]
    holm_ps = holm_adjust_pvalues(p_values, family_size=family_size)

    for (k, v), hp in zip(target_family.items(), holm_ps):
        v["D"]["holm_p"] = hp
        mean_d = v["D"]["mean"]
        if hp < 0.05:
            v["D"]["holm_label"] = "trimming pays" if mean_d > 0 else "trimming costs"
        else:
            v["D"]["holm_label"] = "unresolved"

    # Step 3: Primary Trend Fit (H1)
    # Collect all per-seed values of D from the grid configurations
    trend_points: List[Dict[str, Any]] = []
    for k, v in target_family.items():
        n_val = v["n"]
        eps_val = v["eps"]
        for d_val in v["D"]["per_seed"]:
            trend_points.append({"n": n_val, "eps": eps_val, "D": d_val})

    trend_result = fit_ols_hc3(trend_points)

    # Print summary tables to stdout
    print_summary_tables(configs, trend_result, incomplete_configs)

    # Build final summary JSON structure
    out_obj = {
        "preregistration": "research/notes/capstone/2026-11-16-c4-price-map-preregistration.md",
        "configs": {
            name: {
                "n": c["n"],
                "eps": c["eps"],
                "reps_found": c["reps_found"],
                "failures": c["failures"],
                "cell_means": c["cell_means"],
                "D": {
                    "mean": c["D"]["mean"],
                    "sd": c["D"]["sd"],
                    "ci95": c["D"]["ci95"],
                    "p_val": c["D"]["p_val"],
                    "nominal_label": c["D"]["nominal_label"],
                    "holm_p": c["D"]["holm_p"],
                    "holm_label": c["D"]["holm_label"],
                },
                "clean_cost": {
                    "mean": c["clean_cost"]["mean"],
                    "ci95": c["clean_cost"]["ci95"],
                },
                "damage_avoided": {
                    "mean": c["damage_avoided"]["mean"],
                    "ci95": c["damage_avoided"]["ci95"],
                },
            }
            for name, c in configs.items()
        },
        "trend": trend_result,
        "incomplete_configs": incomplete_configs,
        "provenance": {
            "script": "benchmarks/analyze_c4_price_map.py",
            "git_commit": git_commit,
            "input_file_sha256s": input_file_sha256s,
        },
    }

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)

    print(f"Summary written to: {out_file}\n")


if __name__ == "__main__":
    main()
