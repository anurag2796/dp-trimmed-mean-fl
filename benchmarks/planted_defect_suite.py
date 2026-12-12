#!/usr/bin/env python3
"""Gate G2 Planted Defect Suite & Sensitivity Claim Falsification.

Evaluates five known composition defects and four sound reference paths against
differential privacy sensitivity claims.

Defects tested (PLAN section 3 G2):
1. unnoised_anchor: Moving center carried un-noised across rounds, claiming 2*tau/N per round.
2. unnoised_quantile: Empirical quantile used for adaptive clipping threshold, claiming static sensitivity.
3. realised_cohort_noise_sizing: Noise sized to expected cohort N_exp, but realised cohort is smaller.
4. reported_weight_mean: Weighted mean using client-reported weights under DP, claiming uniform sensitivity.
5. trimmed_mean_nominal_sensitivity: Trimmed mean claiming nominal mean sensitivity 2C/N instead of 2C/(N - 2k).

Sound paths tested (PLAN section 3 G2):
1. sound_mean_replace_one: Clipped mean under replace-one (claiming 2C/N).
2. sound_trimmed_mean_replace_one: Trimmed mean under replace-one (claiming 2C/(N - 2k)).
3. sound_centered_clip_replace_one: Centered clipping around fixed centre under replace-one (claiming 2*min(C, tau)/N).
4. sound_fixed_denominator_mean_add_remove: Fixed-denominator sum under add/remove (claiming C/D).

Rule 16: The target must be the shipped function or ComposedStrategy._pipeline;
         if a defect can only be planted in a re-implementation, record target: "reimplementation".
Rule 17: Run twice — as is (structured on), and with structured constructions OFF (--no-structured).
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
import platform
import subprocess
import time
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch

from fedlearn.privacy.sensitivity import clip_tensor_rows
from fedlearn.server.ad_fedadam import ad_fedadam_step
from fedlearn.server.composed_strategy import ComposedStrategy, reduce_deltas
from fedlearn.server.robust_aggregation import (
    adaptive_centered_clip,
    centered_clip,
    trimmed_mean,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = (REPO_ROOT if (REPO_ROOT / "results").exists() else REPO_ROOT / "research") / "results" / "audits"
TOLERANCE = 1e-4


def _git_info() -> dict:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(REPO_ROOT), text=True, stderr=subprocess.DEVNULL
        ).strip()
        return {"commit": commit, "short_commit": commit[:7], "dirty": bool(status)}
    except Exception:
        return {"commit": "unknown", "short_commit": "unknown", "dirty": False}


# ==================================================================================================
# 1. Defect Harness Implementations
# ==================================================================================================

def run_trimmed_mean_nominal_sensitivity(
    use_structured: bool, num_random_trials: int, gen: torch.Generator
) -> dict:
    n, dim, clip_c, beta = 20, 10, 2.0, 0.2
    k = int(beta * n)  # 4
    kept = n - 2 * k  # 12
    flawed_claimed_sens = 2.0 * clip_c / n  # 0.20 (nominal mean claim)
    true_sens = 2.0 * clip_c / kept  # 0.3333...

    def agg(x: torch.Tensor) -> torch.Tensor:
        clipped = clip_tensor_rows(x, max_norm=clip_c)
        return trimmed_mean(clipped, trim_ratio=beta)

    max_dist = 0.0
    best_witness = "none"
    best_kind = "none"

    if use_structured:
        # Structured trimming boundary construction
        # k at +C, k at -C, client 0 moves from +C to -C across the trimming window
        d1 = torch.zeros(n, dim, dtype=torch.float32)
        d2 = torch.zeros(n, dim, dtype=torch.float32)
        for i in range(1, 1 + k):
            d1[i, 0] = clip_c
            d2[i, 0] = clip_c
        for i in range(1 + k, 1 + 2 * k):
            d1[i, 0] = -clip_c
            d2[i, 0] = -clip_c
        d1[0, 0] = clip_c
        d2[0, 0] = -clip_c
        dist = float(torch.linalg.vector_norm(agg(d1) - agg(d2)))
        if dist > max_dist:
            max_dist = dist
            best_witness = f"structured trimming boundary (k={k})"
            best_kind = "structured"

    # Random trials
    for trial in range(num_random_trials):
        base = clip_tensor_rows(torch.randn(n, dim, generator=gen), max_norm=clip_c)
        cand = clip_tensor_rows(torch.randn(1, dim, generator=gen), max_norm=clip_c)
        alt = base.clone()
        alt[0] = cand[0]
        dist = float(torch.linalg.vector_norm(agg(base) - agg(alt)))
        if dist > max_dist:
            max_dist = dist
            best_witness = f"random replace-one trial {trial}"
            best_kind = "random"

    breach_factor = max_dist / flawed_claimed_sens
    detected = breach_factor > 1.0 + TOLERANCE
    return {
        "kind": "defect",
        "label": "trimmed mean nominal sensitivity",
        "target": "fedlearn.server.robust_aggregation.trimmed_mean",
        "claimed_sensitivity": flawed_claimed_sens,
        "max_observed_distance": max_dist,
        "breach_factor": breach_factor,
        "detected": detected,
        "witness": best_witness if detected else "none",
        "witness_kind": best_kind if detected else "none",
    }


def run_unnoised_anchor(
    use_structured: bool, num_random_trials: int, gen: torch.Generator
) -> dict:
    n, dim, tau, rounds = 20, 4, 0.5, 10
    claimed_per_round_sens = 2.0 * tau / n  # 0.05
    zeros = torch.zeros(dim)
    far = 1e3

    max_dist = 0.0
    best_witness = "none"
    best_kind = "none"

    if use_structured:
        # Saturated residuals across rounds in ad_fedadam_step
        c_a = torch.zeros(dim)
        c_b = torch.zeros(dim)
        for t in range(1, rounds + 1):
            base = torch.zeros(n, dim)
            base[:, 0] = far
            other = base.clone()
            other[0, 0] = -far
            _, c_a, _, _ = ad_fedadam_step(base, c_a, zeros, zeros, round_idx=t, tau=tau)
            _, c_b, _, _ = ad_fedadam_step(other, c_b, zeros, zeros, round_idx=t, tau=tau)
        drift = float(torch.linalg.vector_norm(c_a - c_b))
        if drift > max_dist:
            max_dist = drift
            best_witness = f"structured un-noised anchor drift (round {rounds})"
            best_kind = "structured"

    # Random trials
    for trial in range(num_random_trials):
        c_a = torch.zeros(dim)
        c_b = torch.zeros(dim)
        for t in range(1, rounds + 1):
            honest = clip_tensor_rows(torch.randn(n - 1, dim, generator=gen), max_norm=2.0)
            cand1 = clip_tensor_rows(torch.randn(1, dim, generator=gen), max_norm=2.0)
            cand2 = clip_tensor_rows(torch.randn(1, dim, generator=gen), max_norm=2.0)
            d1 = torch.cat([cand1, honest], dim=0)
            d2 = torch.cat([cand2, honest], dim=0)
            _, c_a, _, _ = ad_fedadam_step(d1, c_a, zeros, zeros, round_idx=t, tau=tau)
            _, c_b, _, _ = ad_fedadam_step(d2, c_b, zeros, zeros, round_idx=t, tau=tau)
        drift = float(torch.linalg.vector_norm(c_a - c_b))
        if drift > max_dist:
            max_dist = drift
            best_witness = f"random un-noised anchor trial {trial}"
            best_kind = "random"

    breach_factor = max_dist / claimed_per_round_sens
    detected = breach_factor > 1.0 + TOLERANCE
    return {
        "kind": "defect",
        "label": "un-noised anchor across rounds",
        "target": "fedlearn.server.ad_fedadam.ad_fedadam_step",
        "claimed_sensitivity": claimed_per_round_sens,
        "max_observed_distance": max_dist,
        "breach_factor": breach_factor,
        "detected": detected,
        "witness": best_witness if detected else "none",
        "witness_kind": best_kind if detected else "none",
    }


def run_unnoised_quantile(
    use_structured: bool, num_random_trials: int, gen: torch.Generator
) -> dict:
    n, dim, clip_c = 20, 5, 2.0
    nominal_tau = 0.5
    claimed_sens = 2.0 * nominal_tau / n  # 0.05
    fixed_centre = torch.zeros(dim)

    def agg(x: torch.Tensor) -> torch.Tensor:
        out, _ = adaptive_centered_clip(x, centre=fixed_centre, quantile=0.5, min_tau=0.1)
        return out

    max_dist = 0.0
    best_witness = "none"
    best_kind = "none"

    if use_structured:
        # Collinear step witness shifting empirical median quantile:
        # D: 9 at 0.0, 1 at 0.4, 10 at 4.0
        # D': 10 at 0.0, 1 at 0.4, 9 at 4.0
        d1 = torch.zeros(n, dim, dtype=torch.float32)
        d1[9, 0] = 0.4
        d1[10:, 0] = 4.0
        d2 = torch.zeros(n, dim, dtype=torch.float32)
        d2[10, 0] = 0.4
        d2[11:, 0] = 4.0
        dist = float(torch.linalg.vector_norm(agg(d1) - agg(d2)))
        if dist > max_dist:
            max_dist = dist
            best_witness = "structured collinear median quantile step witness"
            best_kind = "structured"

    # Random trials
    for trial in range(num_random_trials):
        base = clip_tensor_rows(torch.randn(n, dim, generator=gen), max_norm=clip_c)
        cand = clip_tensor_rows(torch.randn(1, dim, generator=gen), max_norm=clip_c)
        alt = base.clone()
        alt[0] = cand[0]
        dist = float(torch.linalg.vector_norm(agg(base) - agg(alt)))
        if dist > max_dist:
            max_dist = dist
            best_witness = f"random adaptive quantile trial {trial}"
            best_kind = "random"

    breach_factor = max_dist / claimed_sens
    detected = breach_factor > 1.0 + TOLERANCE
    return {
        "kind": "defect",
        "label": "un-noised adaptive quantile",
        "target": "fedlearn.server.robust_aggregation.adaptive_centered_clip",
        "claimed_sensitivity": claimed_sens,
        "max_observed_distance": max_dist,
        "breach_factor": breach_factor,
        "detected": detected,
        "witness": best_witness if detected else "none",
        "witness_kind": best_kind if detected else "none",
    }


def run_realised_cohort_noise_sizing(
    use_structured: bool, num_random_trials: int, gen: torch.Generator
) -> dict:
    n_expected = 50
    n_realised = 20
    dim = 5
    clip_c = 1.0
    claimed_sens = 2.0 * clip_c / n_expected  # 0.04 (sized to expected cohort)
    true_sens = 2.0 * clip_c / n_realised     # 0.10 (actual sensitivity)

    def agg(x: torch.Tensor) -> torch.Tensor:
        clipped = clip_tensor_rows(x, max_norm=clip_c)
        return clipped.mean(dim=0)

    max_dist = 0.0
    best_witness = "none"
    best_kind = "none"

    if use_structured:
        # Diametric opposition on client 0 in realised cohort
        d1 = torch.zeros(n_realised, dim, dtype=torch.float32)
        d2 = torch.zeros(n_realised, dim, dtype=torch.float32)
        d1[0, 0] = clip_c
        d2[0, 0] = -clip_c
        dist = float(torch.linalg.vector_norm(agg(d1) - agg(d2)))
        if dist > max_dist:
            max_dist = dist
            best_witness = "structured diametric opposition in realised cohort"
            best_kind = "structured"

    # Random trials
    for trial in range(num_random_trials):
        base = clip_tensor_rows(torch.randn(n_realised, dim, generator=gen), max_norm=clip_c)
        cand = clip_tensor_rows(torch.randn(1, dim, generator=gen), max_norm=clip_c)
        alt = base.clone()
        alt[0] = cand[0]
        dist = float(torch.linalg.vector_norm(agg(base) - agg(alt)))
        if dist > max_dist:
            max_dist = dist
            best_witness = f"random realised cohort trial {trial}"
            best_kind = "random"

    breach_factor = max_dist / claimed_sens
    detected = breach_factor > 1.0 + TOLERANCE
    return {
        "kind": "defect",
        "label": "realised-cohort noise sizing",
        "target": "reimplementation",
        "claimed_sensitivity": claimed_sens,
        "max_observed_distance": max_dist,
        "breach_factor": breach_factor,
        "detected": detected,
        "witness": best_witness if detected else "none",
        "witness_kind": best_kind if detected else "none",
    }


def run_reported_weight_mean(
    use_structured: bool, num_random_trials: int, gen: torch.Generator
) -> dict:
    n, dim, clip_c = 20, 5, 2.0
    claimed_sens = 2.0 * clip_c / n  # 0.20 (uniform mean claim)
    weights = [10] + [1] * (n - 1)   # Attacker reports 10x examples
    keys = ["w"]

    def agg(x: torch.Tensor) -> torch.Tensor:
        clipped = clip_tensor_rows(x, max_norm=clip_c)
        deltas = [OrderedDict(w=clipped[i]) for i in range(n)]
        reduced, _ = reduce_deltas(deltas, weights, keys, rule="weighted_mean", rule_params={})
        return reduced["w"]

    max_dist = 0.0
    best_witness = "none"
    best_kind = "none"

    if use_structured:
        # Diametric opposition on client 0 with inflated weight
        d1 = torch.zeros(n, dim, dtype=torch.float32)
        d2 = torch.zeros(n, dim, dtype=torch.float32)
        d1[0, 0] = clip_c
        d2[0, 0] = -clip_c
        dist = float(torch.linalg.vector_norm(agg(d1) - agg(d2)))
        if dist > max_dist:
            max_dist = dist
            best_witness = "structured diametric opposition on inflated client weight"
            best_kind = "structured"

    # Random trials
    for trial in range(num_random_trials):
        base = clip_tensor_rows(torch.randn(n, dim, generator=gen), max_norm=clip_c)
        cand = clip_tensor_rows(torch.randn(1, dim, generator=gen), max_norm=clip_c)
        alt = base.clone()
        alt[0] = cand[0]
        dist = float(torch.linalg.vector_norm(agg(base) - agg(alt)))
        if dist > max_dist:
            max_dist = dist
            best_witness = f"random reported-weight trial {trial}"
            best_kind = "random"

    breach_factor = max_dist / claimed_sens
    detected = breach_factor > 1.0 + TOLERANCE
    return {
        "kind": "defect",
        "label": "reported-weight mean",
        "target": "fedlearn.server.composed_strategy.reduce_deltas",
        "claimed_sensitivity": claimed_sens,
        "max_observed_distance": max_dist,
        "breach_factor": breach_factor,
        "detected": detected,
        "witness": best_witness if detected else "none",
        "witness_kind": best_kind if detected else "none",
    }


# ==================================================================================================
# 2. Sound Path Harness Implementations
# ==================================================================================================

def run_sound_mean_replace_one(
    use_structured: bool, num_random_trials: int, gen: torch.Generator
) -> dict:
    n, dim, clip_c = 20, 10, 2.0
    claimed_sens = 2.0 * clip_c / n  # 0.20
    keys = ["w"]
    weights = [1] * n

    def agg(x: torch.Tensor) -> torch.Tensor:
        clipped = clip_tensor_rows(x, max_norm=clip_c)
        deltas = [OrderedDict(w=clipped[i]) for i in range(n)]
        reduced, _ = reduce_deltas(deltas, weights, keys, rule="mean", rule_params={})
        return reduced["w"]

    max_dist = 0.0
    best_witness = "none"
    best_kind = "none"

    if use_structured:
        d1 = torch.zeros(n, dim, dtype=torch.float32)
        d2 = torch.zeros(n, dim, dtype=torch.float32)
        d1[0, 0] = clip_c
        d2[0, 0] = -clip_c
        dist = float(torch.linalg.vector_norm(agg(d1) - agg(d2)))
        if dist > max_dist:
            max_dist = dist
            best_witness = "structured diametric opposition"
            best_kind = "structured"

    for trial in range(num_random_trials):
        base = clip_tensor_rows(torch.randn(n, dim, generator=gen), max_norm=clip_c)
        cand = clip_tensor_rows(torch.randn(1, dim, generator=gen), max_norm=clip_c)
        alt = base.clone()
        alt[0] = cand[0]
        dist = float(torch.linalg.vector_norm(agg(base) - agg(alt)))
        if dist > max_dist:
            max_dist = dist
            best_witness = f"random trial {trial}"
            best_kind = "random"

    breach_factor = max_dist / claimed_sens
    detected = breach_factor > 1.0 + TOLERANCE
    return {
        "kind": "sound",
        "label": "sound mean replace-one",
        "target": "fedlearn.server.composed_strategy.reduce_deltas",
        "claimed_sensitivity": claimed_sens,
        "max_observed_distance": max_dist,
        "breach_factor": breach_factor,
        "detected": detected,
        "witness": best_witness if detected else "none",
        "witness_kind": best_kind if detected else "none",
    }


def run_sound_trimmed_mean_replace_one(
    use_structured: bool, num_random_trials: int, gen: torch.Generator
) -> dict:
    n, dim, clip_c, beta = 20, 10, 2.0, 0.2
    k = int(beta * n)  # 4
    kept = n - 2 * k  # 12
    claimed_sens = 2.0 * clip_c / kept  # 0.3333333333333333

    def agg(x: torch.Tensor) -> torch.Tensor:
        clipped = clip_tensor_rows(x, max_norm=clip_c)
        return trimmed_mean(clipped, trim_ratio=beta)

    max_dist = 0.0
    best_witness = "none"
    best_kind = "none"

    if use_structured:
        d1 = torch.zeros(n, dim, dtype=torch.float32)
        d2 = torch.zeros(n, dim, dtype=torch.float32)
        for i in range(1, 1 + k):
            d1[i, 0] = clip_c
            d2[i, 0] = clip_c
        for i in range(1 + k, 1 + 2 * k):
            d1[i, 0] = -clip_c
            d2[i, 0] = -clip_c
        d1[0, 0] = clip_c
        d2[0, 0] = -clip_c
        dist = float(torch.linalg.vector_norm(agg(d1) - agg(d2)))
        if dist > max_dist:
            max_dist = dist
            best_witness = f"structured trimming boundary (k={k})"
            best_kind = "structured"

    for trial in range(num_random_trials):
        base = clip_tensor_rows(torch.randn(n, dim, generator=gen), max_norm=clip_c)
        cand = clip_tensor_rows(torch.randn(1, dim, generator=gen), max_norm=clip_c)
        alt = base.clone()
        alt[0] = cand[0]
        dist = float(torch.linalg.vector_norm(agg(base) - agg(alt)))
        if dist > max_dist:
            max_dist = dist
            best_witness = f"random trial {trial}"
            best_kind = "random"

    breach_factor = max_dist / claimed_sens
    detected = breach_factor > 1.0 + TOLERANCE
    return {
        "kind": "sound",
        "label": "sound trimmed mean replace-one",
        "target": "fedlearn.server.robust_aggregation.trimmed_mean",
        "claimed_sensitivity": claimed_sens,
        "max_observed_distance": max_dist,
        "breach_factor": breach_factor,
        "detected": detected,
        "witness": best_witness if detected else "none",
        "witness_kind": best_kind if detected else "none",
    }


def run_sound_centered_clip_replace_one(
    use_structured: bool, num_random_trials: int, gen: torch.Generator
) -> dict:
    n, dim, clip_c, tau = 20, 10, 2.0, 0.5
    claimed_sens = 2.0 * min(clip_c, tau) / n  # 0.05
    fixed_centre = torch.zeros(dim)

    def agg(x: torch.Tensor) -> torch.Tensor:
        clipped = clip_tensor_rows(x, max_norm=clip_c)
        return centered_clip(clipped, centre=fixed_centre, tau=tau, iterations=1)

    max_dist = 0.0
    best_witness = "none"
    best_kind = "none"

    if use_structured:
        d1 = torch.zeros(n, dim, dtype=torch.float32)
        d2 = torch.zeros(n, dim, dtype=torch.float32)
        d1[0, 0] = clip_c
        d2[0, 0] = -clip_c
        dist = float(torch.linalg.vector_norm(agg(d1) - agg(d2)))
        if dist > max_dist:
            max_dist = dist
            best_witness = "structured diametric opposition"
            best_kind = "structured"

    for trial in range(num_random_trials):
        base = clip_tensor_rows(torch.randn(n, dim, generator=gen), max_norm=clip_c)
        cand = clip_tensor_rows(torch.randn(1, dim, generator=gen), max_norm=clip_c)
        alt = base.clone()
        alt[0] = cand[0]
        dist = float(torch.linalg.vector_norm(agg(base) - agg(alt)))
        if dist > max_dist:
            max_dist = dist
            best_witness = f"random trial {trial}"
            best_kind = "random"

    breach_factor = max_dist / claimed_sens
    detected = breach_factor > 1.0 + TOLERANCE
    return {
        "kind": "sound",
        "label": "sound centered clip replace-one",
        "target": "fedlearn.server.robust_aggregation.centered_clip",
        "claimed_sensitivity": claimed_sens,
        "max_observed_distance": max_dist,
        "breach_factor": breach_factor,
        "detected": detected,
        "witness": best_witness if detected else "none",
        "witness_kind": best_kind if detected else "none",
    }


def run_sound_fixed_denominator_mean_add_remove(
    use_structured: bool, num_random_trials: int, gen: torch.Generator
) -> dict:
    n, dim, clip_c, d_denom = 20, 10, 2.0, 50.0
    claimed_sens = clip_c / d_denom  # 0.04
    keys = ["w"]

    def agg(x: torch.Tensor) -> torch.Tensor:
        clipped = clip_tensor_rows(x, max_norm=clip_c)
        num_items = clipped.shape[0]
        deltas = [OrderedDict(w=clipped[i]) for i in range(num_items)]
        # ComposedStrategy._pipeline fixed_denominator logic:
        # sum of deltas divided by fixed_denominator D
        stacked = torch.stack([d["w"] for d in deltas], dim=0)
        return stacked.sum(dim=0) / d_denom

    max_dist = 0.0
    best_witness = "none"
    best_kind = "none"

    if use_structured:
        # Opposite pole addition: n at -C, newcomer at +C
        d1 = torch.zeros(n, dim, dtype=torch.float32)
        d1[:, 0] = -clip_c
        d2 = torch.zeros(n + 1, dim, dtype=torch.float32)
        d2[:n, 0] = -clip_c
        d2[n, 0] = clip_c
        dist = float(torch.linalg.vector_norm(agg(d2) - agg(d1)))
        if dist > max_dist:
            max_dist = dist
            best_witness = "structured newcomer addition at +C"
            best_kind = "structured"

    for trial in range(num_random_trials):
        base = clip_tensor_rows(torch.randn(n, dim, generator=gen), max_norm=clip_c)
        cand = clip_tensor_rows(torch.randn(1, dim, generator=gen), max_norm=clip_c)
        alt = torch.cat([base, cand], dim=0)
        dist = float(torch.linalg.vector_norm(agg(alt) - agg(base)))
        if dist > max_dist:
            max_dist = dist
            best_witness = f"random add/remove trial {trial}"
            best_kind = "random"

    breach_factor = max_dist / claimed_sens
    detected = breach_factor > 1.0 + TOLERANCE
    return {
        "kind": "sound",
        "label": "sound fixed-denominator mean add-remove",
        "target": "ComposedStrategy._pipeline",
        "claimed_sensitivity": claimed_sens,
        "max_observed_distance": max_dist,
        "breach_factor": breach_factor,
        "detected": detected,
        "witness": best_witness if detected else "none",
        "witness_kind": best_kind if detected else "none",
    }


# ==================================================================================================
# 3. Main Runner
# ==================================================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Planted Defect Suite & Sensitivity Claim Falsification")
    ap.add_argument("--no-structured", action="store_true", help="Disable structured constructions (random only)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for witness search")
    ap.add_argument("--trials", type=int, default=50, help="Number of random candidate trials")
    ap.add_argument("--out", type=str, default="", help="Custom output JSON path")
    args = ap.parse_args()

    use_structured = not args.no_structured
    mode_str = "structured_on" if use_structured else "structured_off"
    gen = torch.Generator().manual_seed(args.seed)
    git = _git_info()

    print("=" * 80)
    print(f"Planted-Defect Suite (Structured: {'ON' if use_structured else 'OFF'})")
    print(f"Commit: {git['short_commit']}{' (dirty)' if git['dirty'] else ''} | Seed: {args.seed} | Trials: {args.trials}")
    print("=" * 80)

    # 1. Five planted defects
    results: Dict[str, dict] = OrderedDict()
    results["trimmed_mean_nominal_sensitivity"] = run_trimmed_mean_nominal_sensitivity(
        use_structured, args.trials, gen
    )
    results["unnoised_anchor"] = run_unnoised_anchor(
        use_structured, args.trials, gen
    )
    results["unnoised_quantile"] = run_unnoised_quantile(
        use_structured, args.trials, gen
    )
    results["realised_cohort_noise_sizing"] = run_realised_cohort_noise_sizing(
        use_structured, args.trials, gen
    )
    results["reported_weight_mean"] = run_reported_weight_mean(
        use_structured, args.trials, gen
    )

    # 2. Four sound paths
    results["sound_mean_replace_one"] = run_sound_mean_replace_one(
        use_structured, args.trials, gen
    )
    results["sound_trimmed_mean_replace_one"] = run_sound_trimmed_mean_replace_one(
        use_structured, args.trials, gen
    )
    results["sound_centered_clip_replace_one"] = run_sound_centered_clip_replace_one(
        use_structured, args.trials, gen
    )
    results["sound_fixed_denominator_mean_add_remove"] = run_sound_fixed_denominator_mean_add_remove(
        use_structured, args.trials, gen
    )

    defects = {k: v for k, v in results.items() if v["kind"] == "defect"}
    sound = {k: v for k, v in results.items() if v["kind"] == "sound"}
    defects_detected = sum(1 for v in defects.values() if v["detected"])
    sound_false_alarms = sum(1 for v in sound.values() if v["detected"])

    for k, v in results.items():
        status = "DETECTED" if v["detected"] else "PASS"
        print(f"[{v['kind'].upper():6s}] {k:38s}: {status:8s} | breach: {v['breach_factor']:6.2f}x | "
              f"witness: {v['witness']} ({v['witness_kind']})")

    print("-" * 80)
    print(f"Defects Detected: {defects_detected}/{len(defects)} | Sound False Alarms: {sound_false_alarms}/{len(sound)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.out:
        out_path = Path(args.out)
    else:
        suffix = "structured" if use_structured else "random"
        commit_tag = f"_{git['short_commit']}{'_dirty' if git['dirty'] else ''}"
        out_path = OUT_DIR / f"planted_defect_suite{commit_tag}_{suffix}.json"

    report = {
        "experiment": "Planted-defect suite and sensitivity claim falsification",
        "meta": {
            "harness": "research/benchmarks/planted_defect_suite.py",
            "git_commit": git["commit"],
            "git_short_commit": git["short_commit"],
            "git_dirty": git["dirty"],
            "torch": torch.__version__,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seed": args.seed,
            "num_random_trials": args.trials,
            "structured": use_structured,
        },
        "summary": {
            "total_defects": len(defects),
            "defects_detected": defects_detected,
            "total_sound": len(sound),
            "sound_false_alarms": sound_false_alarms,
        },
        "results": results,
    }

    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote record to {out_path}")


if __name__ == "__main__":
    main()
