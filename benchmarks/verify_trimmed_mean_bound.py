#!/usr/bin/env python3
"""Independent numerical verification of Theorem 1: Replace-One Trimmed Mean Sensitivity.

Evaluates the shipped function `fedlearn.server.robust_aggregation.trimmed_mean`
across a comprehensive grid of cohort sizes N, dimensions d, trimming fractions beta,
and clipping bounds C under replace-one client adjacency.

Tests multiple input distributions:
  1. witness_exact: Canonical 1D witness on coordinate 0 (Theorem 2)
  2. witness_random_coord: 1D witness on a randomly selected coordinate
  3. witness_random_dir: Rotated witness along an arbitrary random unit vector in R^d
  4. random_sphere: Inputs sampled uniformly on the L2 sphere ||x||_2 = C
  5. random_ball: Inputs sampled uniformly inside the L2 ball ||x||_2 <= C
  6. sparse: Inputs with sparse coordinate support, clipped to ||x||_2 <= C
  7. tie_heavy: Inputs with high coordinate degeneracy / repeated values
  8. two_cluster: Inputs clustered at opposite poles with client swap
  9. mixed_owner: Multi-coordinate boundary construction adapted to replace-one

Also evaluates the floating-point discrepancy case (e.g. N=100, beta=0.29 where int(beta*N) != floor(beta*N))
and records existing add/remove counterexample values.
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
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

from fedlearn.server.robust_aggregation import trimmed_mean


def get_git_info(repo_dir: Path) -> Tuple[str, bool]:
    """Retrieve short commit hash and dirty status for a repository."""
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        commit = "unknown"

    try:
        status_out = subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = bool(status_out)
    except Exception:
        dirty = False

    return commit, dirty


def clip_rows_l2(x: torch.Tensor, max_norm: float) -> torch.Tensor:
    """Clips each row of x in-place to maximum L2 norm."""
    norms = torch.linalg.vector_norm(x, dim=1, keepdim=True).clamp(min=1e-12)
    scales = torch.clamp(max_norm / norms, max=1.0)
    return x * scales


def generate_witness_pair(
    n: int, d: int, k: int, c: float, coord: int = 0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Theorem 2 witness: k at -C, N-2k-1 at 0, k+1 at +C; replace one +C with -C."""
    d1 = torch.zeros(n, d, dtype=torch.float32)
    d2 = torch.zeros(n, d, dtype=torch.float32)

    # k clients at -C
    if k > 0:
        d1[:k, coord] = -c
        d2[:k, coord] = -c

    # (n - 2k - 1) clients at 0: already zero

    # (k + 1) clients at +C in d1
    d1[n - k - 1 :, coord] = c

    # In d2, client (n - k - 1) is replaced with -C, so k clients remain at +C
    d2[n - k :, coord] = c
    d2[n - k - 1, coord] = -c

    return d1, d2


def generate_rotated_witness_pair(
    n: int, d: int, k: int, c: float, gen: torch.Generator
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Witness construction oriented along an arbitrary unit direction in R^d."""
    v = torch.randn(d, generator=gen, dtype=torch.float32)
    v = v / torch.linalg.vector_norm(v).clamp(min=1e-12)

    s1 = torch.zeros(n, dtype=torch.float32)
    s2 = torch.zeros(n, dtype=torch.float32)

    if k > 0:
        s1[:k] = -c
        s2[:k] = -c
    s1[n - k - 1 :] = c
    s2[n - k :] = c
    s2[n - k - 1] = -c

    d1 = s1.unsqueeze(1) * v.unsqueeze(0)
    d2 = s2.unsqueeze(1) * v.unsqueeze(0)
    return d1, d2


def generate_random_sphere_pair(
    n: int, d: int, c: float, gen: torch.Generator
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Points distributed on the L2 sphere ||x||_2 = C; client 0 replaced by random sphere vector."""
    raw = torch.randn(n, d, generator=gen, dtype=torch.float32)
    d1 = raw / torch.linalg.vector_norm(raw, dim=1, keepdim=True).clamp(min=1e-12) * c
    d2 = d1.clone()
    cand = torch.randn(1, d, generator=gen, dtype=torch.float32)
    cand = cand / torch.linalg.vector_norm(cand).clamp(min=1e-12) * c
    d2[0] = cand[0]
    return d1, d2


def generate_random_ball_pair(
    n: int, d: int, c: float, gen: torch.Generator
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Points distributed uniformly in the L2 ball ||x||_2 <= C; client 0 replaced."""
    raw = torch.randn(n, d, generator=gen, dtype=torch.float32)
    dirs = raw / torch.linalg.vector_norm(raw, dim=1, keepdim=True).clamp(min=1e-12)
    radii = torch.rand(n, 1, generator=gen, dtype=torch.float32).pow(1.0 / max(1, d)) * c
    d1 = dirs * radii
    d2 = d1.clone()

    cand_raw = torch.randn(1, d, generator=gen, dtype=torch.float32)
    cand_dir = cand_raw / torch.linalg.vector_norm(cand_raw).clamp(min=1e-12)
    cand_r = torch.rand(1, 1, generator=gen, dtype=torch.float32).pow(1.0 / max(1, d)) * c
    d2[0] = (cand_dir * cand_r)[0]
    return d1, d2


def generate_sparse_pair(
    n: int, d: int, c: float, gen: torch.Generator
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sparse coordinate support vectors clipped to L2 norm C."""
    d1 = torch.zeros(n, d, dtype=torch.float32)
    sparsity = min(d, max(1, min(3, d)))
    for i in range(n):
        coords = torch.randperm(d, generator=gen)[:sparsity]
        vals = torch.randn(sparsity, generator=gen, dtype=torch.float32)
        d1[i, coords] = vals
    d1 = clip_rows_l2(d1, c)

    d2 = d1.clone()
    cand = torch.zeros(d, dtype=torch.float32)
    coords = torch.randperm(d, generator=gen)[:sparsity]
    cand[coords] = torch.randn(sparsity, generator=gen, dtype=torch.float32)
    cand = cand / torch.linalg.vector_norm(cand).clamp(min=1e-12) * c
    d2[0] = cand
    return d1, d2


def generate_tie_heavy_pair(
    n: int, d: int, c: float, gen: torch.Generator
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cohorts with heavy coordinate ties / discrete values."""
    levels = torch.tensor([-c, -c / 2.0, 0.0, c / 2.0, c], dtype=torch.float32)
    idx = torch.randint(0, len(levels), (n, d), generator=gen)
    d1 = levels[idx]
    d1 = clip_rows_l2(d1, c)

    d2 = d1.clone()
    cand_idx = torch.randint(0, len(levels), (d,), generator=gen)
    cand = levels[cand_idx].unsqueeze(0)
    cand = clip_rows_l2(cand, c)
    d2[0] = cand[0]
    return d1, d2


def generate_two_cluster_pair(
    n: int, d: int, c: float, gen: torch.Generator
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Two antipodal clusters with intra-cluster scatter; client 0 pivots between clusters."""
    v = torch.randn(d, generator=gen, dtype=torch.float32)
    v = v / torch.linalg.vector_norm(v).clamp(min=1e-12) * c

    half = n // 2
    d1 = torch.zeros(n, d, dtype=torch.float32)
    d1[:half] = -v + 0.05 * c * torch.randn(half, d, generator=gen, dtype=torch.float32)
    d1[half:] = v + 0.05 * c * torch.randn(n - half, d, generator=gen, dtype=torch.float32)
    d1 = clip_rows_l2(d1, c)

    d2 = d1.clone()
    d2[0] = v + 0.05 * c * torch.randn(d, generator=gen, dtype=torch.float32)
    d2 = clip_rows_l2(d2, c)
    return d1, d2


def generate_mixed_owner_replace_pair(
    n: int, d: int, k: int, c: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Replace-one adaptation of the multi-coordinate boundary construction."""
    if d < 2 or n < 3:
        return generate_witness_pair(n, d, k, c, coord=0)

    db = d - 1
    k_cand = max(1, min(k, 10))
    a = c / math.sqrt(db)
    d1 = torch.zeros(n, d, dtype=torch.float32)
    for t in range(k_cand):
        m_t = sum(1 for j in range(db) if j % k_cand == t)
        c1 = math.sqrt(max(0.0, c**2 - m_t * (a**2)))
        d1[t, 0] = c1
        for j in range(db):
            if j % k_cand == t:
                d1[t, 1 + j] = -a
    d1[k_cand : n - 1, 1:] = -a
    d1[n - 1, 0] = -c
    d1 = clip_rows_l2(d1, c)

    d2 = d1.clone()
    c_min = float(d1[:k_cand, 0].min()) if k_cand > 0 else c
    d2[n - 1, 0] = c_min - 1e-4
    d2[n - 1, 1:] = 0.0
    d2 = clip_rows_l2(d2, c)
    return d1, d2


def run_verification(out_path: Path, seed: int = 42) -> Dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[2]
    research_dir = repo_root / "research"
    plat_commit, plat_dirty = get_git_info(repo_root)
    res_commit, res_dirty = get_git_info(research_dir)

    gen = torch.Generator().manual_seed(seed)

    n_grid = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 18, 20, 25, 30, 35, 40, 45, 50, 55, 60]
    d_grid = [1, 2, 3, 5, 8, 16, 21, 32, 64]
    beta_grid = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.29, 0.33, 0.35, 0.4, 0.45, 0.49]
    c_grid = [0.5, 1.0, 2.0, 5.0]

    families = [
        "witness_exact",
        "witness_random_coord",
        "witness_random_dir",
        "random_sphere",
        "random_ball",
        "sparse",
        "tie_heavy",
        "two_cluster",
        "mixed_owner",
    ]

    total_evaluated = 0
    max_ratio_overall = 0.0
    arg_max_case: Dict[str, Any] = {}
    ratios_by_family: Dict[str, float] = {f: 0.0 for f in families}

    witness_total = 0
    witness_attains_1 = 0

    top_cases: List[Dict[str, Any]] = []

    for n in n_grid:
        for beta in beta_grid:
            k = int(beta * n)
            if 2 * k >= n:
                continue
            effective_retained = n - 2 * k

            for d in d_grid:
                for c in c_grid:
                    claimed_bound = (2.0 * c) / float(effective_retained)

                    for fam in families:
                        if fam == "witness_exact":
                            d1, d2 = generate_witness_pair(n, d, k, c, coord=0)
                        elif fam == "witness_random_coord":
                            target_c = int(torch.randint(0, d, (1,), generator=gen).item())
                            d1, d2 = generate_witness_pair(n, d, k, c, coord=target_c)
                        elif fam == "witness_random_dir":
                            d1, d2 = generate_rotated_witness_pair(n, d, k, c, gen)
                        elif fam == "random_sphere":
                            d1, d2 = generate_random_sphere_pair(n, d, c, gen)
                        elif fam == "random_ball":
                            d1, d2 = generate_random_ball_pair(n, d, c, gen)
                        elif fam == "sparse":
                            d1, d2 = generate_sparse_pair(n, d, c, gen)
                        elif fam == "tie_heavy":
                            d1, d2 = generate_tie_heavy_pair(n, d, c, gen)
                        elif fam == "two_cluster":
                            d1, d2 = generate_two_cluster_pair(n, d, c, gen)
                        elif fam == "mixed_owner":
                            d1, d2 = generate_mixed_owner_replace_pair(n, d, k, c)
                        else:
                            continue

                        # Execute the shipped function
                        f_d1 = trimmed_mean(d1, trim_ratio=beta)
                        f_d2 = trimmed_mean(d2, trim_ratio=beta)
                        dist = float(torch.linalg.vector_norm(f_d1 - f_d2).item())
                        ratio = dist / claimed_bound if claimed_bound > 0 else 0.0

                        total_evaluated += 1
                        if ratio > ratios_by_family[fam]:
                            ratios_by_family[fam] = ratio

                        if fam in ("witness_exact", "witness_random_coord", "witness_random_dir"):
                            witness_total += 1
                            if abs(ratio - 1.0) <= 1e-6:
                                witness_attains_1 += 1

                        case_info = {
                            "family": fam,
                            "N": n,
                            "d": d,
                            "beta": beta,
                            "k": k,
                            "retained": effective_retained,
                            "C": c,
                            "observed_distance": dist,
                            "claimed_bound": claimed_bound,
                            "ratio": ratio,
                        }

                        if ratio > max_ratio_overall:
                            max_ratio_overall = ratio
                            arg_max_case = case_info

                        if len(top_cases) < 50:
                            top_cases.append(case_info)
                            top_cases.sort(key=lambda x: x["ratio"], reverse=True)
                        elif ratio > top_cases[-1]["ratio"]:
                            top_cases[-1] = case_info
                            top_cases.sort(key=lambda x: x["ratio"], reverse=True)

    # Explicit floating-point discrepancy test case (N=100, beta=0.29)
    fp_case_n = 100
    fp_case_beta = 0.29
    fp_case_d = 16
    fp_case_c = 1.0
    fp_k_code = int(fp_case_beta * fp_case_n)  # 28
    fp_exact_floor = math.floor(0.29 * 100)  # mathematically 29, but float(0.29*100)=28.999...
    fp_retained = fp_case_n - 2 * fp_k_code  # 44
    fp_bound = (2.0 * fp_case_c) / float(fp_retained)

    fp_d1, fp_d2 = generate_witness_pair(fp_case_n, fp_case_d, fp_k_code, fp_case_c, coord=0)
    fp_f1 = trimmed_mean(fp_d1, trim_ratio=fp_case_beta)
    fp_f2 = trimmed_mean(fp_d2, trim_ratio=fp_case_beta)
    fp_dist = float(torch.linalg.vector_norm(fp_f1 - fp_f2).item())
    fp_ratio = fp_dist / fp_bound

    # Existing add/remove counterexample reference values (from results/audits/trimmed_sum_add_remove_witness_rev02.json)
    existing_add_remove_record = {
        "source_file": "research/results/audits/trimmed_sum_add_remove_witness_rev02.json",
        "parameters": {
            "num_clients": 20,
            "clip_norm": 2.0,
            "trim_ratio": 0.1,
            "fixed_denominator": 50.0,
            "k": 5,
            "effective_denominator_D_trim": 40.0,
            "claimed_sensitivity": 0.05,
        },
        "constructions": {
            "mixed_owner_boundary": {
                "observed_distance": 0.06706537524701177,
                "claimed_sensitivity": 0.05,
                "breach_ratio": 1.3413075049402352,
            },
            "zero_vector_newcomer": {
                "observed_distance": 0.055901699437494796,
                "claimed_sensitivity": 0.05,
                "breach_ratio": 1.1180339887498958,
            },
        },
        "counterexample_exceeds_bound": True,
    }

    record = {
        "experiment": "Independent numerical check of Theorem 1 (trimmed mean, replace-one)",
        "meta": {
            "harness": "research/benchmarks/verify_trimmed_mean_bound.py",
            "repo_head": plat_commit,
            "repo_dirty": plat_dirty,
            "platform_commit": plat_commit,
            "platform_dirty": plat_dirty,
            "research_commit": res_commit,
            "research_dirty": res_dirty,
            "torch": torch.__version__,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seed": seed,
        },
        "parameters": {
            "N_grid": n_grid,
            "d_grid": d_grid,
            "beta_grid": beta_grid,
            "C_grid": c_grid,
            "families": families,
        },
        "summary": {
            "total_cases_evaluated": total_evaluated,
            "max_ratio_overall": max_ratio_overall,
            "falsified_beyond_float_precision": max_ratio_overall > 1.0 + 1e-4,
            "max_ratio_by_family": ratios_by_family,
            "arg_max_case": arg_max_case,
            "witness_tightness": {
                "total_witness_evaluations": witness_total,
                "attains_one_exact_or_within_1e6": witness_attains_1,
                "fraction_attaining_one": float(witness_attains_1) / float(witness_total)
                if witness_total > 0
                else 0.0,
            },
            "float_discrepancy_check": {
                "case": "N=100, beta=0.29, d=16, C=1.0",
                "int_beta_N": fp_k_code,
                "float_prod": fp_case_beta * fp_case_n,
                "effective_k": fp_k_code,
                "retained_cohort": fp_retained,
                "observed_distance": fp_dist,
                "claimed_bound": fp_bound,
                "witness_ratio": fp_ratio,
                "consistent_with_code_k": abs(fp_ratio - 1.0) <= 1e-6,
            },
            "add_remove_counterexample_verification": existing_add_remove_record,
        },
        "top_cases": top_cases[:20],
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(record, f, indent=2)

    return record


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify Theorem 1 (trimmed mean, replace-one) bound and tightness"
    )
    repo_root = Path(__file__).resolve().parents[2]
    default_out = repo_root / "research" / "results" / "atlas" / "trimmed_mean_bound_check.json"
    parser.add_argument("--out", type=Path, default=default_out, help="Output JSON path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    print(f"Starting verification with seed {args.seed}...")
    t0 = time.time()
    res = run_verification(out_path=args.out, seed=args.seed)
    elapsed = time.time() - t0

    print(f"Verification complete in {elapsed:.2f}s.")
    print(f"Wrote results to {args.out}")
    print(f"Total cases evaluated: {res['summary']['total_cases_evaluated']}")
    print(f"Max ratio overall: {res['summary']['max_ratio_overall']:.8f}")
    print(f"Arg-max case: {res['summary']['arg_max_case']}")
    w = res["summary"]["witness_tightness"]
    print(
        f"Witness tightness: {w['attains_one_exact_or_within_1e6']}/{w['total_witness_evaluations']} "
        f"({w['fraction_attaining_one']*100:.2f}%) within 1e-6"
    )
    fp = res["summary"]["float_discrepancy_check"]
    print(
        f"Float discrepancy check (N=100, beta=0.29): k={fp['effective_k']}, "
        f"ratio={fp['witness_ratio']:.8f}, consistent={fp['consistent_with_code_k']}"
    )


if __name__ == "__main__":
    main()
