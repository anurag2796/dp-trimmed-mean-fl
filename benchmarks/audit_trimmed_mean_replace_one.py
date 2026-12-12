#!/usr/bin/env python3
"""Audit of the ('trimmed_mean', 'replace_one') sensitivity claim using the F3 checker.

Evaluates the claimed sensitivity:
    Delta_2 = 2C / (N - 2k) = 2C / (N - 2 * floor(beta * N))
across a grid of cohort sizes N, dimensions d, trim ratios beta, and clipping norms C
under replace-one adjacency using find_sensitivity_witness() with mixed-owner boundary search.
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
from typing import Optional

import torch

from fedlearn.privacy.sensitivity import (
    GLOBAL_SENSITIVITY_REGISTRY,
    clip_tensor_rows,
    find_sensitivity_witness,
)
from fedlearn.server.robust_aggregation import trimmed_mean

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = (REPO_ROOT if (REPO_ROOT / "results").exists() else REPO_ROOT / "research") / "results" / "audits"


def get_git_commit(repo_path: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def is_git_dirty(repo_path: Path) -> bool:
    try:
        res = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return bool(res)
    except Exception:
        return False


def run_audit(out_path: Optional[Path] = None):
    commit = get_git_commit(REPO_ROOT)
    dirty = is_git_dirty(REPO_ROOT)

    claim = GLOBAL_SENSITIVITY_REGISTRY.get_claim("trimmed_mean", "replace_one")
    cases = []

    cohort_sizes = [10, 20, 50, 80]
    dimensions = [5, 21, 64, 128]
    trim_ratios = [0.1, 0.2]
    clip_norms = [1.0, 2.0]
    seeds = [42, 43]

    for n in cohort_sizes:
        for beta in trim_ratios:
            k = int(beta * n)
            if 2 * k >= n:
                continue
            for d in dimensions:
                for c in clip_norms:
                    claimed = claim.compute(num_clients=n, clip_norm=c, trim_ratio=beta)

                    def agg(x: torch.Tensor) -> torch.Tensor:
                        clipped = clip_tensor_rows(x, max_norm=c)
                        return trimmed_mean(clipped, trim_ratio=beta)

                    for seed in seeds:
                        res = find_sensitivity_witness(
                            aggregator_fn=agg,
                            claimed_sensitivity=claimed,
                            num_clients=n,
                            dim=d,
                            clip_norm=c,
                            num_random_trials=50,
                            seed=seed,
                            adjacency="replace_one",
                        )

                        cases.append({
                            "num_clients": n,
                            "dimension": d,
                            "trim_ratio": beta,
                            "k": k,
                            "clip_norm": c,
                            "seed": seed,
                            "claimed_sensitivity": claimed,
                            "max_observed_distance": res.max_observed_distance,
                            "breach_factor": res.breach_factor,
                            "iterations_run": res.iterations_run,
                            "witness_notes": res.witness_notes,
                            "falsified": res.falsified,
                        })

    any_falsified = any(c["falsified"] for c in cases)
    max_breach = max(c["breach_factor"] for c in cases)

    record = {
        "experiment": "F3 sensitivity claim checker audit of ('trimmed_mean', 'replace_one')",
        "meta": {
            "harness": "research/benchmarks/audit_trimmed_mean_replace_one.py",
            "repo_head": commit,
            "repo_dirty": dirty,
            "torch": torch.__version__,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "claim": {
            "rule_name": claim.rule_name,
            "adjacency": claim.adjacency,
            "formula_latex": claim.formula_latex,
        },
        "summary": {
            "total_cases_evaluated": len(cases),
            "any_falsified": any_falsified,
            "max_breach_factor": max_breach,
            "verdict": (
                "falsified"
                if any_falsified
                else "no witness found; proof withdrawn pending derivation"
            ),
        },
        "cases": cases,
    }

    if out_path is None:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = OUT_DIR / f"trimmed_mean_replace_one_audit_{commit}.json"

    with open(out_path, "w") as f:
        json.dump(record, f, indent=2)

    print(f"wrote {out_path}")
    print(f"Evaluated {len(cases)} cases across N={cohort_sizes}, d={dimensions}, beta={trim_ratios}, C={clip_norms}")
    print(f"Verdict: {record['summary']['verdict']} (max breach factor: {max_breach:.4f}x, any falsified: {any_falsified})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit trimmed mean replace-one sensitivity claim")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args()
    run_audit(out_path=args.out)
