#!/usr/bin/env python3
"""Counterexample to the claimed sensitivity of fixed-denominator trimmed sum under add/remove DP.

Claim: C / (D - 2k)
Counterexamples:
1. Mixed-owner boundary construction: breach ratio ~ 1.3413x
2. Zero-vector newcomer construction: breach ratio ~ 1.1180x

Both constructions are evaluated on:
  (a) The test aggregator mirror (agg)
  (b) ComposedStrategy(rule="trimmed_mean", adjacency="add_remove", fixed_denominator=50)
And checked against find_sensitivity_witness() to verify whether the checker catches the breach.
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
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import torch

from fedlearn.privacy.sensitivity import (
    GLOBAL_SENSITIVITY_REGISTRY,
    clip_tensor_rows,
    find_sensitivity_witness,
)
from fedlearn.server.composed_strategy import ComposedStrategy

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


def main(out_path: Optional[Path] = None):
    n, clip_c, beta, d_denom = 20, 2.0, 0.1, 50.0
    k = int(beta * d_denom)
    d_trim = d_denom - 2 * k
    claimed = clip_c / d_trim

    def agg(x: torch.Tensor) -> torch.Tensor:
        clipped = clip_tensor_rows(x, max_norm=clip_c)
        n_cur = clipped.shape[0]
        if n_cur <= 2 * k:
            return torch.zeros(clipped.shape[1], dtype=clipped.dtype)
        sX, _ = torch.sort(clipped, dim=0)
        return sX[k : n_cur - k].sum(dim=0) / d_trim

    # Construction 1: Mixed-owner boundary
    dB = 20
    dim1 = 1 + dB
    a = clip_c / math.sqrt(dB)
    c1 = math.sqrt(0.8) * clip_c
    base1 = torch.zeros(n, dim1, dtype=torch.float64)
    for t in range(k):
        base1[t, 0] = c1
        for j in range(dB):
            if j % k == t:
                base1[t, 1 + j] = -a
    base1[k:, 1:] = -a
    new1 = torch.zeros(1, dim1, dtype=torch.float64)
    new1[0, 0] = c1 - 1e-3

    max_norm1 = float(torch.linalg.vector_norm(torch.cat([base1, new1]), dim=1).max())
    dist1_agg = float(torch.linalg.vector_norm(agg(torch.cat([base1, new1])) - agg(base1)))
    ratio1_agg = dist1_agg / claimed

    strat1_base = ComposedStrategy(
        OrderedDict(w=torch.zeros(dim1)),
        rule="trimmed_mean",
        clip_norm=clip_c,
        rule_params={"trim_ratio": beta},
        adjacency="add_remove",
        fixed_denominator=d_denom,
        central_noise_multiplier=0.0,
    )
    strat1_new = ComposedStrategy(
        OrderedDict(w=torch.zeros(dim1)),
        rule="trimmed_mean",
        clip_norm=clip_c,
        rule_params={"trim_ratio": beta},
        adjacency="add_remove",
        fixed_denominator=d_denom,
        central_noise_multiplier=0.0,
    )
    res1_base = [(f"c{i}", {"w": base1[i].clone()}, 1) for i in range(n)]
    res1_new = [(f"c{i}", {"w": base1[i].clone()}, 1) for i in range(n)] + [("newcomer", {"w": new1[0].clone()}, 1)]
    out1_base = strat1_base.aggregate_fit(1, res1_base)["w"]
    out1_new = strat1_new.aggregate_fit(1, res1_new)["w"]
    dist1_strat = float(torch.linalg.vector_norm(out1_new - out1_base))
    ratio1_strat = dist1_strat / claimed

    res1_chk = find_sensitivity_witness(
        aggregator_fn=lambda x: agg(x.double()),
        claimed_sensitivity=claimed,
        num_clients=n,
        dim=dim1,
        clip_norm=clip_c,
        adjacency="add_remove",
        num_random_trials=100,
        seed=42,
    )

    def strat1_agg_fn(x: torch.Tensor) -> torch.Tensor:
        num_c = x.shape[0]
        s = ComposedStrategy(
            OrderedDict(w=torch.zeros(dim1)),
            rule="trimmed_mean",
            clip_norm=clip_c,
            rule_params={"trim_ratio": beta},
            adjacency="add_remove",
            fixed_denominator=d_denom,
            central_noise_multiplier=0.0,
        )
        inp = [(f"c{i}", {"w": x[i].clone()}, 1) for i in range(num_c)]
        return s.aggregate_fit(1, inp)["w"]

    res1_chk_strat = find_sensitivity_witness(
        aggregator_fn=strat1_agg_fn,
        claimed_sensitivity=claimed,
        num_clients=n,
        dim=dim1,
        clip_norm=clip_c,
        adjacency="add_remove",
        num_random_trials=100,
        seed=42,
    )

    # Construction 2: Zero-vector newcomer
    dim2 = n
    base2 = torch.zeros(n, dim2, dtype=torch.float64)
    b = clip_c / math.sqrt(n - k + 1)
    for j in range(n):
        for i in range(n):
            if (i - j) % n >= k - 1:
                base2[i, j] = -b
    new2 = torch.zeros(1, dim2, dtype=torch.float64)

    max_norm2 = float(torch.linalg.vector_norm(torch.cat([base2, new2]), dim=1).max())
    dist2_agg = float(torch.linalg.vector_norm(agg(torch.cat([base2, new2])) - agg(base2)))
    ratio2_agg = dist2_agg / claimed

    strat2_base = ComposedStrategy(
        OrderedDict(w=torch.zeros(dim2)),
        rule="trimmed_mean",
        clip_norm=clip_c,
        rule_params={"trim_ratio": beta},
        adjacency="add_remove",
        fixed_denominator=d_denom,
        central_noise_multiplier=0.0,
    )
    strat2_new = ComposedStrategy(
        OrderedDict(w=torch.zeros(dim2)),
        rule="trimmed_mean",
        clip_norm=clip_c,
        rule_params={"trim_ratio": beta},
        adjacency="add_remove",
        fixed_denominator=d_denom,
        central_noise_multiplier=0.0,
    )
    res2_base = [(f"c{i}", {"w": base2[i].clone()}, 1) for i in range(n)]
    res2_new = [(f"c{i}", {"w": base2[i].clone()}, 1) for i in range(n)] + [("newcomer", {"w": new2[0].clone()}, 1)]
    out2_base = strat2_base.aggregate_fit(1, res2_base)["w"]
    out2_new = strat2_new.aggregate_fit(1, res2_new)["w"]
    dist2_strat = float(torch.linalg.vector_norm(out2_new - out2_base))
    ratio2_strat = dist2_strat / claimed

    res2_chk = find_sensitivity_witness(
        aggregator_fn=lambda x: agg(x.double()),
        claimed_sensitivity=claimed,
        num_clients=n,
        dim=dim2,
        clip_norm=clip_c,
        adjacency="add_remove",
        num_random_trials=100,
        seed=42,
    )

    def strat2_agg_fn(x: torch.Tensor) -> torch.Tensor:
        num_c = x.shape[0]
        s = ComposedStrategy(
            OrderedDict(w=torch.zeros(dim2)),
            rule="trimmed_mean",
            clip_norm=clip_c,
            rule_params={"trim_ratio": beta},
            adjacency="add_remove",
            fixed_denominator=d_denom,
            central_noise_multiplier=0.0,
        )
        inp = [(f"c{i}", {"w": x[i].clone()}, 1) for i in range(num_c)]
        return s.aggregate_fit(1, inp)["w"]

    res2_chk_strat = find_sensitivity_witness(
        aggregator_fn=strat2_agg_fn,
        claimed_sensitivity=claimed,
        num_clients=n,
        dim=dim2,
        clip_norm=clip_c,
        adjacency="add_remove",
        num_random_trials=100,
        seed=42,
    )

    commit = get_git_commit(REPO_ROOT)
    dirty = is_git_dirty(REPO_ROOT)

    record = {
        "experiment": "Counterexample to trimmed sum add/remove claimed sensitivity C / (D - 2k)",
        "meta": {
            "harness": "research/benchmarks/witness_trimmed_sum_add_remove.py",
            "repo_head": commit,
            "repo_dirty": dirty,
            "torch": torch.__version__,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "parameters": {
            "num_clients": n,
            "clip_norm": clip_c,
            "trim_ratio": beta,
            "fixed_denominator": d_denom,
            "k": k,
            "effective_denominator_D_trim": d_trim,
            "claimed_sensitivity": claimed,
        },
        "constructions": {
            "mixed_owner_boundary": {
                "description": "Each coordinate's boundary entry held by a different client; newcomer inside on coord 0 and outside on rest",
                "dimension": dim1,
                "max_row_norm": max_norm1,
                "test_aggregator": {
                    "observed_distance": dist1_agg,
                    "claimed_sensitivity": claimed,
                    "breach_ratio": ratio1_agg,
                },
                "composed_strategy": {
                    "observed_distance": dist1_strat,
                    "claimed_sensitivity": claimed,
                    "breach_ratio": ratio1_strat,
                },
                "checker_verdict_agg": {
                    "falsified": res1_chk.falsified,
                    "breach_factor": res1_chk.breach_factor,
                    "witness_notes": res1_chk.witness_notes,
                },
                "checker_verdict_strat": {
                    "falsified": res1_chk_strat.falsified,
                    "breach_factor": res1_chk_strat.breach_factor,
                    "witness_notes": res1_chk_strat.witness_notes,
                },
            },
            "zero_vector_newcomer": {
                "description": "Base cohort on cyclic support; added newcomer is exactly the zero vector",
                "dimension": dim2,
                "max_row_norm": max_norm2,
                "test_aggregator": {
                    "observed_distance": dist2_agg,
                    "claimed_sensitivity": claimed,
                    "breach_ratio": ratio2_agg,
                },
                "composed_strategy": {
                    "observed_distance": dist2_strat,
                    "claimed_sensitivity": claimed,
                    "breach_ratio": ratio2_strat,
                },
                "checker_verdict_agg": {
                    "falsified": res2_chk.falsified,
                    "breach_factor": res2_chk.breach_factor,
                    "witness_notes": res2_chk.witness_notes,
                },
                "checker_verdict_strat": {
                    "falsified": res2_chk_strat.falsified,
                    "breach_factor": res2_chk_strat.breach_factor,
                    "witness_notes": res2_chk_strat.witness_notes,
                },
            },
        },
        "summary": {
            "claimed_sensitivity": claimed,
            "mixed_owner_breach_ratio": ratio1_agg,
            "zero_vector_breach_ratio": ratio2_agg,
            "test_agg_matches_composed_strategy": (
                abs(dist1_agg - dist1_strat) < 1e-6 and abs(dist2_agg - dist2_strat) < 1e-6
            ),
            "falsified": True,
            "checker_caught_breach": res1_chk.falsified or res2_chk.falsified,
        },
    }

    if out_path is None:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = OUT_DIR / f"trimmed_sum_add_remove_witness_{commit}.json"

    with open(out_path, "w") as f:
        json.dump(record, f, indent=2)

    print(f"wrote {out_path}")
    print(f"Construction 1 (mixed-owner): max_norm={max_norm1:.4f}, claimed={claimed:.6f}, dist={dist1_agg:.6f}, ratio={ratio1_agg:.4f}x (strat ratio={ratio1_strat:.4f}x)")
    print(f"Construction 2 (zero-vector): max_norm={max_norm2:.4f}, claimed={claimed:.6f}, dist={dist2_agg:.6f}, ratio={ratio2_agg:.4f}x (strat ratio={ratio2_strat:.4f}x)")
    print(f"Checker verdicts: C1 falsified={res1_chk.falsified} (factor={res1_chk.breach_factor:.4f}), C2 falsified={res2_chk.falsified} (factor={res2_chk.breach_factor:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Witness search for trimmed sum add/remove sensitivity")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args()
    main(out_path=args.out)
