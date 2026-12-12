#!/usr/bin/env python3
"""Does ``ComposedStrategy`` size its noise to the estimator it actually runs?

For each configuration the probe builds two neighbouring cohorts, takes the strategy's own
noise-free aggregate of each (``preview``), and compares the L2 distance between them with the
sensitivity the strategy multiplies its noise by (``_sensitivity``). A ratio above 1 means the
accounted epsilon does not describe the run. A configuration the constructor refuses, or a round
it refuses to release, is recorded as refused.

Deterministic: no randomness is used. Cohorts are axis-aligned vectors at the clip bound.

Run against the working tree:
    PYTHONPATH=framework/src python research/benchmarks/probe_composed_strategy_noise_sizing.py
Run against a commit (source extracted with ``git archive <commit> framework/src``):
    PYTHONPATH=<extracted>/framework/src python ... --source-label <commit>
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
import os
import subprocess
import time
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from fedlearn.server.composed_strategy import ComposedStrategy
from fedlearn.simulation.federation import SimulatedFederation

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = (REPO_ROOT if (REPO_ROOT / "results").exists() else REPO_ROOT / "research") / "results" / "audits"
DIM, CLIP = 4, 1.0


def _global():
    return OrderedDict(w=torch.zeros(DIM))


def _cohort(items):
    out = []
    for i, item in enumerate(items):
        if isinstance(item, (int, float)):
            v = torch.zeros(DIM)
            v[0] = float(item)
        elif isinstance(item, torch.Tensor):
            v = item.clone().detach().float()
        elif isinstance(item, (list, tuple)):
            v = torch.tensor(item, dtype=torch.float32)
        else:
            raise TypeError(f"Unsupported cohort item: {type(item)}")
        out.append((f"c{i}", OrderedDict(w=v), 1))
    return out


def _gap(strategy, a, b) -> float:
    return float(torch.linalg.vector_norm(strategy.preview(_cohort(a))["w"] - strategy.preview(_cohort(b))["w"]))


def _probe(name, kwargs, pairs, what):
    """``pairs``: list of (label, cohort_a, cohort_b, n_for_sensitivity)."""
    row = {"case": name, "what": what, "constructor_arguments": {k: v for k, v in kwargs.items()}}
    def build():
        return ComposedStrategy(_global(), clip_norm=CLIP, central_noise_multiplier=1.0, noise_seed=1, **kwargs)

    try:
        s = build()
    except ValueError as exc:
        row.update(outcome="refused_by_constructor", message=str(exc))
        return row
    cells = []
    for label, a, b, n in pairs:
        # A release moves the strategy's global model, so the refusal check uses its own instance
        # and the distance below is measured on one that has released nothing.
        trial = build()
        if trial.aggregate_fit(0, _cohort(a)) is None:
            cells.append({"neighbours": label, "outcome": "round_refused",
                          "message": trial.last_round_stats.get("message")})
            continue
        sized, moved = float(s._sensitivity(n)), _gap(s, a, b)
        cells.append({"neighbours": label, "outcome": "released", "noise_sized_to": sized,
                      "aggregate_moved_by": moved, "ratio": moved / sized})
    row.update(outcome="accepted", cells=cells)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-label", default="", help="label for the framework source under test")
    args = ap.parse_args()
    warnings.simplefilter("ignore")

    def add_one(n, k=0):  # n clients (k of them at +C, the rest at -C), then one more at +C
        base = [-CLIP] * (n - k) + [CLIP] * k
        return (f"{n} reporting, one client at +C added", base, base + [CLIP], n)

    def replace_one(n, k=0):
        if k == 0:
            return (f"{n} reporting, one client moved from +C to -C", [CLIP] + [0.0] * (n - 1),
                    [-CLIP] + [0.0] * (n - 1), n)
        base = [-CLIP] * k + [0.0] * (n - 2 * k - 1) + [CLIP] * (k + 1)
        alt = [-CLIP] * (k + 1) + [0.0] * (n - 2 * k - 1) + [CLIP] * k
        return (f"{n} reporting, trimming boundary (one client moved from +C to -C across window, k={k})", base, alt, n)

    def mixed_owner_add_one(n, d=DIM, c=CLIP):
        base = []
        for i in range(n):
            v = torch.zeros(d)
            coord = i % d
            sign = 1.0 if (i // d) % 2 == 0 else -1.0
            v[coord] = sign * c
            base.append(v)
        newcomer = torch.full((d,), c / math.sqrt(d))
        return (f"{n} reporting, mixed-owner neighbour (multi-coordinate newcomer added)", base, base + [newcomer], n)

    def mixed_owner_replace_one(n, d=DIM, c=CLIP):
        base = []
        for i in range(n):
            v = torch.zeros(d)
            coord = i % d
            v[coord] = c
            base.append(v)
        alt = [v.clone() for v in base]
        alt[0] = torch.full((d,), -c / math.sqrt(d))
        return (f"{n} reporting, mixed-owner neighbour (client 0 moved multi-coordinate)", base, alt, n)

    rows = [
        _probe("add_remove_mean_no_fixed_denominator", {"rule": "mean", "adjacency": "add_remove"},
               [add_one(20)], "mean over the reporting cohort under add/remove adjacency"),
        _probe("add_remove_trimmed_mean_no_fixed_denominator",
               {"rule": "trimmed_mean", "rule_params": {"trim_ratio": 0.2}, "adjacency": "add_remove"},
               [add_one(20, 4)], "trimmed mean over the reporting cohort under add/remove adjacency"),
        _probe("fixed_denominator_trimmed_mean",
               {"rule": "trimmed_mean", "rule_params": {"trim_ratio": 0.2}, "adjacency": "add_remove",
                "fixed_denominator": 50.0},
               [add_one(50, 10), add_one(40, 8), add_one(35, 7)],
               "noise sized to C/D while the trimmed mean divides by the clients kept"),
        _probe("fixed_denominator_centered_clip",
               {"rule": "centered_clip", "rule_params": {"tau": 0.5, "iterations": 1}, "adjacency": "add_remove",
                "fixed_denominator": 50.0},
               [add_one(50), add_one(35), mixed_owner_add_one(50), mixed_owner_add_one(35)],
               "noise sized to tau/D while centred clipping divides by the reporting cohort"),
        _probe("fixed_denominator_mean_add_remove",
               {"rule": "mean", "adjacency": "add_remove", "fixed_denominator": 50.0},
               [add_one(35), add_one(50), add_one(66), mixed_owner_add_one(50)], "the admitted Poisson path"),
        _probe("fixed_denominator_mean_add_remove_fractional_d",
               {"rule": "mean", "adjacency": "add_remove", "fixed_denominator": 12.5},
               [add_one(10), add_one(12), mixed_owner_add_one(10)], "the admitted Poisson path with non-integer D=12.5"),
        _probe("public_cohort_larger_than_reporting_cohort",
               {"rule": "mean", "adjacency": "replace_one", "public_cohort": 100},
               [replace_one(8)], "noise sized to 2C/public_cohort, mean over the 8 that reported"),
        _probe("public_cohort_equal_to_reporting_cohort",
               {"rule": "mean", "adjacency": "replace_one", "public_cohort": 8},
               [replace_one(8), mixed_owner_replace_one(8)], "the admitted use of public_cohort"),
        _probe("public_cohort_trimmed_mean",
               {"rule": "trimmed_mean", "rule_params": {"trim_ratio": 0.2}, "adjacency": "replace_one",
                "public_cohort": 10},
               [replace_one(10, 2), mixed_owner_replace_one(10)], "the admitted robust rule under replace_one adjacency"),
    ]

    # Poisson sampling in the simulator: what happens when no client is drawn.
    class _Stub:  # only the attributes _select_cohort reads
        sampling_mode = "poisson"

        def __init__(self, n, q):
            self.num_clients, self.sampling_rate, self.clients_per_round = n, q, max(1, int(n * q))

    sampling = []
    if "sampling_mode" in SimulatedFederation.__init__.__code__.co_varnames:
        for n, q in ((20, 0.05), (100, 0.01), (1000, 0.05)):
            rng = np.random.default_rng(0)
            sizes = np.array([len(SimulatedFederation._select_cohort(_Stub(n, q), rng)) for _ in range(20000)])
            sampling.append({"num_clients": n, "q": q, "expected_cohort": n * q,
                             "probability_of_empty_cohort": (1 - q) ** n,
                             "empty_cohorts_returned_in_20000_draws": int((sizes == 0).sum()),
                             "mean_cohort_returned": float(sizes.mean())})

    def git(*a):
        try:
            return subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return "unknown"

    commit, dirty = git("rev-parse", "--short", "HEAD"), bool(git("status", "--porcelain"))
    label = args.source_label or f"{commit}{'_dirty' if dirty else ''}"
    report = {
        "experiment": "ComposedStrategy: sensitivity used for noise vs distance between neighbouring noise-free aggregates",
        "meta": {"harness": "research/benchmarks/probe_composed_strategy_noise_sizing.py", "source_under_test": label,
                 "repo_head": commit, "repo_dirty": dirty, "torch": torch.__version__, "clip_norm": CLIP,
                 "dimension": DIM, "noise_multiplier": 1.0, "randomness": "none (deterministic cohorts)",
                 "fedlearn_module": str(Path(ComposedStrategy.__module__.replace(".", "/"))),
                 "fedlearn_file": os.path.relpath(__import__("fedlearn").__file__, REPO_ROOT),
                 "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
        "cases": rows, "poisson_empty_cohort": sampling,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"composed_strategy_noise_sizing_{label}.json"
    if out.exists():
        out = OUT_DIR / f"composed_strategy_noise_sizing_{label}_{time.strftime('%Y%m%dT%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    for r in rows:
        if r["outcome"] != "accepted":
            print(f"{r['case']}: REFUSED by constructor")
            continue
        for c in r["cells"]:
            tail = (f"sized {c['noise_sized_to']:.5f}, moved {c['aggregate_moved_by']:.5f}, ratio {c['ratio']:.2f}x"
                    if c["outcome"] == "released" else "ROUND REFUSED")
            print(f"{r['case']} [{c['neighbours']}]: {tail}")
    for srow in sampling:
        print(f"poisson N={srow['num_clients']} q={srow['q']}: mean cohort {srow['mean_cohort_returned']:.3f} "
              f"(expected {srow['expected_cohort']}), empty returned {srow['empty_cohorts_returned_in_20000_draws']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
