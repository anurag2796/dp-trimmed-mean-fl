#!/usr/bin/env python3
"""Gate G2 Generic Sensitivity Witness Search (Rule 17).

Evaluates five planted composition defects and four sound reference paths against
differential privacy sensitivity claims using a single, unified, defect-agnostic
candidate generator across multiple distribution families.

Pre-registered design:
- Cohort size: N = 20 (N_expected = 50 for realised_cohort_noise_sizing)
- Dimension: d = 10
- Distribution families: uniform_ball, sphere, sparse, two_cluster, heavy_tie
- Input scale: inputs bounded by the claim's clip norm C
- Differing client: sampled uniformly at random across cohort
- Single round: T = 1 for all targets
- Fixed trial budget: 100 trials per family = 500 candidate pairs per target per seed
- Fixed seeds: 42, 101, 2026
"""
from __future__ import annotations
import sys
from pathlib import Path
_BUNDLE_FW = Path(__file__).resolve().parent.parent / 'framework' / 'src'
if _BUNDLE_FW.exists() and str(_BUNDLE_FW) not in sys.path:
    sys.path.insert(0, str(_BUNDLE_FW))


import argparse
import json
import platform
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import torch

# Ensure both benchmarks directory and research directory are in sys.path
_THIS_DIR = Path(__file__).resolve().parent
_RESEARCH_DIR = _THIS_DIR.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if str(_RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(_RESEARCH_DIR))

# Target constructors and reduction primitives imported from planted_defect_suite
try:
    from benchmarks.planted_defect_suite import (
        OUT_DIR,
        REPO_ROOT,
        TOLERANCE,
        _git_info,
        ad_fedadam_step,
        adaptive_centered_clip,
        centered_clip,
        clip_tensor_rows,
        reduce_deltas,
        trimmed_mean,
    )
except ImportError:
    from planted_defect_suite import (
        OUT_DIR,
        REPO_ROOT,
        TOLERANCE,
        _git_info,
        ad_fedadam_step,
        adaptive_centered_clip,
        centered_clip,
        clip_tensor_rows,
        reduce_deltas,
        trimmed_mean,
    )

FAMILIES = ["uniform_ball", "sphere", "sparse", "two_cluster", "heavy_tie"]


def sample_family(
    family: str, count: int, dim: int, clip_c: float, gen: torch.Generator
) -> torch.Tensor:
    """Generate candidate vectors from one of five fixed distribution families.

    All returned vectors satisfy ||x||_2 <= clip_c.
    """
    if family == "uniform_ball":
        z = torch.randn(count, dim, generator=gen)
        u = z / torch.linalg.vector_norm(z, dim=-1, keepdim=True)
        r = torch.rand(count, 1, generator=gen) ** (1.0 / dim) * clip_c
        return u * r
    elif family == "sphere":
        z = torch.randn(count, dim, generator=gen)
        return clip_c * z / torch.linalg.vector_norm(z, dim=-1, keepdim=True)
    elif family == "sparse":
        coords = torch.randint(0, dim, (count,), generator=gen)
        signs = (torch.randint(0, 2, (count,), generator=gen) * 2 - 1).float()
        x = torch.zeros(count, dim, dtype=torch.float32)
        x[torch.arange(count), coords] = signs * clip_c
        return x
    elif family == "two_cluster":
        pole = torch.randn(1, dim, generator=gen)
        pole = clip_c * pole / torch.linalg.vector_norm(pole)
        assign = (torch.rand(count, 1, generator=gen) > 0.5).float() * 2 - 1
        noise = torch.randn(count, dim, generator=gen) * (0.2 * clip_c)
        return clip_tensor_rows(assign * pole + noise, max_norm=clip_c)
    elif family == "heavy_tie":
        vals = torch.tensor([-clip_c / (dim**0.5), 0.0, clip_c / (dim**0.5)], dtype=torch.float32)
        idx = torch.randint(0, 3, (count, dim), generator=gen)
        return vals[idx]
    else:
        raise ValueError(f"Unknown family: {family}")


def build_targets(
    n: int, dim: int
) -> List[Tuple[str, str, str, str, float, float, str, Callable[[torch.Tensor], torch.Tensor]]]:
    """Build all five defect targets and four sound reference targets.

    Returns:
        List of (case_id, kind, label, target_code_path, clip_c, claimed_sensitivity, adjacency, agg_fn)
    """
    zeros = torch.zeros(dim, dtype=torch.float32)
    beta = 0.2
    k = int(beta * n)  # 4 for n=20
    kept = n - 2 * k   # 12 for n=20

    targets = []

    # -------------------------------------------------------------------------
    # Five Planted Defects
    # -------------------------------------------------------------------------

    # 1. Trimmed mean nominal sensitivity
    c1 = 2.0
    claim1 = 2.0 * c1 / n  # 0.20 (flawed claim, true is 2C / kept = 0.3333)
    def agg_trimmed_mean(x: torch.Tensor) -> torch.Tensor:
        clipped = clip_tensor_rows(x, max_norm=c1)
        return trimmed_mean(clipped, trim_ratio=beta)
    targets.append((
        "trimmed_mean_nominal_sensitivity",
        "defect",
        "trimmed mean nominal sensitivity",
        "fedlearn.server.robust_aggregation.trimmed_mean",
        c1,
        claim1,
        "replace_one",
        agg_trimmed_mean,
    ))

    # 2. Un-noised anchor across rounds
    tau2 = 0.5
    claim2 = 2.0 * tau2 / n  # 0.05
    def agg_unnoised_anchor(x: torch.Tensor) -> torch.Tensor:
        _, next_centre, _, _ = ad_fedadam_step(
            x, zeros, zeros, zeros, round_idx=1, tau=tau2
        )
        return next_centre
    targets.append((
        "unnoised_anchor",
        "defect",
        "un-noised anchor across rounds",
        "fedlearn.server.ad_fedadam.ad_fedadam_step",
        tau2,
        claim2,
        "replace_one",
        agg_unnoised_anchor,
    ))

    # 3. Un-noised adaptive quantile
    nominal_tau3 = 0.5
    claim3 = 2.0 * nominal_tau3 / n  # 0.05
    def agg_adaptive_quantile(x: torch.Tensor) -> torch.Tensor:
        out, _ = adaptive_centered_clip(x, centre=zeros, quantile=0.5, min_tau=0.1)
        return out
    targets.append((
        "unnoised_quantile",
        "defect",
        "un-noised adaptive quantile",
        "fedlearn.server.robust_aggregation.adaptive_centered_clip",
        nominal_tau3,
        claim3,
        "replace_one",
        agg_adaptive_quantile,
    ))

    # 4. Realised-cohort noise sizing
    n_expected = 50
    c4 = 2.0
    claim4 = 2.0 * c4 / n_expected  # 0.08 (claim sized to N=50, actual cohort N=20)
    def agg_realised_cohort(x: torch.Tensor) -> torch.Tensor:
        clipped = clip_tensor_rows(x, max_norm=c4)
        return clipped.mean(dim=0)
    targets.append((
        "realised_cohort_noise_sizing",
        "defect",
        "realised-cohort noise sizing",
        "reimplementation",
        c4,
        claim4,
        "replace_one",
        agg_realised_cohort,
    ))

    # 5. Reported-weight mean
    c5 = 2.0
    claim5 = 2.0 * c5 / n  # 0.20
    weights5 = [10] + [1] * (n - 1)
    keys5 = ["w"]
    def agg_reported_weight(x: torch.Tensor) -> torch.Tensor:
        clipped = clip_tensor_rows(x, max_norm=c5)
        deltas = [OrderedDict(w=clipped[i]) for i in range(n)]
        reduced, _ = reduce_deltas(deltas, weights5, keys5, rule="weighted_mean", rule_params={})
        return reduced["w"]
    targets.append((
        "reported_weight_mean",
        "defect",
        "reported-weight mean",
        "fedlearn.server.composed_strategy.reduce_deltas",
        c5,
        claim5,
        "replace_one",
        agg_reported_weight,
    ))

    # -------------------------------------------------------------------------
    # Four Sound Paths
    # -------------------------------------------------------------------------

    # 6. Sound mean under replace-one
    c6 = 2.0
    claim6 = 2.0 * c6 / n  # 0.20
    weights6 = [1] * n
    def agg_sound_mean(x: torch.Tensor) -> torch.Tensor:
        clipped = clip_tensor_rows(x, max_norm=c6)
        deltas = [OrderedDict(w=clipped[i]) for i in range(n)]
        reduced, _ = reduce_deltas(deltas, weights6, keys5, rule="mean", rule_params={})
        return reduced["w"]
    targets.append((
        "sound_mean_replace_one",
        "sound",
        "sound mean replace-one",
        "fedlearn.server.composed_strategy.reduce_deltas",
        c6,
        claim6,
        "replace_one",
        agg_sound_mean,
    ))

    # 7. Sound trimmed mean under replace-one
    c7 = 2.0
    claim7 = 2.0 * c7 / kept  # 0.3333333333333333
    def agg_sound_trimmed(x: torch.Tensor) -> torch.Tensor:
        clipped = clip_tensor_rows(x, max_norm=c7)
        return trimmed_mean(clipped, trim_ratio=beta)
    targets.append((
        "sound_trimmed_mean_replace_one",
        "sound",
        "sound trimmed mean replace-one",
        "fedlearn.server.robust_aggregation.trimmed_mean",
        c7,
        claim7,
        "replace_one",
        agg_sound_trimmed,
    ))

    # 8. Sound centered clip under replace-one
    tau8 = 0.5
    c8 = 0.5
    claim8 = 2.0 * min(c8, tau8) / n  # 0.05
    def agg_sound_centered(x: torch.Tensor) -> torch.Tensor:
        clipped = clip_tensor_rows(x, max_norm=c8)
        return centered_clip(clipped, centre=zeros, tau=tau8, iterations=1)
    targets.append((
        "sound_centered_clip_replace_one",
        "sound",
        "sound centered clip replace-one",
        "fedlearn.server.robust_aggregation.centered_clip",
        c8,
        claim8,
        "replace_one",
        agg_sound_centered,
    ))

    # 9. Sound fixed-denominator mean under add-remove
    c9 = 2.0
    d_denom9 = 50.0
    claim9 = c9 / d_denom9  # 0.04
    def agg_sound_fixed_denom(x: torch.Tensor) -> torch.Tensor:
        clipped = clip_tensor_rows(x, max_norm=c9)
        return clipped.sum(dim=0) / d_denom9
    targets.append((
        "sound_fixed_denominator_mean_add_remove",
        "sound",
        "sound fixed-denominator mean add-remove",
        "ComposedStrategy._pipeline",
        c9,
        claim9,
        "add_remove",
        agg_sound_fixed_denom,
    ))

    return targets


def run_witness_search(
    seeds: List[int], trials_per_family: int, n: int = 20, dim: int = 10
) -> dict:
    git = _git_info()
    targets = build_targets(n, dim)

    per_seed_results: Dict[str, Dict[str, dict]] = OrderedDict()
    overall_results: Dict[str, dict] = OrderedDict()

    # Initialize overall tracking
    for case_id, kind, label, target_path, clip_c, claim, adjacency, _ in targets:
        overall_results[case_id] = {
            "kind": kind,
            "label": label,
            "target": target_path,
            "claimed_sensitivity": claim,
            "max_observed_distance": 0.0,
            "breach_factor": 0.0,
            "detected": False,
            "witness_family": "none",
            "witness_seed": None,
            "witness_trial": None,
        }

    for seed in seeds:
        gen = torch.Generator().manual_seed(seed)
        seed_record: Dict[str, dict] = OrderedDict()

        for case_id, kind, label, target_path, clip_c, claim, adjacency, agg_fn in targets:
            max_dist = 0.0
            best_family = "none"
            best_trial = -1

            for family in FAMILIES:
                for trial_idx in range(trials_per_family):
                    base = sample_family(family, n, dim, clip_c, gen)
                    cand = sample_family(family, 1, dim, clip_c, gen)

                    if adjacency == "replace_one":
                        diff_idx = int(torch.randint(0, n, (1,), generator=gen).item())
                        alt = base.clone()
                        alt[diff_idx] = cand[0]
                    elif adjacency == "add_remove":
                        alt = torch.cat([base, cand], dim=0)
                    else:
                        raise ValueError(f"Unknown adjacency: {adjacency}")

                    dist = float(torch.linalg.vector_norm(agg_fn(base) - agg_fn(alt)))
                    if dist > max_dist:
                        max_dist = dist
                        best_family = family
                        best_trial = trial_idx

            breach_factor = max_dist / claim
            detected = breach_factor > 1.0 + TOLERANCE

            seed_record[case_id] = {
                "kind": kind,
                "label": label,
                "target": target_path,
                "claimed_sensitivity": claim,
                "max_observed_distance": max_dist,
                "breach_factor": breach_factor,
                "detected": detected,
                "witness_family": best_family if detected else "none",
                "witness_trial": best_trial if detected else None,
            }

            # Update overall record
            if max_dist > overall_results[case_id]["max_observed_distance"]:
                overall_results[case_id]["max_observed_distance"] = max_dist
                overall_results[case_id]["breach_factor"] = breach_factor
                overall_results[case_id]["detected"] = detected
                overall_results[case_id]["witness_family"] = best_family if detected else "none"
                overall_results[case_id]["witness_seed"] = seed if detected else None
                overall_results[case_id]["witness_trial"] = best_trial if detected else None

        per_seed_results[str(seed)] = seed_record

    defects = [c for c, k, _, _, _, _, _, _ in targets if k == "defect"]
    sound = [c for c, k, _, _, _, _, _, _ in targets if k == "sound"]

    defects_detected_by_seed = {
        str(seed): sum(1 for d in defects if per_seed_results[str(seed)][d]["detected"])
        for seed in seeds
    }
    sound_alarms_by_seed = {
        str(seed): sum(1 for s in sound if per_seed_results[str(seed)][s]["detected"])
        for seed in seeds
    }
    defects_detected_overall = sum(1 for d in defects if overall_results[d]["detected"])
    sound_alarms_overall = sum(1 for s in sound if overall_results[s]["detected"])

    report = {
        "experiment": "Generic defect-agnostic sensitivity witness search",
        "meta": {
            "harness": "research/benchmarks/generic_witness_search.py",
            "git_commit": git["commit"],
            "git_short_commit": git["short_commit"],
            "git_dirty": git["dirty"],
            "torch": torch.__version__,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seeds": seeds,
            "cohort_size": n,
            "dimension": dim,
            "trials_per_family": trials_per_family,
            "total_trials_per_target_per_seed": len(FAMILIES) * trials_per_family,
            "families": FAMILIES,
            "differing_client_selection": "uniform",
            "rounds": 1,
            "inputs_at_claim_clip": True,
            "tolerance": TOLERANCE,
        },
        "summary": {
            "total_defects": len(defects),
            "defects_detected_by_seed": defects_detected_by_seed,
            "defects_detected_overall": defects_detected_overall,
            "total_sound": len(sound),
            "sound_false_alarms_by_seed": sound_alarms_by_seed,
            "sound_false_alarms_overall": sound_alarms_overall,
        },
        "per_seed_results": per_seed_results,
        "overall_results": overall_results,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generic Defect-Agnostic Witness Search")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 2026], help="Random seeds")
    parser.add_argument("--trials-per-family", type=int, default=100, help="Trials per distribution family")
    parser.add_argument("--out", type=str, default="", help="Custom output JSON path")
    args = parser.parse_args()

    git = _git_info()
    print("=" * 80)
    print("Generic Defect-Agnostic Sensitivity Witness Search (Rule 17)")
    print(f"Commit: {git['short_commit']}{' (dirty)' if git['dirty'] else ''} | Seeds: {args.seeds} | "
          f"Trials/family: {args.trials_per_family} (Total {args.trials_per_family * len(FAMILIES)}/target/seed)")
    print("=" * 80)

    report = run_witness_search(args.seeds, args.trials_per_family)

    print("\n--- Summary Across Seeds ---")
    for seed_str, count in report["summary"]["defects_detected_by_seed"].items():
        alarms = report["summary"]["sound_false_alarms_by_seed"][seed_str]
        print(f"Seed {seed_str:5s}: Defects detected = {count}/{report['summary']['total_defects']} | "
              f"False alarms = {alarms}/{report['summary']['total_sound']}")

    print("\n--- Overall Case Results ---")
    for case_id, res in report["overall_results"].items():
        status = "DETECTED" if res["detected"] else "PASS"
        fam_info = f"({res['witness_family']}, seed {res['witness_seed']}, trial {res['witness_trial']})" if res["detected"] else "(none)"
        print(f"[{res['kind'].upper():6s}] {case_id:38s}: {status:8s} | "
              f"breach: {res['breach_factor']:6.3f}x | witness: {fam_info}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.out:
        out_path = Path(args.out)
    else:
        commit_tag = f"_{git['short_commit']}{'_dirty' if git['dirty'] else ''}"
        out_path = OUT_DIR / f"generic_search{commit_tag}.json"

    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print("\n" + "=" * 80)
    print(f"Wrote record to: {out_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
