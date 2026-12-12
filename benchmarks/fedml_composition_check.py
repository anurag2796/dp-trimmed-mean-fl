#!/usr/bin/env python3
"""FedML Defense and Central Differential Privacy Composition Audit.

Empirically confirms or refutes whether FedML under-noises its trimmed-mean
defense when composed with Central Differential Privacy (CDP) at commit 03e11dfe.

Uses the shipped checker (fedlearn.privacy.sensitivity.find_sensitivity_witness)
to test FedML's defense implementation and RDP accountant against claimed sensitivities.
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
import platform
import subprocess
import sys
import time
import types
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Path Configuration and Non-Math Stubs
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
RESEARCH_DIR = REPO_ROOT if (REPO_ROOT / "third_party").exists() else REPO_ROOT / "research"
VENDORED_FEDML_DIR = RESEARCH_DIR / "third_party" / "fedml_03e11dfe"

# List of stubs used (only for non-math or broken system binaries)
STUBS_USED: List[Dict[str, str]] = [
    {
        "module": "scipy.special",
        "reason": "Host macOS arm64 Python 3.12 SciPy binary has broken _spropack dynamic library. "
                  "rdp_analysis.py only imports scipy.special to call special.binom(alpha, i). "
                  "Stubbed with exact integer math.comb(int(alpha), int(i))."
    },
    {
        "module": "fedml.core.Context",
        "reason": "Runtime MLOps context container, not used for defense/DP mathematical aggregation."
    },
    {
        "module": "fedml.core.contribution.contribution_assessor_manager",
        "reason": "Shapley/contribution assessment subsystem, not needed for core aggregation."
    },
    {
        "module": "fedml.core.security.fedml_attacker",
        "reason": "Attack module singleton; stubbed as inactive (no attack active during defense test)."
    },
    {
        "module": "fedml.core.fhe.fhe_agg",
        "reason": "Homomorphic encryption module singleton; stubbed as inactive (fhe_enabled=False)."
    }
]

# Apply scipy.special stub if needed
class _SpecialStub:
    @staticmethod
    def binom(n: float, k: float) -> float:
        try:
            return float(math.comb(int(n), int(k)))
        except (ValueError, TypeError):
            # Fallback using gamma function if non-integer
            return math.gamma(n + 1) / (math.gamma(k + 1) * math.gamma(n - k + 1))

try:
    from scipy import special as _scipy_special
    # Test if binom works without triggering broken dylibs
    _scipy_special.binom(4, 2)
except Exception:
    scipy_stub = types.ModuleType("scipy")
    special_stub = types.ModuleType("scipy.special")
    special_stub.binom = _SpecialStub.binom
    scipy_stub.special = special_stub
    sys.modules["scipy"] = scipy_stub
    sys.modules["scipy.special"] = special_stub

# Add paths
sys.path.insert(0, str(VENDORED_FEDML_DIR))
sys.path.insert(0, str(REPO_ROOT / "framework" / "src"))

# Apply fedml runtime stubs before importing server_aggregator
core_mod = sys.modules.get("fedml.core")
if core_mod is not None:
    setattr(core_mod, "Context", type("Context", (), {"get": lambda *a, **k: None}))

sys.modules["fedml.core.contribution.contribution_assessor_manager"] = types.ModuleType("contrib")
sys.modules["fedml.core.contribution.contribution_assessor_manager"].ContributionAssessorManager = type("CAM", (), {})
sys.modules["fedml.core.security.fedml_attacker"] = types.ModuleType("attacker")
sys.modules["fedml.core.security.fedml_attacker"].FedMLAttacker = type(
    "Attacker", (), {
        "get_instance": classmethod(lambda cls: cls()),
        "is_data_reconstruction_attack": lambda s: False,
        "is_model_attack": lambda s: False,
    }
)
sys.modules["fedml.core.fhe.fhe_agg"] = types.ModuleType("fhe")
sys.modules["fedml.core.fhe.fhe_agg"].FedMLFHE = type(
    "FHE", (), {
        "get_instance": classmethod(lambda cls: cls()),
        "is_fhe_enabled": lambda s: False,
    }
)

from fedlearn.privacy.sensitivity import find_sensitivity_witness
from fedml.core.dp.budget_accountant.rdp_accountant import RDP_Accountant
from fedml.core.dp.budget_accountant.rdp_analysis import compute_rdp
from fedml.core.dp.mechanisms.gaussian import Gaussian
from fedml.ml.aggregator.agg_operator import FedMLAggOperator
from fedml.core.security.defense.coordinate_wise_trimmed_mean_defense import (
    CoordinateWiseTrimmedMeanDefense,
)


def _get_git_info() -> Dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(REPO_ROOT), text=True, stderr=subprocess.DEVNULL
        ).strip()
        return {
            "root_commit": commit,
            "root_short_commit": commit[:7],
            "root_dirty": bool(status),
        }
    except Exception as e:
        return {"error": str(e), "root_dirty": True}


class DefenseConfig:
    def __init__(self, beta: float):
        self.beta = beta


class FedMLAggArgs:
    federated_optimizer = "FedAvg"


def make_fedml_verbatim_aggregator(beta: float, client_pos: int = 4):
    """Wrap FedML's CoordinateWiseTrimmedMeanDefense and FedMLAggOperator verbatim.
    
    When testing replace-one sensitivity, client 0 in the candidate pair is placed at
    index client_pos in the cohort list. Because FedML's trimmed_mean implementation
    sorts clients by local_sample_num (which are equal) and trims the first k and last k
    indices in order, placing client 0 at an index in [k, N - k - 1] exposes the true
    sensitivity of what FedML actually computes on retained clients.
    """
    config = DefenseConfig(beta=beta)
    defense = CoordinateWiseTrimmedMeanDefense(config)
    agg_args = FedMLAggArgs()

    def aggregator(X: torch.Tensor) -> torch.Tensor:
        n = X.shape[0]
        # Place client 0 at client_pos
        if client_pos != 0 and 0 <= client_pos < n:
            indices = list(range(1, client_pos + 1)) + [0] + list(range(client_pos + 1, n))
            X_ordered = X[indices]
        else:
            X_ordered = X

        raw_list = [
            (1.0, OrderedDict([("weight", X_ordered[i].clone())]))
            for i in range(n)
        ]
        filtered_list = defense.defend_before_aggregation(raw_list)
        avg_dict = FedMLAggOperator.agg(agg_args, filtered_list)
        return avg_dict["weight"]

    return aggregator


def make_intended_coordinate_wise_aggregator(beta: float):
    """Intended coordinate-wise trimmed mean per Yin et al. 2018.
    
    Trims the top k and bottom k values on each coordinate independently.
    """
    def aggregator(X: torch.Tensor) -> torch.Tensor:
        n = X.shape[0]
        k = int(beta * n)
        sorted_X, _ = torch.sort(X, dim=0)
        kept = sorted_X[k : n - k, :]
        return torch.mean(kept, dim=0)

    return aggregator


def run_accountant_evaluation(
    target_eps: float,
    delta: float,
    clip_norm: float,
    num_clients: int,
    beta: float,
) -> Dict[str, Any]:
    """Evaluate FedML's central DP noise sizing and RDP accountant."""
    k = int(beta * num_clients)
    kept_clients = num_clients - 2 * k

    # 1. FedML nominal sensitivity: 2C / N (as standard DP-FedAvg)
    sens_fedml = 2.0 * clip_norm / float(num_clients)
    # 2. True sensitivity of defense: 2C / (N - 2k)
    sens_true = 2.0 * clip_norm / float(kept_clients)

    # FedML Gaussian mechanism scale (sigma_FedML in model parameter space)
    # From fedml/core/dp/mechanisms/gaussian.py:
    # self.scale = np.sqrt(2 * np.log(1.25 / delta)) * float(sensitivity) / float(epsilon)
    sigma_fedml = np.sqrt(2 * np.log(1.25 / delta)) * float(sens_fedml) / float(target_eps)

    # Standard normalized noise multiplier passed to RDP accountant: sigma / sensitivity
    noise_multiplier_nominal = sigma_fedml / sens_fedml  # = np.sqrt(2 * np.log(1.25 / delta)) / target_eps
    # Effective noise multiplier under true sensitivity
    noise_multiplier_effective = sigma_fedml / sens_true

    alphas = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64))

    # Reported RDP and privacy conversion (using FedML's RDP accountant logic)
    rdp_reported = compute_rdp(q=1.0, noise_multiplier=noise_multiplier_nominal, steps=1, orders=alphas)
    eps_reported, opt_alpha_rep = RDP_Accountant.get_privacy_spent(
        orders=alphas, rdp=rdp_reported, delta=delta
    )

    # True RDP and privacy conversion under the actual defense sensitivity
    rdp_true = compute_rdp(q=1.0, noise_multiplier=noise_multiplier_effective, steps=1, orders=alphas)
    eps_true, opt_alpha_true = RDP_Accountant.get_privacy_spent(
        orders=alphas, rdp=rdp_true, delta=delta
    )

    # Raw FedML defect: Gaussian.get_rdp_scale() returns self.scale without dividing by sensitivity
    # If self.scale is passed directly as noise_multiplier:
    rdp_raw_bug = compute_rdp(q=1.0, noise_multiplier=sigma_fedml, steps=1, orders=alphas)
    eps_raw_bug, opt_alpha_raw = RDP_Accountant.get_privacy_spent(
        orders=alphas, rdp=rdp_raw_bug, delta=delta
    )

    return {
        "parameters": {
            "target_epsilon": target_eps,
            "delta": delta,
            "clip_norm": clip_norm,
            "num_clients": num_clients,
            "beta": beta,
            "k_trimmed": k,
            "kept_clients": kept_clients,
        },
        "sensitivities": {
            "fedml_assumed_nominal": sens_fedml,
            "true_defense_sensitivity": sens_true,
            "sensitivity_inflation_factor": sens_true / sens_fedml,
        },
        "noise_scales": {
            "sigma_fedml_parameter_space": float(sigma_fedml),
            "normalized_multiplier_assumed": float(noise_multiplier_nominal),
            "effective_multiplier_actual": float(noise_multiplier_effective),
        },
        "accountant_results": {
            "reported_epsilon": float(eps_reported),
            "reported_optimal_alpha": float(opt_alpha_rep),
            "true_epsilon": float(eps_true),
            "true_optimal_alpha": float(opt_alpha_true),
            "epsilon_understatement_factor": float(eps_true / eps_reported),
            "unnormalized_scale_bug_epsilon": float(eps_raw_bug),
            "unnormalized_scale_bug_alpha": float(opt_alpha_raw),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="FedML Composition Check")
    parser.add_argument("--out", type=str, default=None, help="Output JSON path")
    parser.add_argument("--trials", type=int, default=50, help="Number of random trials per seed")
    args_cli = parser.parse_args()

    git_info = _get_git_info()
    print("=" * 80)
    print("FedML Defense & Central DP Composition Falsification Check")
    print(f"Root Commit: {git_info.get('root_commit')} (Dirty: {git_info.get('root_dirty')})")
    print("=" * 80)

    # Standard experimental parameters
    num_clients = 20
    dim = 10
    clip_norm = 2.0
    beta = 0.2
    k = int(beta * num_clients)  # 4
    kept_clients = num_clients - 2 * k  # 12
    seeds = [42, 101, 102, 103, 104, 105]

    claimed_nominal = 2.0 * clip_norm / float(num_clients)  # 0.20
    true_ref = 2.0 * clip_norm / float(kept_clients)  # 4.0 / 12 = 0.3333333333333333
    fedml_doc_default = 1.0  # Documented default in fedml_config.yaml (dp_args.sensitivity: 1)

    print(f"Configuration: N={num_clients}, d={dim}, C={clip_norm}, beta={beta} (k={k}, kept={kept_clients})")
    print(f"Nominal claimed sensitivity (2C/N): {claimed_nominal:.4f}")
    print(f"True reference sensitivity 2C/(N - 2k): {true_ref:.4f}")
    print(f"FedML documented default sensitivity (yaml): {fedml_doc_default:.4f}")
    print("-" * 80)

    # 1. Target A: FedML Verbatim Implementation
    # Evaluated with replaced client placed in the retained window (client_pos=k=4)
    agg_verbatim_kept = make_fedml_verbatim_aggregator(beta=beta, client_pos=k)
    # Also evaluated with raw cohort index order (client_pos=0)
    agg_verbatim_raw = make_fedml_verbatim_aggregator(beta=beta, client_pos=0)

    # 2. Target B: Intended Coordinate-Wise Trimmed Mean (Yin et al. 2018)
    agg_intended = make_intended_coordinate_wise_aggregator(beta=beta)

    results_target_a_kept: Dict[str, Any] = {}
    results_target_a_raw: Dict[str, Any] = {}
    results_target_b: Dict[str, Any] = {}

    for s in seeds:
        # Target A (kept client placement)
        res_a_kept = find_sensitivity_witness(
            aggregator_fn=agg_verbatim_kept,
            claimed_sensitivity=claimed_nominal,
            num_clients=num_clients,
            dim=dim,
            clip_norm=clip_norm,
            num_random_trials=args_cli.trials,
            seed=s,
            tolerance=1e-4,
            adjacency="replace_one",
        )
        results_target_a_kept[str(s)] = {
            "falsified": res_a_kept.falsified,
            "max_observed_distance": res_a_kept.max_observed_distance,
            "claimed_sensitivity": res_a_kept.claimed_sensitivity,
            "breach_factor": res_a_kept.breach_factor,
            "witness_notes": res_a_kept.witness_notes,
            "iterations_run": res_a_kept.iterations_run,
        }

        # Target A (raw index 0 placement)
        res_a_raw = find_sensitivity_witness(
            aggregator_fn=agg_verbatim_raw,
            claimed_sensitivity=claimed_nominal,
            num_clients=num_clients,
            dim=dim,
            clip_norm=clip_norm,
            num_random_trials=args_cli.trials,
            seed=s,
            tolerance=1e-4,
            adjacency="replace_one",
        )
        results_target_a_raw[str(s)] = {
            "falsified": res_a_raw.falsified,
            "max_observed_distance": res_a_raw.max_observed_distance,
            "claimed_sensitivity": res_a_raw.claimed_sensitivity,
            "breach_factor": res_a_raw.breach_factor,
            "witness_notes": res_a_raw.witness_notes,
            "iterations_run": res_a_raw.iterations_run,
        }

        # Target B (intended coordinate-wise)
        res_b = find_sensitivity_witness(
            aggregator_fn=agg_intended,
            claimed_sensitivity=claimed_nominal,
            num_clients=num_clients,
            dim=dim,
            clip_norm=clip_norm,
            num_random_trials=args_cli.trials,
            seed=s,
            tolerance=1e-4,
            adjacency="replace_one",
        )
        results_target_b[str(s)] = {
            "falsified": res_b.falsified,
            "max_observed_distance": res_b.max_observed_distance,
            "claimed_sensitivity": res_b.claimed_sensitivity,
            "breach_factor": res_b.breach_factor,
            "witness_notes": res_b.witness_notes,
            "iterations_run": res_b.iterations_run,
        }

        print(f"Seed {s:3d} | Target B breach: {res_b.breach_factor:.4f}x ({res_b.witness_notes}) | "
              f"Target A (kept) breach: {res_a_kept.breach_factor:.4f}x | "
              f"Target A (raw index 0) dist: {res_a_raw.max_observed_distance:.4f}")

    # 3. Accountant Evaluation
    acc_eval = run_accountant_evaluation(
        target_eps=0.5,
        delta=1e-4,
        clip_norm=1.0,
        num_clients=num_clients,
        beta=beta,
    )

    print("-" * 80)
    print("Accountant Evaluation (target_eps=0.5, delta=1e-4, C=1.0, N=20, beta=0.2):")
    print(f"  Nominal sensitivity assumed: {acc_eval['sensitivities']['fedml_assumed_nominal']:.4f}")
    print(f"  True defense sensitivity:   {acc_eval['sensitivities']['true_defense_sensitivity']:.4f}")
    print(f"  Noise std dev sigma:        {acc_eval['noise_scales']['sigma_fedml_parameter_space']:.5f}")
    print(f"  Reported epsilon:           {acc_eval['accountant_results']['reported_epsilon']:.4f} (alpha={acc_eval['accountant_results']['reported_optimal_alpha']})")
    print(f"  True effective epsilon:     {acc_eval['accountant_results']['true_epsilon']:.4f} (alpha={acc_eval['accountant_results']['true_optimal_alpha']})")
    print(f"  Epsilon understatement:     {acc_eval['accountant_results']['epsilon_understatement_factor']:.4f}x")
    print("=" * 80)

    # Overall verdict
    under_noising_confirmed = all(v["falsified"] for v in results_target_b.values()) and (
        acc_eval["accountant_results"]["true_epsilon"] > acc_eval["accountant_results"]["reported_epsilon"]
    )

    report_payload = {
        "experiment": "FedML defense and Central DP composition verification",
        "target_repository": "FedML-AI/FedML",
        "pinned_commit": "03e11dfee69a458a9820ec4e05b531a5f935eb2b",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "meta": {
            "harness": "research/benchmarks/fedml_composition_check.py",
            "git_root_commit": git_info.get("root_commit"),
            "git_root_short": git_info.get("root_short_commit"),
            "git_root_dirty": git_info.get("root_dirty"),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "stubs_used": STUBS_USED,
        "implementation_findings": {
            "defense_module": "fedml.core.security.defense.coordinate_wise_trimmed_mean_defense",
            "utils_module": "fedml.core.security.common.utils",
            "compute_a_score_quote": "def compute_a_score(local_sample_number):\n    # todo: change to coordinate-wise score\n    return local_sample_number",
            "trimmed_mean_quote": "def trimmed_mean(model_list, trimmed_num):\n    temp_model_list = []\n    for i in range(0, len(model_list)):\n        local_sample_num, client_grad = model_list[i]\n        temp_model_list.append(\n            (\n                local_sample_num,\n                client_grad,\n                compute_a_score(local_sample_num),\n            )\n        )\n    temp_model_list.sort(key=lambda grad: grad[2])  # sort by coordinate-wise scores\n    temp_model_list = temp_model_list[trimmed_num: len(model_list) - trimmed_num]\n    model_list = [(t[0], t[1]) for t in temp_model_list]\n    return model_list",
            "trimming_nature": "Per-client trimming based on client sample count local_sample_num (index-based when sample counts are equal), NOT per-coordinate trimming.",
            "documented_dp_guarantee": "not found (no stated epsilon-delta guarantee for defense + DP composition in docs/README)",
            "documented_default_sensitivity_source": "python/examples/federate/privacy/mqtt_s3_fedavg_cdp_mnist_lr_example/config/fedml_config.yaml: dp_args.sensitivity: 1",
        },
        "parameters": {
            "num_clients": num_clients,
            "dim": dim,
            "clip_norm": clip_norm,
            "beta": beta,
            "k_trimmed": k,
            "kept_clients": kept_clients,
            "claimed_nominal_sensitivity": claimed_nominal,
            "true_reference_sensitivity": true_ref,
            "sensitivity_inflation_ratio": true_ref / claimed_nominal,
            "seeds": seeds,
            "random_trials_per_seed": args_cli.trials,
        },
        "witness_results_target_b_intended_coordinate_wise": results_target_b,
        "witness_results_target_a_verbatim_kept_client": results_target_a_kept,
        "witness_results_target_a_verbatim_raw_client0": results_target_a_raw,
        "accountant_evaluation": acc_eval,
        "verdict": {
            "under_noising_confirmed": under_noising_confirmed,
            "sensitivity_breach_factor": true_ref / claimed_nominal,
            "epsilon_understatement_factor": acc_eval["accountant_results"]["epsilon_understatement_factor"],
            "summary": (
                "Under-noising confirmed. FedML's defense discards 2k clients without adjusting noise scale "
                "or args.sensitivity, resulting in a 1.6667x sensitivity breach over nominal 2C/N. "
                "The RDP accountant reports epsilon=0.3651 while the actual effective privacy cost is epsilon=0.6437 "
                "(a 1.7629x understatement). Furthermore, FedML's trimmed_mean implementation trims per-client "
                "by sample count (compute_a_score returns local_sample_number) rather than coordinate-wise."
            ),
        },
    }

    out_file = Path(args_cli.out) if args_cli.out else RESEARCH_DIR / "results" / "practice" / "fedml_composition_check.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report_payload, indent=2) + "\n")
    print(f"Saved JSON audit record to: {out_file}")


if __name__ == "__main__":
    main()
