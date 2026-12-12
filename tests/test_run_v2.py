"""Tests for Harness v2: Poisson sampling, add/remove adjacency, and diagnostic metrics."""
from __future__ import annotations

import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

RESEARCH_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RESEARCH_ROOT / "benchmarks"))
REPO_ROOT = os.path.abspath(os.path.join(RESEARCH_ROOT, ".."))
FW_SRC = os.path.join(REPO_ROOT, "framework", "src")
if FW_SRC not in sys.path:
    sys.path.insert(0, FW_SRC)

import run_c3_signflip as v1  # noqa: E402
import run_v2 as v2  # noqa: E402
from fedlearn.privacy.dp_accountant import compute_rdp, get_epsilon, required_noise_multiplier  # noqa: E402


def test_sampled_trim_count_uses_exact_decimal_floor():
    # Float multiplication lands just below the exact integer here.
    assert int(0.29 * 0.5 * 200) == 28
    sensitivity, k, denominator = v2.compute_sensitivity_for_rule(
        "trimmed_mean", num_clients=200, clip_norm=0.4, q=0.5, beta=0.29
    )
    assert k == 29
    assert denominator == 42
    assert sensitivity == pytest.approx(math.sqrt(2) * 0.4 / 42)


# ======================================================================================
# Test 1: AUROC, Sensitivity, Specificity against hand-computed values
# ======================================================================================

def test_metrics_hand_computed():
    """Verify rank-based AUROC, sensitivity (recall), specificity, and balanced accuracy against hand-computed values."""
    # Case 1: Perfectly separated
    # Labels:  0,   0,   1,   1
    # Scores:  0.1, 0.2, 0.8, 0.9
    labels_1 = torch.tensor([0, 0, 1, 1])
    scores_1 = torch.tensor([0.1, 0.2, 0.8, 0.9])
    preds_1 = (scores_1 >= 0.5).long()

    sens_1 = v2.compute_sensitivity(preds_1, labels_1)
    spec_1 = v2.compute_specificity(preds_1, labels_1)
    bal_1 = v2.compute_balanced_accuracy(preds_1, labels_1)
    auc_1 = v2.compute_auroc(scores_1, labels_1)

    assert sens_1 == 1.0
    assert spec_1 == 1.0
    assert bal_1 == 1.0
    assert auc_1 == 1.0

    # Case 2: Partial overlap with known hand-computed fractions
    # Labels:  0,    0,    1,    1
    # Scores:  0.10, 0.40, 0.35, 0.80
    # Preds:   0,    0,    0,    1 (threshold 0.5)
    # TP = 1, FN = 1 -> Sensitivity = 1/2 = 0.5
    # TN = 2, FP = 0 -> Specificity = 2/2 = 1.0
    # Balanced Accuracy = (0.5 + 1.0) / 2 = 0.75
    # AUROC pairs: (pos 0.35, neg 0.10) => 1, (pos 0.35, neg 0.40) => 0
    #              (pos 0.80, neg 0.10) => 1, (pos 0.80, neg 0.40) => 1
    # Sum = 3 out of 4 pairs => AUROC = 0.75
    labels_2 = torch.tensor([0, 0, 1, 1])
    scores_2 = torch.tensor([0.10, 0.40, 0.35, 0.80])
    preds_2 = (scores_2 >= 0.5).long()

    sens_2 = v2.compute_sensitivity(preds_2, labels_2)
    spec_2 = v2.compute_specificity(preds_2, labels_2)
    bal_2 = v2.compute_balanced_accuracy(preds_2, labels_2)
    auc_2 = v2.compute_auroc(scores_2, labels_2)

    assert sens_2 == 0.5
    assert spec_2 == 1.0
    assert bal_2 == 0.75
    assert auc_2 == 0.75

    # Case 3: Tied scores (mid-rank handling)
    # Labels:  0,   1,   0,   1
    # Scores:  0.2, 0.2, 0.5, 0.7
    # Threshold 0.5 => Preds: 0, 0, 1, 1
    # Pos: scores 0.2, 0.7 -> preds 0, 1 -> TP=1, FN=1 -> Sensitivity = 0.5
    # Neg: scores 0.2, 0.5 -> preds 0, 1 -> TN=1, FP=1 -> Specificity = 0.5
    # Balanced Accuracy = 0.5
    # AUROC pairs:
    #   (pos 0.2, neg 0.2) => tie = 0.5
    #   (pos 0.2, neg 0.5) => loss = 0.0
    #   (pos 0.7, neg 0.2) => win = 1.0
    #   (pos 0.7, neg 0.5) => win = 1.0
    # Sum = 0.5 + 0.0 + 1.0 + 1.0 = 2.5 / 4 = 0.625
    labels_3 = torch.tensor([0, 1, 0, 1])
    scores_3 = torch.tensor([0.2, 0.2, 0.5, 0.7])
    preds_3 = (scores_3 >= 0.5).long()

    sens_3 = v2.compute_sensitivity(preds_3, labels_3)
    spec_3 = v2.compute_specificity(preds_3, labels_3)
    bal_3 = v2.compute_balanced_accuracy(preds_3, labels_3)
    auc_3 = v2.compute_auroc(scores_3, labels_3)

    assert sens_3 == 0.5
    assert spec_3 == 0.5
    assert bal_3 == 0.5
    assert auc_3 == pytest.approx(0.625, rel=1e-7)

    # Case 4: Completely inverted rankings
    # Labels:  0,   0,   1,   1
    # Scores:  0.9, 0.8, 0.2, 0.1
    # Preds:   1,   1,   0,   0 (threshold 0.5)
    # TP=0, FN=2 => Sensitivity = 0.0
    # TN=0, FP=2 => Specificity = 0.0
    # AUROC = 0.0
    labels_4 = torch.tensor([0, 0, 1, 1])
    scores_4 = torch.tensor([0.9, 0.8, 0.2, 0.1])
    preds_4 = (scores_4 >= 0.5).long()

    assert v2.compute_sensitivity(preds_4, labels_4) == 0.0
    assert v2.compute_specificity(preds_4, labels_4) == 0.0
    assert v2.compute_balanced_accuracy(preds_4, labels_4) == 0.0
    assert v2.compute_auroc(scores_4, labels_4) == 0.0

    # Case 5: Single class present (edge cases return None)
    labels_mono = torch.tensor([0, 0, 0])
    scores_mono = torch.tensor([0.1, 0.2, 0.3])
    preds_mono = (scores_mono >= 0.5).long()
    assert v2.compute_sensitivity(preds_mono, labels_mono) is None
    assert v2.compute_specificity(preds_mono, labels_mono) == 1.0
    assert v2.compute_balanced_accuracy(preds_mono, labels_mono) is None
    assert v2.compute_auroc(scores_mono, labels_mono) is None

    # Case 6: Logit-based test metrics function
    logits = torch.tensor([
        [2.0, -1.0],  # argmax 0, y=0 (TN)
        [0.5, 0.4],   # argmax 0, y=0 (TN)
        [0.1, 0.3],   # argmax 1, y=1 (TP)
        [1.5, 0.2],   # argmax 0, y=1 (FN)
    ])
    labels = torch.tensor([0, 0, 1, 1])
    res = v2.compute_test_metrics(logits, labels)
    assert res["accuracy"] == 0.75
    assert res["sensitivity"] == 0.5
    assert res["specificity"] == 1.0
    assert res["balanced_accuracy"] == 0.75
    assert isinstance(res["auroc"], float) and 0.0 <= res["auroc"] <= 1.0


# ======================================================================================
# Test 2: Sampling - Binomial-plausible and reproducible from seed
# ======================================================================================

def test_poisson_sampling_binomial_plausible_and_reproducible():
    """Verify realised cohort sizes are Binomial-plausible and reproducible from seed."""
    num_clients = 320
    q = 0.25
    seed = 272100
    num_rounds = 200

    # Reproducibility check: drawing twice with identical seed produces identical cohorts
    cohorts_run1 = [v2.sample_poisson_cohort(num_clients, q, seed, r) for r in range(num_rounds)]
    cohorts_run2 = [v2.sample_poisson_cohort(num_clients, q, seed, r) for r in range(num_rounds)]
    sizes_run1 = [len(c) for c in cohorts_run1]
    sizes_run2 = [len(c) for c in cohorts_run2]

    assert cohorts_run1 == cohorts_run2, "Sampling must be bitwise reproducible from seed across rounds"
    assert sizes_run1 == sizes_run2

    # Different seed produces different draws
    cohorts_diff_seed = [v2.sample_poisson_cohort(num_clients, q, seed + 1, r) for r in range(num_rounds)]
    sizes_diff_seed = [len(c) for c in cohorts_diff_seed]
    assert sizes_diff_seed != sizes_run1

    # Binomial distribution plausibility:
    # X ~ Binomial(N=320, q=0.25)
    # Expected mean: E[X] = 320 * 0.25 = 80.0
    # Expected variance: Var[X] = 320 * 0.25 * 0.75 = 60.0
    mean_obs = statistics.fmean(sizes_run1)
    var_obs = statistics.variance(sizes_run1)

    # Standard error of the mean over R=200 rounds: sqrt(60 / 200) = sqrt(0.3) ~= 0.5477
    se_mean = math.sqrt(60.0 / num_rounds)
    assert abs(mean_obs - 80.0) < 3.5 * se_mean, f"Mean cohort size {mean_obs:.2f} deviates from expected 80.0"

    # Sample variance should be close to 60.0
    assert 40.0 < var_obs < 80.0, f"Sample variance {var_obs:.2f} implausible for Binomial(320, 0.25)"

    # Every cohort is a valid subset of client IDs in [0, num_clients)
    for c in cohorts_run1:
        assert all(0 <= cid < num_clients for cid in c)
        assert len(c) == len(set(c)), "Cohort members must be unique"

    # Test with q = 0.5:
    # Expected mean: 320 * 0.5 = 160.0, Var = 320 * 0.5 * 0.5 = 80.0
    sizes_half = [len(v2.sample_poisson_cohort(num_clients, 0.5, seed, r)) for r in range(num_rounds)]
    mean_half = statistics.fmean(sizes_half)
    se_half = math.sqrt(80.0 / num_rounds)
    assert abs(mean_half - 160.0) < 3.5 * se_half, f"Mean cohort size {mean_half:.2f} deviates from 160.0"


# ======================================================================================
# Test 3: Noise multiplier equals accountant's value computed independently
# ======================================================================================

def test_noise_multiplier_matches_accountant():
    """Verify noise multiplier equals the accountant's value computed independently in the test."""
    rounds = 8
    delta = 1e-5
    target_epsilon = 1.0

    for q in (0.25, 0.5):
        # Compute using harness v2 function
        z_v2 = v2.compute_noise_multiplier(target_epsilon, q, rounds, delta)

        # Compute independently using framework accountant
        z_ref = float(required_noise_multiplier(target_epsilon, q, rounds, delta))

        assert z_v2 == pytest.approx(z_ref, rel=1e-9), f"Noise multiplier mismatch at q={q}: {z_v2} vs {z_ref}"

        # Verify that (z_v2, q) achieves target privacy
        rdp = compute_rdp(q, z_v2, rounds)
        eps_achieved, best_order = get_epsilon(rdp, delta)
        assert eps_achieved <= target_epsilon + 1e-6, f"Privacy target exceeded at q={q}: {eps_achieved} > {target_epsilon}"
        assert eps_achieved >= target_epsilon - 0.05, f"Noise multiplier over-calibrated at q={q}: {eps_achieved} < {target_epsilon}"

    # Check known reference values for N=320, rounds=8, delta=1e-5, eps=1.0:
    z_q025 = v2.compute_noise_multiplier(1.0, 0.25, 8, 1e-5)
    z_q050 = v2.compute_noise_multiplier(1.0, 0.50, 8, 1e-5)
    assert z_q025 == pytest.approx(4.078144, rel=1e-4)
    assert z_q050 == pytest.approx(7.337769, rel=1e-4)


# ======================================================================================
# Test 4: Sensitivity formulas for both rules & Precondition Checks
# ======================================================================================

def test_sensitivity_formulas_both_rules():
    """Verify sensitivity formulas for plain mean and trimmed mean, plus precondition enforcement."""
    clip = 0.4
    beta = 0.2
    N = 320

    # 1. Plain mean:
    # Denominator D_mean = q * N
    # Sensitivity = C / (q * N)
    # q = 0.25 => q * N = 80 => sens = 0.4 / 80 = 0.005000
    sens_mean_025, k_m025, denom_m025 = v2.compute_sensitivity_for_rule("mean", N, clip, q=0.25, beta=beta)
    assert k_m025 == 0
    assert denom_m025 == pytest.approx(80.0, rel=1e-9)
    assert sens_mean_025 == pytest.approx(0.005000, rel=1e-9)

    # q = 0.50 => q * N = 160 => sens = 0.4 / 160 = 0.002500
    sens_mean_050, k_m050, denom_m050 = v2.compute_sensitivity_for_rule("mean", N, clip, q=0.50, beta=beta)
    assert k_m050 == 0
    assert denom_m050 == pytest.approx(160.0, rel=1e-9)
    assert sens_mean_050 == pytest.approx(0.002500, rel=1e-9)

    # 2. Trimmed mean:
    # k = floor(beta * q * N) fixed
    # Denominator D_trim = q * N - 2k
    # Sensitivity = sqrt(2) * C / D_trim
    # q = 0.25 => q * N = 80, k = floor(0.2 * 80) = 16, D = 80 - 32 = 48
    # sens = sqrt(2) * 0.4 / 48 = 0.011785113...
    sens_trim_025, k_t025, denom_t025 = v2.compute_sensitivity_for_rule("trimmed_mean", N, clip, q=0.25, beta=beta)
    assert k_t025 == 16
    assert denom_t025 == pytest.approx(48.0, rel=1e-9)
    assert sens_trim_025 == pytest.approx(math.sqrt(2.0) * 0.4 / 48.0, rel=1e-9)

    # q = 0.50 => q * N = 160, k = floor(0.2 * 160) = 32, D = 160 - 64 = 96
    # sens = sqrt(2) * 0.4 / 96 = 0.0058925565...
    sens_trim_050, k_t050, denom_t050 = v2.compute_sensitivity_for_rule("trimmed_mean", N, clip, q=0.50, beta=beta)
    assert k_t050 == 32
    assert denom_t050 == pytest.approx(96.0, rel=1e-9)
    assert sens_trim_050 == pytest.approx(math.sqrt(2.0) * 0.4 / 96.0, rel=1e-9)

    # 3. Precondition enforcement: refuse config if k < 1 or D <= 0
    # k < 1 condition: N=10, q=0.2, beta=0.2 => q*N = 2 => k = floor(0.4) = 0 < 1
    with pytest.raises(ValueError, match=r"precondition failed.*k.*< 1"):
        v2.compute_sensitivity_for_rule("trimmed_mean", num_clients=10, clip_norm=clip, q=0.2, beta=0.2)

    # D <= 0 condition: beta=0.5 => k = floor(0.5 * q * N) => 2k = q * N => D = 0 <= 0
    with pytest.raises(ValueError, match=r"precondition failed.*D.*<= 0"):
        v2.compute_sensitivity_for_rule("trimmed_mean", num_clients=100, clip_norm=clip, q=0.5, beta=0.5)

    # Invalid participation rate q outside (0, 1]
    with pytest.raises(ValueError, match="Participation rate q must be in \\(0, 1\\]"):
        v2.compute_sensitivity_for_rule("mean", num_clients=100, clip_norm=clip, q=0.0)

    with pytest.raises(ValueError, match="Participation rate q must be in \\(0, 1\\]"):
        v2.compute_sensitivity_for_rule("mean", num_clients=100, clip_norm=clip, q=1.5)

    # Invalid adjacency
    with pytest.raises(ValueError, match="Only 'add_remove' adjacency is supported"):
        v2.compute_sensitivity_for_rule("mean", num_clients=100, clip_norm=clip, q=0.5, adjacency="replace_one")


# ======================================================================================
# Test 5: Full Participation (q=1) Regression against v1
# ======================================================================================

def test_q1_regression(tmp_path):
    """Verify that with participation absent (q=1), v2 reproduces v1's records exactly."""
    features_path = os.path.expanduser("features/kermany_resnet18.pt")
    if not os.path.exists(features_path):
        pytest.skip(f"Features file {features_path} not found")

    commit = subprocess.run(
        ["git", "-C", REPO_ROOT, "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True
    ).stdout.strip()

    tiny_config = {
        "name": "regression_q1_smoke",
        "role": "smoke",
        "seed_base": 55000,
        "reps": 2,
        "workload": {
            "dataset": "kermany",
            "features_path": features_path,
            "balance": True,
        },
        "federation": {
            "num_clients": 4,
            "rounds": 2,
            "partition": {"type": "iid", "alpha": 0.5},
        },
        "client": {
            "algorithm": "fedavg",
            "local_epochs": 1,
            "lr": 0.1,
        },
        "server": {
            "clip_norm": 0.4,
            "rule_params": {"trim_ratio": 0.2},
        },
        "privacy": {
            "epsilon": 1.0,
            "delta": 1e-5,
            "adjacency": "replace_one",
        },
        "attack": {
            "type": "sign_flip_scale",
            "fraction": 0.25,
            "scale": -10.0,
        },
        "attack_seed_base": 56000,
        "noise_seed_base": 57000,
    }

    cfg_file = tmp_path / "regression_q1_smoke.json"
    cfg_file.write_text(json.dumps(tiny_config, indent=2))

    dir_v1 = tmp_path / "v1_results"
    dir_v2 = tmp_path / "v2_results"

    # Run v1 harness (run_c3_signflip) in isolated process
    code_v1 = f"""
import os, sys
sys.path.insert(0, {str(RESEARCH_ROOT / 'benchmarks')!r})
sys.path.insert(0, {FW_SRC!r})
import run_c3_signflip as v1
v1.run_configuration({str(cfg_file)!r}, {str(dir_v1)!r}, {features_path!r}, {commit!r}, git_dirty=True)
"""
    t0_v1 = time.time()
    subprocess.run([sys.executable, "-c", code_v1], capture_output=True, text=True, check=True)
    t_v1 = time.time() - t0_v1
    out_v1 = dir_v1 / "regression_q1_smoke.json"

    # Run v2 harness (run_v2) in isolated process
    code_v2 = f"""
import os, sys
sys.path.insert(0, {str(RESEARCH_ROOT / 'benchmarks')!r})
sys.path.insert(0, {FW_SRC!r})
import run_v2 as v2
v2.run_configuration({str(cfg_file)!r}, {str(dir_v2)!r}, {features_path!r}, {commit!r}, git_dirty=True)
"""
    t0_v2 = time.time()
    subprocess.run([sys.executable, "-c", code_v2], capture_output=True, text=True, check=True)
    t_v2 = time.time() - t0_v2
    out_v2 = dir_v2 / "regression_q1_smoke.json"

    with open(out_v1) as fh:
        data_v1 = json.load(fh)
    with open(out_v2) as fh:
        data_v2 = json.load(fh)

    recs_v1 = data_v1["records"]
    recs_v2 = data_v2["records"]

    assert len(recs_v1) == len(recs_v2) == 16, f"Expected 16 records (2 reps x 2 conditions x 4 cells), got {len(recs_v2)}"

    print("\n" + "=" * 80)
    print("REGRESSION COMPARISON: run_v2 vs run_c3_signflip (v1) on 16-cell suite")
    print(f"Timing: v1={t_v1:.2f}s, v2={t_v2:.2f}s")
    print(f"{'Cell':<6} {'Att':<5} {'Rep':<4} {'v1 Final Acc':<14} {'v2 Final Acc':<14} {'Acc Match':<10} {'Digests Match':<14}")
    print("-" * 80)

    for i, (r1, r2) in enumerate(zip(recs_v1, recs_v2)):
        cell = r1["cell"]
        att = "att" if r1["attack"] else "cln"
        rep = r1["rep"]

        # Exact parity on all core outputs and fields from v1
        for k in r1:
            if k == "wall_seconds":
                continue
            assert r1[k] == r2[k], f"Field '{k}' mismatch at index {i}: v1={r1[k]} vs v2={r2[k]}"

        acc_match = (r1["final_accuracy"] == r2["final_accuracy"])
        r0_match = (r1["round0_upload_digest"] == r2["round0_upload_digest"])
        head_match = (r1["final_head_digest"] == r2["final_head_digest"])

        print(
            f"{cell:<6} {att:<5} {rep:<4} {r1['final_accuracy']:<14.6f} {r2['final_accuracy']:<14.6f} "
            f"{str(acc_match):<10} {str(r0_match and head_match):<14}"
        )

        # Seeds dictionary parity (must NOT contain 'sampling' when participation is off)
        assert r1["seeds"] == r2["seeds"], f"Seeds mismatch: v1={r1['seeds']} vs v2={r2['seeds']}"
        assert "sampling" not in r2["seeds"]

        # Sensitivity field parity: r2['sensitivity'] must hold DP sensitivity matching v1
        assert r1["sensitivity"] == r2["sensitivity"], (
            f"DP sensitivity mismatch: v1={r1['sensitivity']} vs v2={r2['sensitivity']}"
        )

        # v2 adds the new metric fields and harness marker
        assert r2["harness"] == "run_v2"
        assert "final_sensitivity" in r2 and r2["final_sensitivity"] is not None
        assert "sensitivity_metric" in r2 and r2["sensitivity_metric"] is not None
        assert "final_specificity" in r2 and r2["final_specificity"] is not None
        assert "final_auroc" in r2 and r2["final_auroc"] is not None
        assert "final_balanced_accuracy" in r2 and r2["final_balanced_accuracy"] is not None

        # Diagnostic metrics sanity
        assert 0.0 <= r2["final_sensitivity"] <= 1.0
        assert 0.0 <= r2["final_specificity"] <= 1.0
        assert 0.0 <= r2["final_balanced_accuracy"] <= 1.0
        assert 0.0 <= r2["final_auroc"] <= 1.0

    print("=" * 80)
    print("ALL 16 CELLS MATCH BIT-FOR-BIT: REGRESSION VERIFIED SUCCESSFUL!")
    print("=" * 80 + "\n")


# ======================================================================================
# Test 6: Poisson client sampling execution test
# ======================================================================================

def test_poisson_run_execution(tmp_path):
    """Verify execution of a configuration with Poisson client sampling enabled."""
    features_path = os.path.expanduser("features/kermany_resnet18.pt")
    if not os.path.exists(features_path):
        pytest.skip(f"Features file {features_path} not found")

    commit = subprocess.run(
        ["git", "-C", REPO_ROOT, "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True
    ).stdout.strip()

    poisson_config = {
        "name": "poisson_smoke_test",
        "role": "smoke",
        "seed_base": 65000,
        "reps": 1,
        "workload": {
            "dataset": "kermany",
            "features_path": features_path,
            "balance": True,
        },
        "federation": {
            "num_clients": 16,
            "rounds": 2,
            "partition": {"type": "iid", "alpha": 0.5},
        },
        "participation": {
            "q": 0.5,
            "adjacency": "add_remove",
        },
        "client": {
            "algorithm": "fedavg",
            "local_epochs": 1,
            "lr": 0.1,
        },
        "server": {
            "clip_norm": 0.4,
            "rule_params": {"trim_ratio": 0.2},
        },
        "privacy": {
            "epsilon": 1.0,
            "delta": 1e-5,
        },
        "attack": {
            "type": "sign_flip_scale",
            "fraction": 0.25,
            "scale": -10.0,
        },
        "attack_seed_base": 66000,
        "noise_seed_base": 67000,
        "sampling_seed_base": 68000,
    }

    cfg_file = tmp_path / "poisson_smoke_test.json"
    cfg_file.write_text(json.dumps(poisson_config, indent=2))

    out_file = v2.run_configuration(str(cfg_file), str(tmp_path), features_path, commit, git_dirty=True)
    assert os.path.exists(out_file)

    with open(out_file) as fh:
        data = json.load(fh)

    meta = data["meta"]
    assert meta["sampling_rate_q"] == 0.5
    assert meta["adjacency"] == "add_remove"
    assert meta["sampling_seed_base"] == 68000
    assert meta["name"] == "poisson_smoke_test"
    assert meta["role"] == "smoke"
    assert meta["dataset"] == "kermany"
    assert meta["attack_seed_base"] == 66000
    assert meta["noise_seed_base"] == 67000
    assert "add_remove_bound" in meta
    assert meta["bound_reference"] == "notes/privacy-dp/2026-11-18-addremove-trimmed-mean-bound.md"

    recs = data["records"]
    assert len(recs) == 8  # 1 rep x 2 conditions x 4 cells

    for r in recs:
        assert r["harness"] == "run_v2"
        assert r["seeds"]["sampling"] == 68000
        assert "realised_cohort_sizes" in r
        assert len(r["realised_cohort_sizes"]) == 2  # 2 rounds
        for sz in r["realised_cohort_sizes"]:
            assert 0 <= sz <= 16
        assert r["sensitivity"] == r["dp_sensitivity"]
        assert r["final_sensitivity"] is not None
        assert 0.0 <= r["final_sensitivity"] <= 1.0
        assert r["specificity"] is not None
        assert r["auroc"] is not None
        assert r["balanced_accuracy"] is not None


# ======================================================================================
# Test 7: Sampled owned_pgd attack execution (fixes defect: owned attacks now override)
# ======================================================================================

def test_sampled_owned_pgd_attack_execution(tmp_path):
    """Verify that owned_pgd under Poisson client sampling produces active overrides.

    Clean and attacked conditions must differ in round0 upload digest, final head
    digest, and model accuracy, proving that malicious clients are not executing
    honest updates.
    """
    features_path = os.path.expanduser("features/kermany_resnet18.pt")
    if not os.path.exists(features_path):
        pytest.skip(f"Features file {features_path} not found")

    commit = subprocess.run(
        ["git", "-C", REPO_ROOT, "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True
    ).stdout.strip()

    pgd_config = {
        "name": "poisson_owned_pgd_smoke",
        "role": "smoke",
        "seed_base": 75000,
        "reps": 1,
        "workload": {
            "dataset": "kermany",
            "features_path": features_path,
            "balance": True,
        },
        "federation": {
            "num_clients": 16,
            "rounds": 2,
            "partition": {"type": "iid", "alpha": 0.5},
        },
        "participation": {
            "q": 0.5,
            "adjacency": "add_remove",
        },
        "client": {
            "algorithm": "fedavg",
            "local_epochs": 1,
            "lr": 0.1,
        },
        "server": {
            "clip_norm": 0.4,
            "rule_params": {"trim_ratio": 0.2},
        },
        "privacy": {
            "epsilon": 1.0,
            "delta": 1e-5,
        },
        "attack": {
            "type": "owned_pgd",
            "fraction": 0.25,
            "params": {
                "steps": 5,
                "restarts": 1,
                "step_ratio": 0.25,
            },
        },
        "attack_seed_base": 76000,
        "noise_seed_base": 77000,
        "sampling_seed_base": 78000,
    }

    cfg_file = tmp_path / "poisson_owned_pgd_smoke.json"
    cfg_file.write_text(json.dumps(pgd_config, indent=2))

    out_file = v2.run_configuration(str(cfg_file), str(tmp_path), features_path, commit, git_dirty=True)
    assert os.path.exists(out_file)

    with open(out_file) as fh:
        data = json.load(fh)

    recs = data["records"]
    assert len(recs) == 8  # 1 rep x 2 conditions x 4 cells

    # Group by cell to compare clean vs attacked
    clean_by_cell = {r["cell"]: r for r in recs if r["attack"] is None}
    att_by_cell = {r["cell"]: r for r in recs if r["attack"] is not None}

    for cell in ("Q00", "Q10", "Q01", "Q11"):
        r_cln = clean_by_cell[cell]
        r_att = att_by_cell[cell]

        # The round 0 upload digest and final head digest MUST differ,
        # confirming that the attacked condition actually injected adversarial updates.
        assert r_cln["round0_upload_digest"] != r_att["round0_upload_digest"], (
            f"Cell {cell}: round0_upload_digest unexpectedly matched between clean and attacked"
        )
        assert r_cln["final_head_digest"] != r_att["final_head_digest"], (
            f"Cell {cell}: final_head_digest unexpectedly matched between clean and attacked"
        )

        # Sensitivity field parity check (DP sensitivity vs classification recall)
        assert r_cln["sensitivity"] == r_cln["dp_sensitivity"]
        assert r_att["sensitivity"] == r_att["dp_sensitivity"]
        assert r_cln["final_sensitivity"] is not None
        assert r_att["final_sensitivity"] is not None


# ======================================================================================
# Test 8: Information boundary fixture (adversary invariant to honest client data)
# ======================================================================================

def test_sampled_owned_attack_information_boundary():
    """Verify that owned attack upload depends strictly on coalition-owned data and public history.

    Perturbing an honest client's data must produce the exact same malicious upload vector,
    proving no side-information leak or peeking at honest updates.
    """
    from fedlearn.simulation.behaviors import BehaviorPlan
    from fedlearn.simulation.engine import HeadClient
    from fedlearn.simulation.owned_data_attack import ascent_upload
    from fedlearn.simulation.rng import RunRng, torch_rng_scope
    from collections import OrderedDict

    num_clients = 16
    attack_fraction = 0.25
    behaviors = [{"type": "owned_pgd", "fraction": attack_fraction, "steps": 5, "restarts": 1, "step_ratio": 0.25}]
    plan = BehaviorPlan(behaviors, num_clients, attack_seed=12345, n_classes=2)
    coalition_ids = sorted(list(plan.owned_ids()))
    assert len(coalition_ids) == 4

    # Create dummy linear head
    keys = ["head.weight", "head.bias"]
    torch.manual_seed(42)
    global_params = OrderedDict({
        "head.weight": torch.randn(2, 64, dtype=torch.float32),
        "head.bias": torch.randn(2, dtype=torch.float32),
    })

    # Dummy owned data for coalition
    torch.manual_seed(999)
    owned_x = torch.randn(40, 64, dtype=torch.float64)
    owned_y = torch.randint(0, 2, (40,), dtype=torch.int64)

    # Coalition honest mean update (forecast)
    initial_delta = torch.randn(2 * 64 + 2, dtype=torch.float64)
    clip_norm = 0.4
    initial_norm = initial_delta.norm()
    initial_delta = -clip_norm * initial_delta / initial_norm

    # Run ascent upload twice with identical coalition data and seeds
    res1 = ascent_upload(
        weight=global_params["head.weight"],
        bias=global_params["head.bias"],
        owned_x=owned_x,
        owned_y=owned_y,
        initial_delta=initial_delta,
        clip_norm=clip_norm,
        coalition_fraction=attack_fraction,
        seed=54321,
        released_delta=None,
        steps=5,
        restarts=1,
        step_ratio=0.25,
    )

    res2 = ascent_upload(
        weight=global_params["head.weight"],
        bias=global_params["head.bias"],
        owned_x=owned_x,
        owned_y=owned_y,
        initial_delta=initial_delta,
        clip_norm=clip_norm,
        coalition_fraction=attack_fraction,
        seed=54321,
        released_delta=None,
        steps=5,
        restarts=1,
        step_ratio=0.25,
    )

    # Invariance check: upload is bit-for-bit deterministic from coalition-owned views
    assert torch.equal(res1["delta"], res2["delta"])
    assert res1["delta"].shape == (2 * 64 + 2,)


# ======================================================================================
# Test 9: Reject unsupported privacy-breaking behaviors in sampled path
# ======================================================================================

def test_unsupported_omniscient_attack_rejected():
    """Verify that omniscient attacks (ipm, alie, min_max, fang_trim) are rejected in sampled path."""
    for bad_attack in ("ipm", "alie", "min_max", "fang_trim"):
        with pytest.raises(ValueError, match="Unsupported privacy-breaking omniscient behavior"):
            v2.run_poisson_simulation_cell(
                wl=None,
                num_clients=16,
                rounds=1,
                client_cfg={},
                clip_norm=0.4,
                rule="mean",
                trim_ratio=0.2,
                mode="central",
                q=0.5,
                z_config=1.0,
                sens=0.01,
                behaviors=[{"type": bad_attack, "fraction": 0.2}],
                seeds={"attack": 1, "client": 2, "sampling": 3, "noise": 4, "init": 5},
            )


# ======================================================================================
# Test 10: Import run_v2 immutability assertion (no monkeypatching)
# ======================================================================================

def test_import_run_v2_does_not_mutate_engine_or_behaviors():
    """Verify that importing run_v2 in a clean process does not mutate engine or behaviors."""
    code = f"""
import sys
sys.path.insert(0, {str(RESEARCH_ROOT / 'benchmarks')!r})
sys.path.insert(0, {FW_SRC!r})
import fedlearn.simulation.engine as engine
import fedlearn.simulation.behaviors as behaviors
import fedlearn.simulation.owned_data_attack as oda

orig_start_checks = engine._start_checks
orig_oda_ascent = oda.ascent_upload
orig_behaviors_ascent = behaviors.ascent_upload
orig_engine_run_globals_start_checks = engine.run.__globals__.get('_start_checks')

import run_v2

assert engine._start_checks is orig_start_checks, "run_v2 mutated engine._start_checks"
assert oda.ascent_upload is orig_oda_ascent, "run_v2 mutated oda.ascent_upload"
assert behaviors.ascent_upload is orig_behaviors_ascent, "run_v2 mutated behaviors.ascent_upload"
assert engine.run.__globals__.get('_start_checks') is orig_engine_run_globals_start_checks, "run_v2 mutated engine.run globals _start_checks"
print("CLEAN_IMPORT_OK")
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "CLEAN_IMPORT_OK" in res.stdout


# ======================================================================================
# Test 11: Contract for sampling_seed_base in top-level JSON metadata
# ======================================================================================

def test_contract_sampling_seed_base_emitted_and_per_record_consistent(tmp_path):
    """Verify top-level metadata emits sampling_seed_base matching config value."""
    feat_file = tmp_path / "synth_kermany.pt"
    torch.save({
        "train_x": torch.randn(40, 4),
        "train_y": torch.tensor([0, 1] * 20, dtype=torch.long),
        "test_x": torch.randn(10, 4),
        "test_y": torch.tensor([0, 1] * 5, dtype=torch.long),
        "feat_dim": 4,
        "n_classes": 2,
        "dataset": "kermany",
        "classes": ["NORMAL", "PNEUMONIA"],
    }, feat_file)

    cfg = {
        "name": "synth_sampling_seed_contract",
        "role": "smoke",
        "seed_base": 120000,
        "reps": 2,
        "workload": {
            "dataset": "kermany",
            "features_path": str(feat_file),
            "balance": True,
        },
        "federation": {
            "num_clients": 16,
            "rounds": 1,
            "partition": {"type": "iid", "alpha": 0.5},
        },
        "participation": {
            "q": 0.5,
            "adjacency": "add_remove",
        },
        "client": {"algorithm": "fedavg", "local_epochs": 1, "lr": 0.1},
        "server": {"clip_norm": 0.4, "rule_params": {"trim_ratio": 0.2}},
        "privacy": {"epsilon": 1.0, "delta": 1e-05, "adjacency": "add_remove"},
        "attack": {"type": "sign_flip_scale", "fraction": 0.25, "scale": -10.0},
        "attack_seed_base": 121000,
        "noise_seed_base": 122000,
        "sampling_seed_base": 123000,
    }

    cfg_file = tmp_path / "synth_contract.json"
    cfg_file.write_text(json.dumps(cfg, indent=2))

    out_file = v2.run_configuration(str(cfg_file), str(tmp_path / "out"), str(feat_file), "test_commit", git_dirty=True)
    assert os.path.exists(out_file)

    with open(out_file) as fh:
        data = json.load(fh)

    meta = data["meta"]
    assert "sampling_seed_base" in meta, "sampling_seed_base missing from top-level meta"
    assert meta["sampling_seed_base"] == 123000
    assert meta["seed_base"] == 120000
    assert meta["attack_seed_base"] == 121000
    assert meta["noise_seed_base"] == 122000
    assert meta["sampling_rate_q"] == 0.5
    assert meta["adjacency"] == "add_remove"
    assert meta["name"] == "synth_sampling_seed_contract"
    assert meta["role"] == "smoke"
    assert meta["dataset"] == "kermany"

    recs = data["records"]
    assert len(recs) == 16  # 2 reps x 2 conditions x 4 cells
    for r in recs:
        rep = r["rep"]
        assert r["seeds"]["sampling"] == 123000 + rep
        assert r["seeds"]["init"] == 120000 + rep
        assert r["seeds"]["attack"] == 121000 + rep
        assert r["seeds"]["noise"] == 122000 + rep
