import sys
from pathlib import Path
_BUNDLE_FW = Path(__file__).resolve().parent.parent / 'framework' / 'src'
if _BUNDLE_FW.exists() and str(_BUNDLE_FW) not in sys.path:
    sys.path.insert(0, str(_BUNDLE_FW))

#!/usr/bin/env python3
"""Federated Learning Harness v2: Poisson sampling, add/remove adjacency, and diagnostic metrics.

Builds on benchmarks/run_c3_signflip.py with three additions (each OFF by default):
(a) Diagnostic test metrics: sensitivity (pneumonia recall), specificity, AUROC (rank-based), balanced accuracy.
(b) Poisson client sampling under add/remove adjacency with fixed-denominator estimators:
    - Plain mean: denominator q * N, sensitivity C / (q * N)
    - Trimmed mean: fixed k = floor(beta * q * N), denominator D = q * N - 2k,
      sensitivity sqrt(2) * C / D (from notes/privacy-dp/2026-11-18-addremove-trimmed-mean-bound.md)
    - Noise multiplier from RDP accountant for sample rate q over T rounds
    - Rejection of infeasible configs (D <= 0 or k < 1)
(c) Continued support for fixed-volume features (C9).

Usage:
    python3 research/benchmarks/run_v2.py --config benchmarks/configs/c3_signflip_main_n80_eps1.json
    python3 research/benchmarks/run_v2.py --config <config_with_participation> --allow-dirty
"""

import argparse
from collections import OrderedDict
from fractions import Fraction
import glob
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# Ensure framework/src is on path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FW_SRC = os.path.join(REPO_ROOT, "framework", "src")
if FW_SRC not in sys.path:
    sys.path.insert(0, FW_SRC)

from fedlearn.estimators.params import trainable_state  # noqa: E402
from fedlearn.privacy.dp_accountant import compute_rdp, get_epsilon, required_noise_multiplier  # noqa: E402
from fedlearn.privacy.dp_mechanism import replace_one_sensitivity  # noqa: E402
from fedlearn.server.robust_aggregation import clip_l2_norm  # noqa: E402
from fedlearn.simulation import costs  # noqa: E402
from fedlearn.simulation.behaviors import BehaviorPlan  # noqa: E402
from fedlearn.simulation.engine import HeadClient, run as engine_run  # noqa: E402
from fedlearn.simulation.metrics import state_digest  # noqa: E402
from fedlearn.simulation.owned_data_attack import ascent_upload, trim_ascent_upload  # noqa: E402
from fedlearn.simulation.rng import RunRng, torch_rng_scope  # noqa: E402
from fedlearn.simulation.workloads import FeatureHeadWorkload  # noqa: E402
from fedlearn.server.subset_federation import apply_trainable_subset  # noqa: E402
from fedlearn.simulation.config import ConfigError  # noqa: E402

CELLS = ("Q00", "Q10", "Q01", "Q11")
T975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
    10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110,
    18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980,
}
TARGETS = (3.0, 5.0, 10.0)
MAX_SEEDS = 200


def t975(df: int) -> float:
    if df in T975:
        return T975[df]
    return T975[max(k for k in T975 if k <= df)]


def seeds_needed(sd: float, target: float) -> Any:
    if sd == 0:
        return 2
    for s in range(2, MAX_SEEDS + 1):
        if t975(s - 1) * sd / math.sqrt(s) <= target:
            return s
    return f">{MAX_SEEDS}"


def stats(values: List[float]) -> Dict[str, Any]:
    n = len(values)
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if n > 1 else 0.0
    return {
        "per_rep": [round(v, 6) for v in values],
        "mean": mean,
        "sd": sd,
        "half_width_95": t975(n - 1) * sd / math.sqrt(n) if n > 1 else None,
        "seeds_for_half_width": {f"{t:g}": seeds_needed(sd, t) for t in TARGETS},
    }


# ======================================================================================
# Metrics implementation (pure PyTorch / math, no sklearn/scipy)
# ======================================================================================

def compute_sensitivity(preds: torch.Tensor, labels: torch.Tensor) -> Optional[float]:
    """Pneumonia recall: TP / (TP + FN) where pneumonia is label 1."""
    preds_t = torch.as_tensor(preds).long()
    labels_t = torch.as_tensor(labels).long()
    pos = (labels_t == 1)
    if not pos.any():
        return None
    return float((preds_t[pos] == 1).float().mean().item())


def compute_specificity(preds: torch.Tensor, labels: torch.Tensor) -> Optional[float]:
    """Normal recall: TN / (TN + FP) where normal is label 0."""
    preds_t = torch.as_tensor(preds).long()
    labels_t = torch.as_tensor(labels).long()
    neg = (labels_t == 0)
    if not neg.any():
        return None
    return float((preds_t[neg] == 0).float().mean().item())


def compute_balanced_accuracy(preds: torch.Tensor, labels: torch.Tensor) -> Optional[float]:
    """Balanced accuracy: (sensitivity + specificity) / 2."""
    sens = compute_sensitivity(preds, labels)
    spec = compute_specificity(preds, labels)
    if sens is None or spec is None:
        return None
    return float((sens + spec) / 2.0)


def compute_auroc(scores: torch.Tensor, labels: torch.Tensor) -> Optional[float]:
    """Exact rank-based (Mann-Whitney U) AUROC for binary labels in {0, 1}.

    Ties are assigned mid-ranks using vectorized PyTorch operations.
    Does not use sklearn or scipy.
    """
    labels_t = torch.as_tensor(labels).long()
    scores_t = torch.as_tensor(scores).double()
    n_pos = int((labels_t == 1).sum().item())
    n_neg = int((labels_t == 0).sum().item())
    if n_pos == 0 or n_neg == 0:
        return None
    order = torch.argsort(scores_t)
    s = scores_t[order]
    lab = labels_t[order]
    _, counts = torch.unique_consecutive(s, return_counts=True)
    cum = torch.cumsum(counts, dim=0).double()
    mid_ranks = cum - (counts.double() - 1.0) / 2.0
    ranks = torch.repeat_interleave(mid_ranks, counts)
    rank_pos = float(ranks[lab == 1].sum().item())
    auc = (rank_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def compute_test_metrics(logits: torch.Tensor, labels: torch.Tensor) -> Dict[str, Optional[float]]:
    """Compute test metrics from model logits and binary labels."""
    probs = torch.softmax(logits, dim=1)
    preds = logits.argmax(dim=1)
    acc = float((preds == labels).float().mean().item())
    loss = float(torch.nn.functional.cross_entropy(logits, labels).item())
    sens = compute_sensitivity(preds, labels)
    spec = compute_specificity(preds, labels)
    bal_acc = compute_balanced_accuracy(preds, labels)
    auc = compute_auroc(probs[:, 1], labels)
    return {
        "accuracy": acc,
        "loss": loss,
        "sensitivity": sens,
        "specificity": spec,
        "balanced_accuracy": bal_acc,
        "auroc": auc,
        "auc": auc,
    }


def compute_macro_sensitivity(preds: torch.Tensor, labels: torch.Tensor, n_classes: int) -> float:
    """Macro-averaged One-vs-Rest sensitivity (recall) across classes with positive test support."""
    preds_t = torch.as_tensor(preds).long()
    labels_t = torch.as_tensor(labels).long()
    recalls = []
    for c in range(n_classes):
        pos = (labels_t == c)
        if pos.any():
            recalls.append(float((preds_t[pos] == c).float().mean().item()))
    if not recalls:
        raise ValueError("No classes with positive support to compute macro sensitivity")
    return float(statistics.fmean(recalls))


def compute_macro_specificity(preds: torch.Tensor, labels: torch.Tensor, n_classes: int) -> float:
    """Macro-averaged One-vs-Rest specificity across classes with positive non-class test support."""
    preds_t = torch.as_tensor(preds).long()
    labels_t = torch.as_tensor(labels).long()
    specs = []
    for c in range(n_classes):
        neg = (labels_t != c)
        if neg.any():
            specs.append(float((preds_t[neg] != c).float().mean().item()))
    if not specs:
        raise ValueError("No classes with negative support to compute macro specificity")
    return float(statistics.fmean(specs))


def compute_macro_auroc(probs: torch.Tensor, labels: torch.Tensor, n_classes: int) -> Optional[float]:
    """Macro-averaged rank-based One-vs-Rest AUROC across classes with both positive and negative support."""
    labels_t = torch.as_tensor(labels).long()
    probs_t = torch.as_tensor(probs).double()
    aucs = []
    for c in range(n_classes):
        pos = (labels_t == c)
        n_pos = int(pos.sum().item())
        n_neg = len(labels_t) - n_pos
        if n_pos > 0 and n_neg > 0:
            auc_c = compute_auroc(probs_t[:, c], pos.long())
            if auc_c is not None:
                aucs.append(auc_c)
    if not aucs:
        return None
    return float(statistics.fmean(aucs))


def compute_multiclass_macro_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    n_classes: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute multiclass macro One-vs-Rest diagnostic metrics and balanced accuracy.

    Definitions:
      - macro_sensitivity: unweighted mean of OvR sensitivity across classes with positive support.
      - macro_specificity: unweighted mean of OvR specificity across classes with non-class count > 0.
      - macro_auroc: unweighted mean of rank-based OvR AUROC across classes with positive and negative support.
      - balanced_accuracy: mean per-class recall across classes with positive support.
    """
    labels_t = torch.as_tensor(labels).long()
    logits_t = torch.as_tensor(logits).float()
    if len(labels_t) == 0:
        raise ValueError("Cannot compute multiclass metrics on empty labels")
    if n_classes is None:
        n_classes = int(logits_t.shape[1])

    probs = torch.softmax(logits_t, dim=1)
    preds = logits_t.argmax(dim=1)
    acc = float((preds == labels_t).float().mean().item())
    loss = float(torch.nn.functional.cross_entropy(logits_t, labels_t).item())

    recalls = []
    specs = []
    aucs = []
    defined_count = 0

    for c in range(n_classes):
        pos = (labels_t == c)
        n_pos = int(pos.sum().item())
        n_neg = len(labels_t) - n_pos
        if n_pos > 0:
            defined_count += 1
            recalls.append(float((preds[pos] == c).float().mean().item()))
        if n_neg > 0:
            specs.append(float((preds[~pos] != c).float().mean().item()))
        if n_pos > 0 and n_neg > 0:
            auc_c = compute_auroc(probs[:, c], pos.long())
            if auc_c is not None:
                aucs.append(auc_c)

    if not recalls:
        raise ValueError("No classes with positive support in test split")

    macro_sens = float(statistics.fmean(recalls))
    macro_spec = float(statistics.fmean(specs)) if specs else None
    bal_acc = macro_sens  # Balanced accuracy is defined as mean per-class recall
    macro_auc = float(statistics.fmean(aucs)) if aucs else None

    return {
        "accuracy": acc,
        "loss": loss,
        "macro_sensitivity": macro_sens,
        "macro_specificity": macro_spec,
        "macro_auroc": macro_auc,
        "balanced_accuracy": bal_acc,
        "sensitivity": macro_sens,
        "specificity": macro_spec,
        "auroc": macro_auc,
        "auc": macro_auc,
        "defined_classes_count": defined_count,
    }


METRIC_DEFINITIONS: Dict[str, str] = {
    "macro_sensitivity": "Unweighted mean of one-vs-rest recall across classes with test support > 0",
    "macro_specificity": "Unweighted mean of one-vs-rest specificity across classes with non-class count > 0",
    "macro_auroc": "Unweighted mean of rank-based one-vs-rest AUROC (Mann-Whitney U with mid-ranks) across classes with positive and negative instances",
    "balanced_accuracy": "Mean per-class recall across classes with test support > 0 (equivalent to macro-averaged recall)",
}


# ======================================================================================
# Multiclass Macro Metrics and Writer-Partitioned Workload
# ======================================================================================

class WriterFeatureHeadWorkload(FeatureHeadWorkload):
    """Workload that respects natural writer partitioning and fixed contiguous slices.

    Validates:
      - dataset: e.g. "femnist"
      - balance: False (preserves natural prevalence)
      - 62 classes for full-scale FEMNIST (num_clients >= 160)
      - unique client writers
      - exactly N well-formed nonempty contiguous slices covering all training rows
      - derives actual shard sizes without recomputing or repartitioning
    """
    def __init__(self, resolved: dict):
        wl = resolved["workload"]
        fed = resolved["federation"]
        self.rounds = int(fed.get("rounds", 1))
        data_path = os.path.expanduser(wl["features_path"])
        if not os.path.isabs(data_path) and not os.path.exists(data_path):
            repo_data_path = os.path.join(REPO_ROOT, data_path)
            if os.path.exists(repo_data_path):
                data_path = repo_data_path
        data = torch.load(data_path, weights_only=True)

        # Validation: balance must be False
        if wl.get("balance", False):
            raise ValueError("Writer partition requires balance=False (balancing is not permitted for natural writer shards)")

        # Validation: dataset
        expected_ds = wl.get("dataset")
        actual_ds = data.get("dataset")
        if expected_ds is not None and actual_ds is not None and expected_ds != actual_ds:
            raise ValueError(f"Dataset mismatch: config expects {expected_ds!r}, file has {actual_ds!r}")

        tx = data["train_x"].float()
        ty = data["train_y"].long()
        vx = data["test_x"].float()
        vy = data["test_y"].long()

        self.train_x, self.train_y = tx, ty
        self.test_x, self.test_y = vx, vy
        self.trigger_train_x, self.trigger_test_x = None, None
        self.has_trigger = False
        self.feat_dim = int(data["feat_dim"])
        self.n_classes = int(data["n_classes"])
        self.head = dict(wl.get("head", {"type": "linear", "hidden": 128}))
        self.info = {k: data[k] for k in ("dataset", "backbone", "pretrained", "trigger") if k in data}

        num_clients = int(fed["num_clients"])

        # Validation: 62 classes for full-scale FEMNIST
        if actual_ds == "femnist" and num_clients >= 160 and self.n_classes != 62:
            raise ValueError(f"FEMNIST workload requires 62 classes, got {self.n_classes}")

        # Validation: client_writers
        client_writers = data.get("client_writers")
        if client_writers is None or len(client_writers) != num_clients:
            raise ValueError(
                f"Feature file client_writers count ({len(client_writers) if client_writers else None}) "
                f"must equal num_clients ({num_clients})"
            )
        if len(set(client_writers)) != num_clients:
            raise ValueError(f"client_writers must contain {num_clients} unique writer IDs")

        # Validation: client_slices
        client_slices = data.get("client_slices")
        if client_slices is None or len(client_slices) != num_clients:
            raise ValueError(
                f"Feature file client_slices count ({len(client_slices) if client_slices else None}) "
                f"must equal num_clients ({num_clients})"
            )

        n_train = len(ty)
        parts = []
        client_sizes = []
        prev_end = 0
        for i, s in enumerate(client_slices):
            if not isinstance(s, (list, tuple)) or len(s) != 2:
                raise ValueError(f"Slice {i} must be a 2-element [start, end] pair, got {s}")
            start, end = int(s[0]), int(s[1])
            if start >= end:
                raise ValueError(f"Slice {i} is empty or inverted: start {start} >= end {end}")
            if start != prev_end:
                raise ValueError(f"Slice {i} start {start} != previous end {prev_end} (slices must be contiguous)")
            parts.append(np.arange(start, end))
            client_sizes.append(end - start)
            prev_end = end

        if prev_end != n_train:
            raise ValueError(f"Slices cover {prev_end} rows, but train_y has {n_train} rows")

        self.parts = parts
        self.client_sizes = client_sizes
        self.writer_ids = list(client_writers)
        self.client_slices = [list(s) for s in client_slices]
        self.writer_ids_digest = hashlib.sha256("".join(client_writers).encode()).hexdigest()
        self.client_slices_digest = hashlib.sha256(json.dumps(client_slices).encode()).hexdigest()
        self.total_train_samples = n_train
        self.total_test_samples = len(vy)

    def evaluate_fn(self, backdoor_target: Optional[int] = None, total_rounds: Optional[int] = None) -> Callable:
        model = self.build_model()
        tot_rounds = total_rounds if total_rounds is not None else getattr(self, "rounds", 1)

        def evaluate(server_round, params):
            apply_trainable_subset(model, params)
            model.eval()
            with torch.no_grad():
                logits = model(self.test_x)
            loss = float(torch.nn.functional.cross_entropy(logits, self.test_y).item())
            preds = logits.argmax(1)
            acc = float((preds == self.test_y).float().mean().item())

            # Evaluate macro metrics at actual final round only; leave normal loss/accuracy every round
            is_final = (tot_rounds is None or server_round >= tot_rounds)
            if self.n_classes > 2:
                if is_final:
                    metrics = compute_multiclass_macro_metrics(logits, self.test_y, n_classes=self.n_classes)
                    out = {
                        "accuracy": acc,
                        "sensitivity": metrics["macro_sensitivity"],
                        "specificity": metrics["macro_specificity"],
                        "balanced_accuracy": metrics["balanced_accuracy"],
                        "auroc": metrics["macro_auroc"],
                        "auc": metrics["macro_auroc"],
                    }
                    return loss, {k: v for k, v in out.items() if v is not None}
                else:
                    return loss, {"accuracy": acc}
            else:
                out_m = compute_test_metrics(logits, self.test_y)
                return loss, {k: v for k, v in out_m.items() if v is not None}
        return evaluate


# ======================================================================================
# Poisson Sampling and Sensitivity Formulas
# ======================================================================================

def compute_noise_multiplier(target_epsilon: float, q: float, rounds: int, delta: float) -> float:
    """Solve for the noise multiplier z using the Sampled Gaussian Mechanism accountant."""
    return float(required_noise_multiplier(target_epsilon, q, rounds, delta))


def public_trim_count(beta: float, q: float, num_clients: int) -> int:
    """Floor beta*q*N as an exact product of public decimal parameters."""
    product = Fraction(str(beta)) * Fraction(str(q)) * num_clients
    return product.numerator // product.denominator


def compute_sensitivity_for_rule(
    rule: str,
    num_clients: int,
    clip_norm: float,
    q: Optional[float] = None,
    beta: float = 0.2,
    adjacency: str = "add_remove",
) -> Tuple[float, int, float]:
    """Compute the L2 sensitivity and parameters for plain mean or trimmed mean.

    Returns:
        (sensitivity, k, denominator)
    """
    if q is None or q == 1.0 and adjacency == "replace_one":
        sens = replace_one_sensitivity(rule, num_clients, clip_norm, trim_ratio=beta)
        k = int(beta * num_clients) if rule == "trimmed_mean" else 0
        denom = float(num_clients - 2 * k) if rule == "trimmed_mean" else float(num_clients)
        return sens, k, denom

    if not (0.0 < q <= 1.0):
        raise ValueError(f"Participation rate q must be in (0, 1], got {q}")
    if adjacency != "add_remove":
        raise ValueError(f"Only 'add_remove' adjacency is supported for subsampling, got {adjacency!r}")

    qN = q * num_clients
    if rule == "mean":
        denom = float(qN)
        if denom <= 0:
            raise ValueError(f"Mean denominator q*N must be positive, got {denom}")
        sens = float(clip_norm / denom)
        return sens, 0, denom
    elif rule == "trimmed_mean":
        k = public_trim_count(beta, q, num_clients)
        denom = float(qN - 2 * k)
        if k < 1:
            raise ValueError(
                f"Trimmed mean precondition failed: k = floor(beta * q * N) = {k} < 1 "
                f"(beta={beta}, q={q}, N={num_clients})"
            )
        if denom <= 0.0:
            raise ValueError(
                f"Trimmed mean precondition failed: D = q * N - 2k = {denom} <= 0 "
                f"(beta={beta}, q={q}, N={num_clients}, k={k})"
            )
        sens = float(math.sqrt(2.0) * clip_norm / denom)
        return sens, k, denom
    else:
        raise ValueError(f"Unsupported rule: {rule}")


def sample_poisson_cohort(
    num_clients: int,
    q: float,
    seed: int,
    round_num: int,
) -> List[int]:
    """Sample clients independently with probability q from their own seeded stream."""
    run_rng = RunRng(seed)
    server_rng = run_rng.server_rng(round_num)
    draws = server_rng.random(num_clients)
    return sorted(int(c) for c in np.flatnonzero(draws < q))


# ======================================================================================
# Git and Provenance Checks
# ======================================================================================

def check_git_clean(allow_dirty: bool = False) -> Tuple[str, bool]:
    """Verify framework repository is clean and return its git commit and dirty status."""
    status = subprocess.run(
        ["git", "-C", REPO_ROOT, "status", "--porcelain"],
        capture_output=True, text=True, check=True
    ).stdout.strip()
    is_dirty = bool(status)
    if is_dirty and not allow_dirty:
        raise RuntimeError(f"Repository {REPO_ROOT} is dirty:\n{status}")
    commit = subprocess.run(
        ["git", "-C", REPO_ROOT, "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True
    ).stdout.strip()
    return commit, is_dirty


def get_research_provenance(cfg_path: Optional[str] = None) -> Dict[str, Any]:
    """Capture research repository git commit/dirty status and file hashes."""
    research_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    r_commit = subprocess.run(
        ["git", "-C", research_dir, "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True
    ).stdout.strip()
    r_status = subprocess.run(
        ["git", "-C", research_dir, "status", "--porcelain"],
        capture_output=True, text=True, check=True
    ).stdout.strip()

    with open(__file__, "rb") as fh:
        harness_sha256 = hashlib.sha256(fh.read()).hexdigest()

    config_sha256 = None
    if cfg_path and os.path.exists(cfg_path):
        with open(cfg_path, "rb") as fh:
            config_sha256 = hashlib.sha256(fh.read()).hexdigest()

    return {
        "research_git_commit": r_commit,
        "research_git_dirty": bool(r_status),
        "harness": "run_v2",
        "harness_version": "2.0",
        "harness_sha256": harness_sha256,
        "config_sha256": config_sha256,
    }


# ======================================================================================
# Poisson Simulation Execution
# ======================================================================================

def run_poisson_simulation_cell(
    wl: FeatureHeadWorkload,
    num_clients: int,
    rounds: int,
    client_cfg: Dict[str, Any],
    clip_norm: float,
    rule: str,
    trim_ratio: float,
    mode: str,
    q: float,
    z_config: float,
    sens: float,
    behaviors: List[Dict[str, Any]],
    seeds: Dict[str, int],
    *,
    sampled_sizing: Optional[Tuple[float, int, float]] = None,
) -> Dict[str, Any]:
    """Execute one Poisson-subsampled simulation run across T rounds.

    Threat Model & Privacy Boundary:
    --------------------------------
    - Honest clients are protected under differential privacy with central Gaussian noise
      calibrated to the fixed denominator D = q*N - 2k (trimmed mean) or q*N (plain mean)
      and sensitivity Delta = sqrt(2)*C/D (trimmed mean) or C/D (plain mean) under add/remove
      adjacency, conditional on the fixed malicious coalition and its own data.
    - Attackers are fixed a priori (e.g. fixed fraction 0.2, coalition size 64 out of 320).
    - Attackers have access ONLY to:
        (1) Coalition members' local training data (owned_x, owned_y);
        (2) Coalition members' own honest updates (computed locally within the coalition,
            using the exact same seeded generator as if sampled);
        (3) Public model parameters released by the server;
        (4) Previous round's public released model delta (used as the benign update forecast);
        (5) Fixed public population fraction rho = len(coalition_ids) / num_clients (e.g. 0.2).
    - Attackers NEVER observe:
        - Current honest updates or gradients;
        - Realised cohort sizes or counts;
        - Exact private participation identities or sample indicators of honest clients.
    - Only sampled malicious clients transmit their malicious upload to the server.
      Unsampled malicious clients do not transmit.
    - Realised cohort counts and diagnostic test metrics (sensitivity/recall, specificity,
      AUROC, balanced accuracy) are recorded for internal research/diagnostic auditing only;
      they are trusted internal records, not released differential privacy artifacts.
    - If n_sampled <= 2k, the trimmed mean has no interior points; the model release is
      zeros + DP noise, released even when n <= 2k without early termination or refusal.
    - Unsupported privacy-breaking behaviors (e.g. omniscient attacks 'ipm', 'alie',
      'min_max', 'fang_trim') that inspect honest updates are rejected loudly.
    """
    # Reject unsupported privacy-breaking behaviors in sampled path
    _OMNISCIENT = ("ipm", "alie", "min_max", "fang_trim")
    for b in behaviors:
        b_type = b.get("type")
        if b_type in _OMNISCIENT:
            raise ValueError(
                f"Unsupported privacy-breaking omniscient behavior '{b_type}' in Poisson-sampled path. "
                "Sampled threat model protects honest updates and forbids omniscient aggregation inspection."
            )

    # Reject unregistered owned behaviors in sampled path before training
    _UNREGISTERED_SAMPLED = ("owned_trim", "owned_sign_flip")
    for b in behaviors:
        b_type = b.get("type")
        if b_type in _UNREGISTERED_SAMPLED:
            raise ValueError(
                f"Sampled owned-data attack '{b_type}' is unregistered in sampled path; "
                "only registered owned_pgd is supported."
            )

    t0 = time.time()
    n_classes = wl.n_classes

    plan = BehaviorPlan(behaviors, num_clients, int(seeds["attack"]), n_classes)
    client_run_rng = RunRng(int(seeds["client"]))
    sampling_run_rng = RunRng(int(seeds["sampling"]))
    noise_gen = torch.Generator().manual_seed(int(seeds["noise"]))

    init_model = wl.build_model(int(seeds["init"]))
    global_params = OrderedDict((k, v.detach().float().cpu().clone()) for k, v in trainable_state(init_model).items())
    keys = list(global_params.keys())

    if sampled_sizing is None:
        sampled_sizing = compute_sensitivity_for_rule(
            rule, num_clients, clip_norm, q=q, beta=trim_ratio, adjacency="add_remove"
        )
    sensitivity, k_trim, denom_fixed = sampled_sizing
    if not math.isclose(sens, sensitivity, rel_tol=1e-12):
        raise ValueError("Noise sensitivity does not match public Poisson aggregation parameters")

    evaluate_fn = wl.evaluate_fn(plan.backdoor_target())

    # Pre-identify owned attackers
    owned_ids = sorted(list(plan.owned_ids()))
    owned_enabled = len(owned_ids) > 0
    if owned_enabled:
        owned_x = torch.cat([wl.train_x[torch.as_tensor(wl.parts[c], dtype=torch.long)] for c in owned_ids], dim=0)
        owned_y = torch.cat([wl.train_y[torch.as_tensor(wl.parts[c], dtype=torch.long)] for c in owned_ids], dim=0)
    else:
        owned_x, owned_y = None, None

    prev_released_delta = None

    per_round_acc = []
    per_round_loss = []
    per_round_sens = []
    per_round_spec = []
    per_round_bal_acc = []
    per_round_auroc = []
    realised_cohort_sizes = []

    round0_upload_digest = None
    total_down_bytes = 0
    total_up_bytes = 0
    per_transfer = costs.transfer_bytes(global_params)

    for rnd in range(rounds):
        # Sample clients independently with probability q using round-scoped stream
        sampled_clients = sample_poisson_cohort(num_clients, q, seeds["sampling"], rnd)
        n_sampled = len(sampled_clients)
        realised_cohort_sizes.append(n_sampled)

        total_down_bytes += per_transfer * n_sampled

        # Local training for sampled clients
        records = {}
        for cid in sampled_clients:
            client_rng = client_run_rng.client(cid)
            flops = {"measured": {}, "analytic": {}}
            stage_clock = costs.StageClock()
            head_client = HeadClient(wl, cid, plan, client_cfg, client_rng.torch_seed(), flops, stage_clock)
            with torch_rng_scope(client_rng.torch_seed(rnd)):
                trained_p, n_ex = head_client.fit(global_params, client_cfg)
            h_delta = OrderedDict((k, trained_p[k].detach().float().cpu() - global_params[k]) for k in keys)
            records[cid] = {
                "client_state": trained_p,
                "n_examples": n_ex,
                "honest_delta": h_delta,
            }

        total_up_bytes += per_transfer * n_sampled

        # Overrides from adversarial behavior plan
        uploads = {cid: records[cid]["client_state"] for cid in sampled_clients}
        if behaviors:
            if owned_enabled:
                # Release-adaptive, owned-data-only sampled attack via PGD semantics
                coalition_honest_deltas = {}
                for cid in owned_ids:
                    if cid in records:
                        coalition_honest_deltas[cid] = records[cid]["honest_delta"]
                    else:
                        # Local honest forecast inside coalition using the exact same RNG seed
                        c_rng = client_run_rng.client(cid)
                        c_flops = {"measured": {}, "analytic": {}}
                        c_clock = costs.StageClock()
                        c_client = HeadClient(wl, cid, plan, client_cfg, c_rng.torch_seed(), c_flops, c_clock)
                        with torch_rng_scope(c_rng.torch_seed(rnd)):
                            c_p, _ = c_client.fit(global_params, client_cfg)
                        coalition_honest_deltas[cid] = OrderedDict(
                            (k, c_p[k].detach().float().cpu() - global_params[k]) for k in keys
                        )

                # Negative full-norm coalition mean update
                own_mean = torch.stack([
                    torch.cat([coalition_honest_deltas[c][k].detach().double().reshape(-1) for k in keys])
                    for c in owned_ids
                ]).mean(0)
                norm = torch.linalg.vector_norm(own_mean)
                initial = -float(clip_norm) * own_mean / norm if norm > 0 else torch.zeros_like(own_mean)

                b0 = plan.malicious[owned_ids[0]]
                kind = b0["type"]
                rho = float(len(owned_ids) / num_clients)
                attack_rnd_seed = (plan.attack_seed * 1_000_003 + rnd * 10_007) % (2 ** 63)

                if kind == "owned_pgd":
                    res = ascent_upload(
                        weight=global_params[keys[0]],
                        bias=global_params[keys[1]],
                        owned_x=owned_x,
                        owned_y=owned_y,
                        initial_delta=initial,
                        clip_norm=clip_norm,
                        coalition_fraction=rho,
                        seed=attack_rnd_seed,
                        released_delta=prev_released_delta,
                        steps=int(b0.get("steps", 20)),
                        restarts=int(b0.get("restarts", 3)),
                        step_ratio=float(b0.get("step_ratio", 0.25)),
                    )
                    malicious_delta = res["delta"]
                elif kind in ("owned_trim", "owned_sign_flip"):
                    raise ValueError(
                        f"Sampled owned-data attack '{kind}' is unregistered in sampled path; "
                        "only registered owned_pgd is supported."
                    )
                else:
                    raise ValueError(f"Unknown owned attack type: {kind}")

                malicious_upload = OrderedDict()
                at = 0
                for k in keys:
                    sz = global_params[k].numel()
                    malicious_upload[k] = (
                        global_params[k].float()
                        + malicious_delta[at : at + sz].reshape(global_params[k].shape).float()
                    )
                    at += sz

                # Only sampled malicious clients transmit
                for cid in sampled_clients:
                    if cid in owned_ids:
                        uploads[cid] = OrderedDict((k, v.clone()) for k, v in malicious_upload.items())
            else:
                uploads.update(plan.upload_overrides(records, global_params, rnd))

        if round0_upload_digest is None:
            if uploads:
                round0_upload_digest = state_digest(uploads[c] for c in sorted(uploads))
            else:
                round0_upload_digest = "empty_cohort_r0"

        # Server-side joint L2 clipping to clip_norm
        clipped_deltas = []
        for cid in sorted(uploads):
            raw_delta = OrderedDict((k, uploads[cid][k].detach().float().cpu() - global_params[k]) for k in keys)
            c_delta, _ = clip_l2_norm(raw_delta, clip_norm)
            clipped_deltas.append(c_delta)

        # Fixed-denominator aggregation
        reduced = OrderedDict()
        if rule == "mean":
            for k in keys:
                if n_sampled == 0:
                    reduced[k] = torch.zeros_like(global_params[k])
                else:
                    stacked = torch.stack([d[k] for d in clipped_deltas], dim=0)
                    reduced[k] = stacked.sum(dim=0) / denom_fixed
        elif rule == "trimmed_mean":
            for k in keys:
                if n_sampled <= 2 * k_trim:
                    reduced[k] = torch.zeros_like(global_params[k])
                else:
                    stacked = torch.stack([d[k] for d in clipped_deltas], dim=0)
                    s_stacked, _ = torch.sort(stacked, dim=0)
                    retained = s_stacked[k_trim : n_sampled - k_trim]
                    reduced[k] = retained.sum(dim=0) / denom_fixed
        else:
            raise ValueError(f"Unsupported rule: {rule}")

        # Central DP Gaussian noise addition
        if mode == "central":
            noise_std = float(z_config * sens)
            for k in keys:
                noise = torch.empty_like(reduced[k])
                noise.normal_(mean=0.0, std=noise_std, generator=noise_gen)
                reduced[k] = reduced[k] + noise

        # Update global parameters
        for k in keys:
            global_params[k] = global_params[k] + reduced[k]

        # Record public released delta for subsequent round's attack forecast
        prev_released_delta = torch.cat([
            reduced[k].detach().double().reshape(-1) for k in keys
        ])

        # Evaluate model on test split (server_round is 1-indexed to match production coordinator)
        eval_loss, eval_metrics = evaluate_fn(rnd + 1, global_params)
        acc_val = round(float(eval_metrics.get("accuracy", 0.0)), 6)
        loss_val = float(eval_loss)
        auc_val = round(float(eval_metrics.get("auc", 0.0)), 6) if eval_metrics.get("auc") is not None else None
        sens_val = round(float(eval_metrics.get("sensitivity", 0.0)), 6) if eval_metrics.get("sensitivity") is not None else None
        spec_val = round(float(eval_metrics.get("specificity", 0.0)), 6) if eval_metrics.get("specificity") is not None else None
        bal_acc_val = round(float(eval_metrics.get("balanced_accuracy", 0.0)), 6) if eval_metrics.get("balanced_accuracy") is not None else None

        per_round_acc.append(acc_val)
        per_round_loss.append(loss_val)
        per_round_sens.append(sens_val)
        per_round_spec.append(spec_val)
        per_round_bal_acc.append(bal_acc_val)
        per_round_auroc.append(auc_val)

    wall_s = round(time.time() - t0, 3)
    final_head_digest = state_digest([global_params])

    return {
        "per_round_acc": per_round_acc,
        "per_round_loss": per_round_loss,
        "per_round_sens": per_round_sens,
        "per_round_spec": per_round_spec,
        "per_round_bal_acc": per_round_bal_acc,
        "per_round_auroc": per_round_auroc,
        "final_acc": per_round_acc[-1] if per_round_acc else None,
        "final_auc": per_round_auroc[-1] if per_round_auroc else None,
        "final_sens": per_round_sens[-1] if per_round_sens else None,
        "final_spec": per_round_spec[-1] if per_round_spec else None,
        "final_bal_acc": per_round_bal_acc[-1] if per_round_bal_acc else None,
        "round0_upload_digest": round0_upload_digest,
        "final_head_digest": final_head_digest,
        "realised_cohort_sizes": realised_cohort_sizes,
        "comm_bytes_total": total_down_bytes + total_up_bytes,
        "wall_s": wall_s,
    }


# ======================================================================================
# Main Configuration Runner
# ======================================================================================

def run_configuration(
    cfg_path: str,
    results_dir: str,
    features_path: str,
    git_commit: str,
    git_dirty: bool = False,
) -> str:
    """Run one configuration suite (reps x 2 conditions x 4 cells)."""
    with open(cfg_path) as fh:
        config = json.load(fh)

    cfg_name = config["name"]
    role = config.get("role", "exploratory")
    seed_base = int(config["seed_base"])
    reps = int(config["reps"])
    first_rep = int(config.get("first_rep", 0))
    if first_rep < 0:
        raise ValueError("first_rep must be nonnegative")
    wl_cfg = config["workload"]
    fed_cfg = config["federation"]
    client_cfg = config["client"]
    server_cfg = config["server"]
    privacy_cfg = config["privacy"]
    attack_cfg = config["attack"]

    num_clients = int(fed_cfg["num_clients"])
    rounds = int(fed_cfg["rounds"])
    partition_type = fed_cfg["partition"]["type"]
    alpha = float(fed_cfg["partition"].get("alpha", 0.5)) if partition_type == "dirichlet" else None
    local_epochs = int(client_cfg["local_epochs"])
    lr = float(client_cfg["lr"])
    clip_norm = float(server_cfg["clip_norm"])
    trim_ratio = float(server_cfg["rule_params"]["trim_ratio"])
    target_epsilon = float(privacy_cfg["epsilon"])
    delta = float(privacy_cfg["delta"])
    attack_type = attack_cfg["type"]
    attack_fraction = float(attack_cfg["fraction"])
    attack_params = dict(attack_cfg["params"]) if "params" in attack_cfg else None
    attack_scale = float(attack_cfg["scale"]) if ("scale" in attack_cfg and attack_params is None) else None

    # Check for Poisson client sampling configuration
    part_cfg = config.get("participation")
    has_participation = part_cfg is not None
    q = float(part_cfg["q"]) if has_participation else 1.0
    adjacency = str(part_cfg.get("adjacency", "add_remove")) if has_participation else "replace_one"

    # Precondition validation for participation
    if has_participation:
        if not (0.0 < q <= 1.0):
            raise ValueError(f"Participation rate q must be in (0, 1], got {q}")
        if adjacency != "add_remove":
            raise ValueError(f"Participation adjacency must be 'add_remove', got {adjacency!r}")
        if attack_type in ("owned_trim", "owned_sign_flip"):
            raise ValueError(
                f"Sampled owned-data attack '{attack_type}' is unregistered in sampled path; "
                "only registered owned_pgd is supported."
            )
        if attack_type in ("ipm", "alie", "min_max", "fang_trim"):
            raise ValueError(
                f"Unsupported privacy-breaking omniscient behavior '{attack_type}' in Poisson-sampled path. "
                "Sampled threat model protects honest updates and forbids omniscient aggregation inspection."
            )

        sampled_sizing = {
            rule: compute_sensitivity_for_rule(
                rule, num_clients, clip_norm, q=q, beta=trim_ratio, adjacency="add_remove"
            )
            for rule in ("mean", "trimmed_mean")
        }
        sens_trim_val, k_trim_pre, d_trim_pre = sampled_sizing["trimmed_mean"]
        sens_mean_val, _, d_mean_val = sampled_sizing["mean"]
        z_config = compute_noise_multiplier(target_epsilon, q, rounds, delta)
        accounted_eps_config = float(get_epsilon(compute_rdp(q, z_config, rounds), delta)[0])
    else:
        z_config = float(required_noise_multiplier(target_epsilon, 1.0, rounds, delta))
        accounted_eps_config = float(get_epsilon(compute_rdp(1.0, z_config, rounds), delta)[0])

    os.makedirs(results_dir, exist_ok=True)
    out_json = os.path.join(results_dir, f"{cfg_name}.json")
    out_log = os.path.join(results_dir, f"{cfg_name}.log")

    print(f"\n{'='*70}")
    print(f"STARTING CONFIGURATION: {cfg_name} [{role}] (harness: run_v2)")
    print(
        f"Clients={num_clients}, Byzantine={attack_fraction*100:.0f}%, Epsilon={target_epsilon}, "
        f"Partition={partition_type}, Participation={q if has_participation else 'full (1.0)'}"
    )
    print(f"Target file: {out_json}")
    print(f"{'='*70}")

    t_start = time.time()
    records = []
    log_lines = []

    cell_specs = [
        ("Q00", "none", "mean", 0.0),
        ("Q10", "central", "mean", 0.0),
        ("Q01", "none", "trimmed_mean", trim_ratio),
        ("Q11", "central", "trimmed_mean", trim_ratio),
    ]

    features_path = wl_cfg.get("features_path", features_path)
    expanded_features_path = os.path.expanduser(features_path)
    if not os.path.isabs(expanded_features_path) and not os.path.exists(expanded_features_path):
        repo_features_path = os.path.join(REPO_ROOT, expanded_features_path)
        if os.path.exists(repo_features_path):
            expanded_features_path = repo_features_path
    with open(expanded_features_path, "rb") as fh:
        features_sha256 = hashlib.sha256(fh.read()).hexdigest()

    n_train, n_test, feat_dim, n_classes = None, None, None, None

    is_writer_partition = (partition_type == "writer")
    writer_wl = None
    if is_writer_partition:
        writer_wl_cfg = {
            "seed": seed_base,
            "seeds": {
                "partition": seed_base,
                "init": seed_base,
                "client": seed_base,
                "attack": int(config.get("attack_seed_base", 9000)),
                "noise": int(config.get("noise_seed_base", 10000)),
            },
            "workload": {
                "dataset": wl_cfg["dataset"],
                "features_path": expanded_features_path,
                "balance": bool(wl_cfg.get("balance", False)),
                "head": wl_cfg.get("head", {"type": "linear", "hidden": 128}),
            },
            "federation": {
                "num_clients": num_clients,
                "rounds": rounds,
                "partition": {"type": "writer", "alpha": alpha or 0.5},
            },
        }
        writer_wl = WriterFeatureHeadWorkload(writer_wl_cfg)
        n_train = writer_wl.total_train_samples
        n_test = writer_wl.total_test_samples
        feat_dim = writer_wl.feat_dim
        n_classes = writer_wl.n_classes

    for rep in range(first_rep, first_rep + reps):
        seeds = {
            "partition": seed_base + rep,
            "init": seed_base + rep,
            "client": seed_base + rep,
            "attack": int(config.get("attack_seed_base", 9000)) + rep,
            "noise": int(config.get("noise_seed_base", 10000)) + rep,
        }
        if has_participation:
            seeds["sampling"] = int(config.get("sampling_seed_base", 11000)) + rep

        # Seed each replicate's partition independently
        if has_participation:
            poisson_wl_cfg = {
                "seed": seed_base + rep,
                "seeds": seeds,
                "workload": {
                    "dataset": wl_cfg["dataset"],
                    "features_path": expanded_features_path,
                    "balance": bool(wl_cfg["balance"]),
                    "head": {"type": "linear", "hidden": 128},
                },
                "federation": {
                    "num_clients": num_clients,
                    "rounds": rounds,
                    "partition": {"type": partition_type, "alpha": alpha or 0.5},
                },
            }
            rep_wl = FeatureHeadWorkload(poisson_wl_cfg)
            n_train = int(len(rep_wl.train_y))
            n_test = int(len(rep_wl.test_y))
            feat_dim = rep_wl.feat_dim
            n_classes = rep_wl.n_classes
        elif is_writer_partition:
            rep_wl = writer_wl
        else:
            rep_wl = None

        for attacked in (False, True):
            quartet_round0_digest = None
            quartet_z = None

            for cell, mode, rule, trim in cell_specs:
                behaviors = [
                    {
                        "type": attack_type,
                        "fraction": attack_fraction,
                        **({"scale": attack_scale} if attack_params is None else attack_params),
                    }
                ] if attacked else []

                plan = BehaviorPlan(behaviors, num_clients, int(seeds["attack"]), n_classes or 2)
                attacker_ids = sorted(list(plan.malicious_ids()))

                if has_participation:
                    # Poisson client sampling execution path
                    sens, k_eff, d_eff = sampled_sizing[rule]

                    cell_res = run_poisson_simulation_cell(
                        wl=rep_wl,
                        num_clients=num_clients,
                        rounds=rounds,
                        client_cfg={
                            "algorithm": client_cfg.get("algorithm", "fedavg"),
                            "local_epochs": local_epochs,
                            "lr": lr,
                            "batch_size": client_cfg.get("batch_size"),
                            "proximal_mu": float(client_cfg.get("proximal_mu", 0.0)),
                        },
                        clip_norm=clip_norm,
                        rule=rule,
                        trim_ratio=trim,
                        mode=mode,
                        q=q,
                        z_config=z_config,
                        sens=sens,
                        behaviors=behaviors,
                        seeds=seeds,
                        sampled_sizing=sampled_sizing[rule],
                    )

                    r0_digest = cell_res["round0_upload_digest"]
                    final_head_digest = cell_res["final_head_digest"]
                    wall_s = cell_res["wall_s"]
                    per_round_acc = cell_res["per_round_acc"]
                    per_round_loss = cell_res["per_round_loss"]
                    final_acc = cell_res["final_acc"]
                    final_auc = cell_res["final_auc"]
                    final_sens = cell_res["final_sens"]
                    final_spec = cell_res["final_spec"]
                    final_bal_acc = cell_res["final_bal_acc"]
                    final_auroc = cell_res["final_auc"]
                    realised_sizes = cell_res["realised_cohort_sizes"]
                    comm_bytes = cell_res["comm_bytes_total"]
                    z_run = z_config

                else:
                    # Standard v1 execution path through production engine
                    t_cell0 = time.time()
                    engine_cfg = {
                        "seed": seed_base,
                        "seeds": {k: seeds[k] for k in ("partition", "init", "client", "attack", "noise")},
                        "workload": {
                            "dataset": wl_cfg["dataset"],
                            "features_path": expanded_features_path,
                            "balance": bool(wl_cfg["balance"]),
                            "head": {"type": "linear", "hidden": 128},
                        },
                        "federation": {
                            "num_clients": num_clients,
                            "rounds": rounds,
                            "partition": {"type": "iid" if is_writer_partition else partition_type, "alpha": alpha or 0.5},
                        },
                        "client": {
                            "algorithm": client_cfg.get("algorithm", "fedavg"),
                            "local_epochs": local_epochs,
                            "lr": lr,
                        },
                        "server": {
                            "clip_norm": clip_norm,
                            "rule": rule,
                            "rule_params": {"trim_ratio": trim},
                            "optimizer": {"type": "none", "lr": 0.01},
                        },
                        "privacy": {
                            "mode": mode,
                            "epsilon": target_epsilon,
                            "delta": delta,
                            "adjacency": "replace_one",
                        },
                        "behaviors": behaviors,
                    }

                    if is_writer_partition:
                        rec = engine_run(engine_cfg, workload=writer_wl)
                    else:
                        rec = engine_run(engine_cfg)
                    wall_s = round(time.time() - t_cell0, 3)

                    r0_digest = rec["meta"]["round0_upload_digest"]
                    final_head_digest = rec["meta"]["final_digest"]
                    z_run = rec["meta"]["noise_multiplier"]

                    wl_meta = rec["meta"]["workload"]
                    n_train = wl_meta["n_train"]
                    n_test = wl_meta["n_test"]
                    feat_dim = wl_meta["feat_dim"]
                    n_classes = wl_meta["n_classes"]

                    sens = replace_one_sensitivity(rule, num_clients, clip_norm, trim_ratio=trim)

                    per_round_acc = [round(l["accuracy"], 6) for l in rec["rounds"]]
                    per_round_loss = [l["loss"] for l in rec["rounds"]]
                    final_acc = per_round_acc[-1]
                    final_auc = round(rec["rounds"][-1]["auc"], 6) if rec["rounds"][-1]["auc"] is not None else None

                    last_r = rec["rounds"][-1]
                    final_sens = round(float(last_r["sensitivity"]), 6) if last_r.get("sensitivity") is not None else None
                    final_spec = round(float(last_r["specificity"]), 6) if last_r.get("specificity") is not None else None
                    final_bal_acc = round(float(last_r["balanced_accuracy"]), 6) if last_r.get("balanced_accuracy") is not None else None
                    final_auroc = round(float(last_r["auroc"]), 6) if last_r.get("auroc") is not None else (round(float(last_r["auc"]), 6) if last_r.get("auc") is not None else None)
                    final_auc = final_auroc
                    realised_sizes = [num_clients] * rounds
                    comm_bytes = rec["meta"]["totals"]["down_bytes"] + rec["meta"]["totals"]["up_bytes"]

                # Digest and z verification across quartet
                if quartet_round0_digest is None:
                    quartet_round0_digest = r0_digest
                else:
                    if r0_digest != quartet_round0_digest:
                        raise RuntimeError(
                            f"Quartet round0 digest mismatch rep={rep} att={attacked}: "
                            f"{r0_digest} vs {quartet_round0_digest}"
                        )

                if quartet_z is None:
                    quartet_z = z_run

                if is_writer_partition and writer_wl is not None:
                    client_sizes = list(writer_wl.client_sizes)
                elif partition_type == "iid":
                    base_sz = n_train // num_clients
                    rem = n_train % num_clients
                    client_sizes = [base_sz + (1 if i < rem else 0) for i in range(num_clients)]
                else:
                    client_sizes = None

                rec_out = {
                    "cell": cell,
                    "privacy": mode != "none",
                    "rule": rule,
                    "clients": num_clients,
                    "rounds": rounds,
                    "local_epochs": local_epochs,
                    "lr": lr,
                    "clip": clip_norm,
                    "trim_ratio": trim if rule == "trimmed_mean" else 0.0,
                    "partition": partition_type,
                    "alpha": alpha,
                    "client_sizes": client_sizes,
                    "noise_multiplier": z_config,
                    "noise_applied": mode != "none",
                    "sensitivity": sens,
                    "dp_sensitivity": sens,
                    "l2_sensitivity": sens,
                    "noise_std": float(z_config * sens) if mode != "none" else 0.0,
                    "target_epsilon": target_epsilon,
                    "delta": delta,
                    "accounted_epsilon": accounted_eps_config,
                    "attack": attack_type if attacked else None,
                    "attack_fraction": attack_fraction if attacked else 0.0,
                    "attack_scale": attack_scale if attacked else None,
                    "attack_params": attack_params if attacked else None,
                    "attacker_ids": attacker_ids if attacked else [],
                    "seeds": seeds,
                    "round0_upload_digest": r0_digest,
                    "final_head_digest": final_head_digest,
                    "chance_accuracy": round(1.0 / n_classes, 4),
                    "per_round_accuracy": per_round_acc,
                    "final_accuracy": final_acc,
                    "sensitivity_metric": final_sens,
                    "specificity_metric": final_spec,
                    "auroc_metric": final_auroc,
                    "balanced_accuracy_metric": final_bal_acc,
                    "specificity": final_spec,
                    "auroc": final_auroc,
                    "balanced_accuracy": final_bal_acc,
                    "final_sensitivity": final_sens,
                    "final_specificity": final_spec,
                    "final_auroc": final_auroc,
                    "final_balanced_accuracy": final_bal_acc,
                    "per_round_loss": per_round_loss,
                    "final_auc": final_auc,
                    "comm_bytes_total": comm_bytes,
                    "wall_seconds": wall_s,
                    "rep": rep,
                    "harness": "run_v2",
                }
                if has_participation:
                    rec_out["realised_cohort_sizes"] = realised_sizes
                records.append(rec_out)

                msg = (
                    f"rep {rep:2d} {'att' if attacked else 'cln'} {cell} "
                    f"acc={final_acc:.4f} sens={final_sens} spec={final_spec} "
                    f"auc={final_auc} loss={per_round_loss[-1]:.4f} wall={wall_s:.2f}s"
                )
                print(msg)
                log_lines.append(msg)

    total_wall = time.time() - t_start
    print(f"Completed {len(records)} runs in {total_wall:.1f}s ({total_wall/len(records):.3f}s/cell)")

    prov = get_research_provenance(cfg_path)
    out_obj = {
        "meta": {
            "study": config.get("study", "capstone matched privacy x robustness quartets (sign-flip extension v2)"),
            "name": config.get("name", cfg_name),
            "role": role,
            "harness": "run_v2",
            "harness_version": "2.0",
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "research_git_commit": prov["research_git_commit"],
            "research_git_dirty": prov["research_git_dirty"],
            "harness_sha256": prov["harness_sha256"],
            "config_sha256": prov["config_sha256"],
            "torch_version": torch.__version__,
            "platform": platform.platform(),
            "features": wl_cfg.get("features_path", features_path),
            "features_sha256": features_sha256,
            "dataset": wl_cfg.get("dataset"),
            "balance": bool(wl_cfg.get("balance", False)),
            "balanced": bool(wl_cfg.get("balance", False)),
            "n_train": n_train,
            "n_test": n_test,
            "feat_dim": feat_dim,
            "n_classes": n_classes,
            "clients": num_clients,
            "client_sizes": list(writer_wl.client_sizes) if (is_writer_partition and writer_wl is not None) else None,
            "rounds": rounds,
            "local_epochs": local_epochs,
            "lr": lr,
            "clip": clip_norm,
            "trim_ratio": trim_ratio,
            "target_epsilon": target_epsilon,
            "delta": delta,
            "sampling_rate_q": q if has_participation else 1.0,
            "adjacency": "add_remove" if has_participation else "replace-one",
            "attack": attack_type,
            "attack_fraction": attack_fraction,
            "attack_scale": attack_scale,
            "attack_params": attack_params,
            "attack_placement": "before common server-side clipping",
            "partition": partition_type,
            "alpha": alpha,
            "seed_base": seed_base,
            "first_rep": first_rep,
            "attack_seed_base": int(config.get("attack_seed_base", 9000)),
            "noise_seed_base": int(config.get("noise_seed_base", 10000)),
            "reps": reps,
            "total_seconds": round(total_wall, 1),
            "date": time.strftime("%Y-%m-%d %H:%M %Z"),
            "metric_definitions": METRIC_DEFINITIONS,
        },
        "records": records,
    }

    if is_writer_partition and writer_wl is not None:
        out_obj["meta"]["writer_ids_digest"] = writer_wl.writer_ids_digest
        out_obj["meta"]["client_slices_digest"] = writer_wl.client_slices_digest
        out_obj["meta"]["writer_sizes_summary"] = {
            "min": int(min(writer_wl.client_sizes)),
            "max": int(max(writer_wl.client_sizes)),
            "mean": float(statistics.fmean(writer_wl.client_sizes)),
        }

    if has_participation:
        out_obj["meta"]["sampling_seed_base"] = int(config.get("sampling_seed_base", 11000))
        out_obj["meta"]["bound_reference"] = "notes/privacy-dp/2026-11-18-addremove-trimmed-mean-bound.md"
        out_obj["meta"]["add_remove_bound"] = {
            "plain_mean": f"C/(q*N) = {clip_norm}/({q}*{num_clients}) = {sens_mean_val:.6f}",
            "trimmed_mean": f"sqrt(2)*C/(q*N - 2k) with k={k_trim_pre}, D={d_trim_pre:.1f} = {sens_trim_val:.6f}",
            "k": k_trim_pre,
            "D": d_trim_pre,
        }

    with open(out_json, "w") as fh:
        json.dump(out_obj, fh, indent=2)

    with open(out_log, "w") as fh:
        fh.write("\n".join(log_lines) + "\n")

    print(f"Wrote record: {out_json}")
    print(f"Wrote log: {out_log}")
    return out_json


# ======================================================================================
# Analysis logic
# ======================================================================================

def analyze_directory(results_dir: str) -> Dict[str, Any]:
    """Analyze run records in results_dir."""
    print(f"\n{'='*70}")
    print(f"ANALYZING RESULTS IN: {results_dir}")
    print(f"{'='*70}")

    def analyse_file(path: str) -> Optional[Dict[str, Any]]:
        with open(path) as fh:
            data = json.load(fh)
        if not isinstance(data, dict) or "meta" not in data or "records" not in data:
            return None
        meta, recs = data["meta"], data["records"]
        by = {}
        for r in recs:
            by[(r["rep"], r["attack"] is not None, r["cell"])] = r
        reps = sorted({r["rep"] for r in recs})
        problems = []
        for rep in reps:
            for att in (False, True):
                quartet = [by.get((rep, att, c)) for c in CELLS]
                if any(q is None for q in quartet):
                    problems.append(f"rep {rep} {'attacked' if att else 'clean'}: missing cells")
                    continue
                if len({q["round0_upload_digest"] for q in quartet}) != 1:
                    problems.append(f"rep {rep} {'attacked' if att else 'clean'}: round-0 uploads differ")
                if len({q["noise_multiplier"] for q in quartet}) != 1:
                    problems.append(f"rep {rep} {'attacked' if att else 'clean'}: z differs within quartet")

        def acc(rep, att, c):
            return 100.0 * by[(rep, att, c)]["final_accuracy"]

        ok = [rep for rep in reps if all((rep, a, c) in by for a in (False, True) for c in CELLS)]
        cells = {
            f"{c}_{'attacked' if a else 'clean'}": stats([acc(r, a, c) for r in ok])
            for a in (False, True) for c in CELLS
        }
        contrasts = {
            "benefit_private_attacked": stats([acc(r, True, "Q11") - acc(r, True, "Q10") for r in ok]),
            "benefit_nonprivate_attacked": stats([acc(r, True, "Q01") - acc(r, True, "Q00") for r in ok]),
            "interaction_attacked": stats([
                acc(r, True, "Q11") - acc(r, True, "Q10") - acc(r, True, "Q01") + acc(r, True, "Q00")
                for r in ok
            ]),
            "interaction_clean": stats([
                acc(r, False, "Q11") - acc(r, False, "Q10") - acc(r, False, "Q01") + acc(r, False, "Q00")
                for r in ok
            ]),
        }
        for c in CELLS:
            contrasts[f"degradation_{c}"] = stats([acc(r, False, c) - acc(r, True, c) for r in ok])
        for v in contrasts.values():
            lo, hi = v["mean"] - v["half_width_95"], v["mean"] + v["half_width_95"]
            v["ci95"] = [lo, hi]
            v["verdict"] = "positive" if lo > 0 else "negative" if hi < 0 else "unresolved"
        cost = {
            c: {
                "comm_bytes_total": by[(ok[0], False, c)]["comm_bytes_total"],
                "wall_seconds_mean": round(
                    statistics.fmean(by[(r, a, c)]["wall_seconds"] for r in ok for a in (False, True)), 3
                ),
            }
            for c in CELLS
        } if ok else {}
        any_rec = next((r for r in recs if r.get("accounted_epsilon") is not None), recs[0])
        any_rec_z = next((r for r in recs if r.get("noise_multiplier", 0.0) > 0), recs[0])
        base_name = os.path.basename(path)
        is_primary = base_name in ("signflip_main_n80_eps1.json", "c3_signflip_main_n80_eps1.json", "main_n80_eps1.json")
        return {
            "role": "confirmatory" if is_primary else "exploratory",
            "config": {
                k: meta.get(k) for k in (
                    "clients", "target_epsilon", "partition", "alpha", "attack_fraction",
                    "attack_scale", "clip", "trim_ratio", "rounds", "n_train", "n_test",
                    "reps", "seed_base", "sampling_rate_q", "adjacency"
                )
            },
            "noise_multiplier": any_rec_z["noise_multiplier"],
            "accounted_epsilon": any_rec.get("accounted_epsilon"),
            "complete_seeds": len(ok),
            "problems": problems,
            "total_seconds": meta.get("total_seconds", 0.0),
            "cells": cells,
            "contrasts": contrasts,
            "cost_per_cell": cost,
        }

    configs, missing = {}, []
    for json_file in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        if os.path.basename(json_file) in ("final_summary.json", "signflip_summary.json"):
            continue
        name = os.path.basename(json_file)[:-5]
        res = analyse_file(json_file)
        if res is not None:
            configs[name] = res

    summary = {
        "harness": "run_v2",
        "configs": configs,
        "missing_configs": missing,
    }

    sum_path = os.path.join(results_dir, "final_summary.json")
    with open(sum_path, "w") as fh:
        json.dump(summary, fh, indent=2)

    return summary


def main():
    parser = argparse.ArgumentParser(description="Federated Learning Harness v2 with Poisson Sampling & Extra Metrics")
    parser.add_argument("--config", type=str, help="Path to one configuration JSON to run")
    parser.add_argument("--analyze", action="store_true", help="Run analysis only on existing results")
    parser.add_argument("--features", type=str, default="features/kermany_resnet18.pt", help="Path to features.pt")
    parser.add_argument("--results-dir", type=str, default="research/results/capstone/run_v2", help="Directory for results")
    parser.add_argument("--allow-dirty", action="store_true", help="Allow running on dirty repository (marks meta.git_dirty = true)")
    args = parser.parse_args()

    results_dir = os.path.abspath(args.results_dir) if os.path.isabs(args.results_dir) else os.path.join(REPO_ROOT, args.results_dir)

    if args.analyze:
        analyze_directory(results_dir)
        sys.exit(0)

    commit, git_dirty = check_git_clean(allow_dirty=args.allow_dirty)
    print(f"Repository check: {'dirty (allowed)' if git_dirty else 'clean'} at commit {commit}")

    if args.config:
        cfg_path = os.path.abspath(args.config) if os.path.isabs(args.config) else os.path.join(REPO_ROOT, args.config)
        run_configuration(cfg_path, results_dir, args.features, commit, git_dirty)
        analyze_directory(results_dir)
        sys.exit(0)

    parser.print_help()


if __name__ == "__main__":
    main()
