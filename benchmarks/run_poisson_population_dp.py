#!/usr/bin/env python3
"""Client-level central DP at population scale with real Poisson client sampling.

What this measures
------------------
A linear probe on frozen ImageNet ResNet-18 features of CIFAR-10 (5,130 parameters), trained by
DP-FedAvg over a simulated population of N clients, where every round samples each client
independently with probability q (Poisson sampling). The accountant's subsampling amplification
is therefore earned by the run, not assumed.

Mechanism (one round)
---------------------
1. S_t = {i : U_i < q}, U_i iid uniform, fresh every round.
2. Each sampled client runs ``local_steps`` full-batch gradient steps from the global model and
   returns its update, clipped jointly to L2 norm C.
3. Fixed-denominator estimate: (sum of clipped updates) / (q * N). The realised cohort size never
   enters the estimate or the noise scale.
4. Gaussian noise of per-coordinate std z * C / (q * N) is added.
5. Global model += server_lr * noisy estimate.

Privacy statement
-----------------
Adjacency is add/remove of one client; the sum has L2 sensitivity C. Each round is a sampled
Gaussian mechanism with rate q and noise multiplier z, composed over T rounds by the platform's
RDP accountant (``fedlearn.privacy.dp_accountant``). delta is fixed below 1/N.

Relation to the production path
-------------------------------
The matrix runs a vectorised implementation of steps 1-5 written here, because the production
simulator trains one client at a time and the full matrix would take hours through it. The
accountant, the partitioner (``fedlearn.simulation.partition.dirichlet_partition``) and the canary
estimate (``fedlearn.privacy.audit.canary_audit``) are the production ones. The ``production``
stage runs the reference cell through ``SimulatedFederation`` (Poisson sampling), ``FLCoordinator``,
``ComposedStrategy`` (mean, add/remove, fixed denominator) and ``LocalTrainer`` on the same
partitions, and compares it with the vectorised result for that cell.

Stages
------
tune        pre-declared grid on a validation split at one reference cell
matrix      N x q x T x privacy level x seed, reported on the official test split
reference   the same pipeline at N = 20, q = 1 (no amplification)
audit       canary runs: honest noise, and controls that under-noise on purpose
production  the reference cell through the production simulator and strategy
check       independent quadrature check of the accountant's RDP at every (q, z) used

Run: ``PYTHONPATH=framework/src python research/benchmarks/run_poisson_population_dp.py``
"""
from __future__ import annotations
import sys
from pathlib import Path
_BUNDLE_FW = Path(__file__).resolve().parent.parent / 'framework' / 'src'
if _BUNDLE_FW.exists() and str(_BUNDLE_FW) not in sys.path:
    sys.path.insert(0, str(_BUNDLE_FW))


import argparse
import itertools
import json
import math
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "framework" / "src"))
sys.path.insert(0, str(REPO_ROOT / "research" / "benchmarks"))

from fedlearn.privacy.audit import canary_audit  # noqa: E402
from fedlearn.privacy.dp_accountant import (  # noqa: E402
    _compute_rdp_single,
    compute_rdp,
    get_epsilon,
    required_noise_multiplier,
)
from fedlearn.simulation.partition import dirichlet_partition  # noqa: E402

CACHE = REPO_ROOT / "research" / "cache" / "cifar10_resnet18_imagenet112_features.pt"
OUT_DIR = REPO_ROOT / "research" / "results" / "subsampled-dp"

NUM_CLASSES = 10
FEATURE_DIM = 512
PARAM_DIM = NUM_CLASSES * FEATURE_DIM + NUM_CLASSES  # 5130
POOL_SIZE = 45_000  # federated pool: CIFAR-10 train indices [0, 45000)
VAL_SIZE = 5_000    # validation: CIFAR-10 train indices [45000, 50000)
DELTA = 1e-5
ALPHA = 0.5

# Pre-declared before any run. Tuned once, at the reference cell, on the validation split.
TUNE_GRID_PASS1 = {
    "local_steps": [1, 5],
    "local_lr": [0.002, 0.01, 0.05],
    "clip_norm": [0.05, 0.2, 1.0],
    "server_lr": [1.0, 4.0],
}
# Pass 2 declared in PLAN.md section 11.5 (Task D1)
TUNE_GRID_PASS2 = {
    "local_steps": [1, 5],
    "local_lr": [0.05, 0.1, 0.2, 0.4],
    "clip_norm": [0.05, 0.2],
    "server_lr": [1.0, 4.0],
}
TUNE_GRID = TUNE_GRID_PASS1
REFERENCE_CELL = {"num_clients": 1000, "q": 0.05, "rounds": 50, "epsilon": 4.0}
TUNE_SEEDS = [9000, 9001, 9002]
EVAL_SEEDS = [9100, 9101, 9102, 9103, 9104]
AUDIT_SEED = 9200

MATRIX_CLIENTS = [1000, 5000, 10000]
MATRIX_Q = [0.01, 0.05]
MATRIX_ROUNDS = [50, 200]
MATRIX_EPSILON: List[Optional[float]] = [None, 1.0, 2.0, 4.0, 8.0]  # None = no noise, same sampling and clip
EVAL_ROUNDS = (1, 5, 10, 25, 50, 100, 200)


# --------------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------------
def load_features() -> Dict[str, torch.Tensor]:
    """Frozen ImageNet ResNet-18 features for all 50,000 train and 10,000 test images (cached)."""
    if CACHE.exists():
        return torch.load(CACHE, weights_only=True)
    from run_production_fl_benchmark import extract_real_cifar10_resnet_features

    t0 = time.perf_counter()
    train_x, train_y, test_x, test_y = extract_real_cifar10_resnet_features(50_000, 10_000)
    blob = {
        "train_x": train_x.float().contiguous(), "train_y": train_y.long().contiguous(),
        "test_x": test_x.float().contiguous(), "test_y": test_y.long().contiguous(),
    }
    assert blob["train_x"].shape == (50_000, FEATURE_DIM) and blob["test_x"].shape == (10_000, FEATURE_DIM)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, CACHE)
    print(f"extracted and cached features in {time.perf_counter() - t0:.1f}s -> {CACHE}")
    return blob


_PART_CACHE: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray, list]] = {}


def _partition(pool_y: torch.Tensor, num_clients: int, seed: int):
    """(sizes, padded index matrix, padding mask, raw partitions) for one (N, seed); cached."""
    key = (int(num_clients), int(seed))
    if key not in _PART_CACHE:
        parts = [np.asarray(p, dtype=np.int64) for p in dirichlet_partition(
            pool_y.numpy(), num_clients=num_clients, alpha=ALPHA, seed=seed, min_partition_size=1)]
        sizes = np.array([len(p) for p in parts], dtype=np.int64)
        idx = np.zeros((num_clients, int(sizes.max())), dtype=np.int64)
        mask = np.zeros((num_clients, int(sizes.max())), dtype=np.float32)
        for cid, p in enumerate(parts):
            idx[cid, :len(p)] = p
            mask[cid, :len(p)] = 1.0
        _PART_CACHE[key] = (sizes, idx, mask, parts)
    return _PART_CACHE[key]


# --------------------------------------------------------------------------------------------
# accounting
# --------------------------------------------------------------------------------------------
_Z_CACHE: Dict[Tuple[float, float, int], Tuple[float, float]] = {}


def noise_for(epsilon: float, q: float, rounds: int) -> Tuple[float, float]:
    """(z, accounted epsilon) for the target at (q, rounds, DELTA), from the platform accountant."""
    key = (float(epsilon), float(q), int(rounds))
    if key not in _Z_CACHE:
        z = float(required_noise_multiplier(float(epsilon), float(q), int(rounds), DELTA))
        accounted = float(get_epsilon(compute_rdp(float(q), z, int(rounds)), DELTA)[0])
        _Z_CACHE[key] = (z, accounted)
    return _Z_CACHE[key]


def quadrature_rdp(q: float, sigma: float, alpha: float) -> float:
    """RDP of one sampled Gaussian mechanism at order alpha by direct numerical integration.

    D_alpha(mu || mu0) with mu0 = N(0, sigma^2), mu = (1 - q) mu0 + q N(1, sigma^2):
    log E_{x ~ mu0}[((1 - q) + q exp((2x - 1) / (2 sigma^2)))^alpha] / (alpha - 1).
    Independent of the accountant's closed forms (binomial series / erfc expansion).
    """
    lo = -12.0 * sigma - 2.0
    hi = alpha + 12.0 * sigma * math.sqrt(max(alpha, 1.0)) + 2.0
    x = np.linspace(lo, hi, 2_000_001)
    log_mu0 = -0.5 * (x / sigma) ** 2 - math.log(sigma * math.sqrt(2.0 * math.pi))
    log_ratio = np.logaddexp(math.log1p(-q), math.log(q) + (2.0 * x - 1.0) / (2.0 * sigma * sigma))
    log_integrand = log_mu0 + alpha * log_ratio
    m = float(log_integrand.max())
    dx = float(x[1] - x[0])
    w = np.exp(log_integrand - m)
    integral = (w.sum() - 0.5 * (w[0] + w[-1])) * dx  # trapezoid
    return (m + math.log(integral)) / (alpha - 1.0)


def accountant_check(pairs: Sequence[Tuple[float, float]]) -> Dict:
    """Compare the accountant's per-step RDP with quadrature at integer and fractional orders."""
    orders = [1.5, 2.0, 2.5, 3.0, 4.7, 8.0, 10.5, 16.0, 32.0]
    rows, worst = [], 0.0
    for q, z in sorted(set((float(a), float(b)) for a, b in pairs)):
        if q >= 1.0:
            continue
        for a in orders:
            ours = float(_compute_rdp_single(q, z, a))
            ref = quadrature_rdp(q, z, a)
            rel = abs(ours - ref) / max(abs(ref), 1e-300)
            worst = max(worst, rel)
            rows.append({"q": q, "z": z, "order": a, "accountant_rdp": ours, "quadrature_rdp": ref,
                         "relative_difference": rel})
    return {"orders": orders, "pairs_checked": len(set(pairs)), "max_relative_difference": worst, "rows": rows}


# --------------------------------------------------------------------------------------------
# one run
# --------------------------------------------------------------------------------------------
def _local_updates(theta: torch.Tensor, x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor,
                   counts: torch.Tensor, steps: int, lr: float) -> torch.Tensor:
    """Full-batch gradient steps for K clients at once. Returns the K x PARAM_DIM updates."""
    k = x.shape[0]
    w0 = theta[: NUM_CLASSES * FEATURE_DIM].view(NUM_CLASSES, FEATURE_DIM)
    b0 = theta[NUM_CLASSES * FEATURE_DIM:]
    w = w0.unsqueeze(0).repeat(k, 1, 1)
    b = b0.unsqueeze(0).repeat(k, 1)
    m3 = mask.unsqueeze(-1)
    onehot = torch.nn.functional.one_hot(y, NUM_CLASSES).to(x.dtype) * m3
    inv = (1.0 / counts).view(k, 1, 1)
    for _ in range(steps):
        logits = torch.baddbmm(b.unsqueeze(1), x, w.transpose(1, 2))
        g = (torch.softmax(logits, dim=-1) * m3 - onehot) * inv
        w = w - lr * torch.bmm(g.transpose(1, 2), x)
        b = b - lr * g.sum(dim=1)
    return torch.cat([(w - w0).reshape(k, -1), b - b0], dim=1)


def _accuracy(theta: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> Tuple[float, float]:
    w = theta[: NUM_CLASSES * FEATURE_DIM].view(NUM_CLASSES, FEATURE_DIM)
    logits = x @ w.t() + theta[NUM_CLASSES * FEATURE_DIM:]
    loss = float(torch.nn.functional.cross_entropy(logits, y))
    return float((logits.argmax(dim=1) == y).float().mean()), loss


def run_one(*, feats: Dict[str, torch.Tensor], num_clients: int, q: float, rounds: int,
            epsilon: Optional[float], hp: Dict, seed: int, eval_split: str,
            canaries: int = 0, noise_scale: float = 1.0,
            cohorts: Optional[Sequence[Sequence[int]]] = None, keep_theta: bool = False) -> Dict:
    """One federated run. ``noise_scale`` multiplies the applied noise only (audit control).

    ``cohorts`` replays a given cohort per round instead of sampling (production cross-check).
    """
    t0 = time.perf_counter()
    pool_x, pool_y = feats["train_x"][:POOL_SIZE], feats["train_y"][:POOL_SIZE]
    if eval_split == "validation":
        ev_x, ev_y = feats["train_x"][POOL_SIZE:POOL_SIZE + VAL_SIZE], feats["train_y"][POOL_SIZE:POOL_SIZE + VAL_SIZE]
    elif eval_split == "test":
        ev_x, ev_y = feats["test_x"], feats["test_y"]
    else:
        raise ValueError(eval_split)

    sizes, idx_all, mask_all, _parts = _partition(pool_y, num_clients, seed)

    population = num_clients + canaries
    denom = q * population
    clip, server_lr = float(hp["clip_norm"]), float(hp["server_lr"])
    if epsilon is None:
        z, accounted = 0.0, None
    else:
        z, accounted = noise_for(epsilon, q, rounds)
    applied_z = z * noise_scale
    noise_std = applied_z * clip / denom

    rng = np.random.default_rng(seed + 1)
    tgen = torch.Generator().manual_seed(seed + 2)
    theta = torch.zeros(PARAM_DIM)

    if canaries:
        cgen = torch.Generator().manual_seed(seed + 3)
        inserted = torch.nn.functional.normalize(torch.randn(canaries, PARAM_DIM, generator=cgen), dim=1)
        unseen = torch.nn.functional.normalize(torch.randn(canaries, PARAM_DIM, generator=cgen), dim=1)

    curve, cohort_sizes, clipped_fraction, norm_medians, empty_rounds = [], [], [], [], 0
    batch = None  # at q = 1 the cohort is the same every round, so its padded batch is built once
    for r in range(1, rounds + 1):
        if cohorts is None:
            sampled = np.nonzero(rng.random(population) < q)[0]
        else:
            sampled = np.asarray(sorted(cohorts[r - 1]), dtype=np.int64)
        honest = sampled[sampled < num_clients]
        total = torch.zeros(PARAM_DIM)
        if honest.size:
            if batch is None or q < 1.0:
                m_max = int(sizes[honest].max())
                idx_t = torch.from_numpy(idx_all[honest, :m_max])
                batch = (pool_x[idx_t], pool_y[idx_t], torch.from_numpy(mask_all[honest, :m_max]),
                         torch.from_numpy(sizes[honest].astype(np.float32)))
            upd = _local_updates(theta, *batch, int(hp["local_steps"]), float(hp["local_lr"]))
            norms = torch.linalg.vector_norm(upd, dim=1)
            factor = torch.clamp(clip / norms.clamp_min(1e-12), max=1.0)
            total += (upd * factor.unsqueeze(1)).sum(dim=0)
            clipped_fraction.append(float((norms > clip).float().mean()))
            norm_medians.append(float(norms.median()))
        if canaries:
            c_ids = sampled[sampled >= num_clients] - num_clients
            if c_ids.size:
                total += clip * inserted[torch.from_numpy(c_ids)].sum(dim=0)
        if sampled.size == 0:
            empty_rounds += 1
        cohort_sizes.append(int(sampled.size))

        estimate = total / denom
        if noise_std > 0:
            estimate = estimate + noise_std * torch.randn(PARAM_DIM, generator=tgen)
        theta = theta + server_lr * estimate

        if r in EVAL_ROUNDS or r == rounds:
            acc, loss = _accuracy(theta, ev_x, ev_y)
            curve.append({"round": r, "accuracy": acc, "loss": loss,
                          "weight_l2": float(torch.linalg.vector_norm(theta))})

    out = {
        "num_clients": num_clients, "q": q, "rounds": rounds, "target_epsilon": epsilon,
        "noise_multiplier": z, "applied_noise_multiplier": applied_z, "accounted_epsilon": accounted,
        "delta": DELTA, "expected_cohort": denom, "noise_std_per_coordinate": noise_std,
        "noise_norm_over_clip": (applied_z * math.sqrt(PARAM_DIM) / denom),
        "seed": seed, "eval_split": eval_split, "hyperparameters": dict(hp),
        "final_accuracy": curve[-1]["accuracy"], "final_loss": curve[-1]["loss"], "curve": curve,
        "realised_cohort": {"mean": float(np.mean(cohort_sizes)), "min": int(np.min(cohort_sizes)),
                            "max": int(np.max(cohort_sizes)), "empty_rounds": empty_rounds},
        "client_size": {"mean": float(sizes.mean()), "min": int(sizes.min()), "max": int(sizes.max()),
                        "median": float(np.median(sizes))},
        "clipped_fraction_mean": float(np.mean(clipped_fraction)) if clipped_fraction else None,
        # measured for the record only; not a release of the mechanism
        "update_norm_before_clip": ({"median_of_round_medians": float(np.median(norm_medians)),
                                     "first_round_median": norm_medians[0], "last_round_median": norm_medians[-1]}
                                    if norm_medians else None),
        "canaries": canaries, "seconds": time.perf_counter() - t0,
        "cohort_source": "replayed" if cohorts is not None else "poisson",
    }
    if keep_theta:
        out["_theta"] = theta
    if canaries:
        displacement = theta  # theta_0 is zero
        s_in = (inserted @ displacement).tolist()
        s_un = (unseen @ displacement).tolist()
        out["audit"] = canary_audit(s_in, s_un, DELTA, seed=seed)
        out["audit"]["mean_canary_participations_expected"] = q * rounds
    return out


# --------------------------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------------------------
def _mean_sd(values: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(values, dtype=np.float64)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "min": float(a.min()), "max": float(a.max()), "n": int(a.size)}


def stage_tune(feats, quick: bool, grid: Optional[Dict] = None, ref_cell: Optional[Dict] = None) -> Dict:
    active_grid = grid or TUNE_GRID
    cell = ref_cell or REFERENCE_CELL
    names = list(active_grid)
    combos = [dict(zip(names, vals)) for vals in itertools.product(*(active_grid[n] for n in names))]
    seeds = TUNE_SEEDS[:1] if quick else TUNE_SEEDS
    if quick:
        combos = combos[:4]
    rows = []
    for hp in combos:
        accs = [run_one(feats=feats, hp=hp, seed=s, eval_split="validation", **cell)["final_accuracy"]
                for s in seeds]
        rows.append({"hyperparameters": hp, "validation_accuracy": _mean_sd(accs), "per_seed": accs})
    rows.sort(key=lambda r: -r["validation_accuracy"]["mean"])
    best = rows[0]["hyperparameters"]
    on_edge = {n: best[n] in (active_grid[n][0], active_grid[n][-1]) and len(active_grid[n]) > 2 for n in names}
    return {"reference_cell": cell, "grid": active_grid, "seeds": seeds, "selected": best,
            "selected_on_grid_edge": on_edge, "rows": rows}


def stage_matrix(feats, hp: Dict, quick: bool, client_list: Optional[Sequence[int]] = None) -> Dict:
    clients = (client_list or MATRIX_CLIENTS)[:1] if quick else (client_list or MATRIX_CLIENTS)
    seeds = EVAL_SEEDS[:2] if quick else EVAL_SEEDS
    rounds_list = MATRIX_ROUNDS[:1] if quick else MATRIX_ROUNDS
    runs, cells, not_run = [], [], []
    for n, q, t, eps in itertools.product(clients, MATRIX_Q, rounds_list, MATRIX_EPSILON):
        try:
            if eps is not None:
                noise_for(eps, q, t)
        except Exception as exc:  # an infeasible target is a recorded cell, not a silent gap
            not_run.append({"num_clients": n, "q": q, "rounds": t, "target_epsilon": eps,
                            "reason": f"{type(exc).__name__}: {exc}"})
            continue
        cell_runs = [run_one(feats=feats, num_clients=n, q=q, rounds=t, epsilon=eps, hp=hp, seed=s,
                             eval_split="test") for s in seeds]
        runs.extend(cell_runs)
        first = cell_runs[0]
        cells.append({
            "num_clients": n, "q": q, "rounds": t, "target_epsilon": eps,
            "expected_cohort": first["expected_cohort"], "noise_multiplier": first["noise_multiplier"],
            "accounted_epsilon": first["accounted_epsilon"],
            "noise_norm_over_clip": first["noise_norm_over_clip"],
            "test_accuracy": _mean_sd([r["final_accuracy"] for r in cell_runs]),
            "seconds_per_run": float(np.mean([r["seconds"] for r in cell_runs])),
        })
        c = cells[-1]
        print(f"N={n:>5} q={q:<5} T={t:>3} eps={str(eps):>4} z={c['noise_multiplier']:.3f} "
              f"acc={100 * c['test_accuracy']['mean']:.2f} +/- {100 * c['test_accuracy']['sd']:.2f}", flush=True)
    return {"seeds": seeds, "cells": cells, "runs": runs, "not_run": not_run}


def stage_reference_tuned(feats, quick: bool) -> Dict:
    """Task D2: Tune the N=20, q=1 reference on its own using the first-pass grid, then evaluate."""
    ref_cell = {"num_clients": 20, "q": 1.0, "rounds": 50, "epsilon": 4.0}
    tune_result = stage_tune(feats, quick, grid=TUNE_GRID_PASS1, ref_cell=ref_cell)
    hp_ref = tune_result["selected"]
    seeds = EVAL_SEEDS[:2] if quick else EVAL_SEEDS
    cells, runs = [], []
    for t, eps in itertools.product(MATRIX_ROUNDS[:1] if quick else MATRIX_ROUNDS, [None, 4.0, 8.0]):
        cell_runs = [run_one(feats=feats, num_clients=20, q=1.0, rounds=t, epsilon=eps, hp=hp_ref, seed=s,
                             eval_split="test") for s in seeds]
        runs.extend(cell_runs)
        first = cell_runs[0]
        cells.append({"num_clients": 20, "q": 1.0, "rounds": t, "target_epsilon": eps,
                      "noise_multiplier": first["noise_multiplier"], "accounted_epsilon": first["accounted_epsilon"],
                      "noise_norm_over_clip": first["noise_norm_over_clip"],
                      "test_accuracy": _mean_sd([r["final_accuracy"] for r in cell_runs])})
        c = cells[-1]
        print(f"tuned reference N=20 q=1 T={t:>3} eps={str(eps):>4} z={c['noise_multiplier']:.3f} "
              f"acc={100 * c['test_accuracy']['mean']:.2f} +/- {100 * c['test_accuracy']['sd']:.2f}", flush=True)
    return {"tuning": tune_result, "selected": hp_ref, "seeds": seeds, "cells": cells, "runs": runs,
            "note": "hyperparameters tuned specifically for N=20, q=1, T=50, eps=4 on validation split"}


def stage_reference(feats, hp: Dict, quick: bool) -> Dict:
    """Same pipeline, 20 clients, every client every round: no amplification."""
    seeds = EVAL_SEEDS[:2] if quick else EVAL_SEEDS
    cells, runs = [], []
    for t, eps in itertools.product(MATRIX_ROUNDS[:1] if quick else MATRIX_ROUNDS, [None, 4.0, 8.0]):
        cell_runs = [run_one(feats=feats, num_clients=20, q=1.0, rounds=t, epsilon=eps, hp=hp, seed=s,
                             eval_split="test") for s in seeds]
        runs.extend(cell_runs)
        first = cell_runs[0]
        cells.append({"num_clients": 20, "q": 1.0, "rounds": t, "target_epsilon": eps,
                      "noise_multiplier": first["noise_multiplier"], "accounted_epsilon": first["accounted_epsilon"],
                      "noise_norm_over_clip": first["noise_norm_over_clip"],
                      "test_accuracy": _mean_sd([r["final_accuracy"] for r in cell_runs])})
        c = cells[-1]
        print(f"reference N=20 q=1 T={t:>3} eps={str(eps):>4} z={c['noise_multiplier']:.3f} "
              f"acc={100 * c['test_accuracy']['mean']:.2f} +/- {100 * c['test_accuracy']['sd']:.2f}", flush=True)
    return {"seeds": seeds, "cells": cells, "runs": runs,
            "note": "hyperparameters are the ones tuned at N=1000; they were not re-tuned for this cell"}


def stage_audit(feats, hp: Dict, quick: bool) -> Dict:
    rows = []
    plans = [(1000, 300), (5000, 500)] if not quick else [(1000, 100)]
    for n, k in plans:
        for label, scale in (("honest", 1.0), ("control_noise_divided_by_2", 0.5),
                             ("control_noise_divided_by_8", 0.125)):
            r = run_one(feats=feats, num_clients=n, q=0.05, rounds=50, epsilon=4.0, hp=hp, seed=AUDIT_SEED,
                        eval_split="test", canaries=k, noise_scale=scale)
            actual = (float(get_epsilon(compute_rdp(0.05, r["applied_noise_multiplier"], 50), DELTA)[0])
                      if r["applied_noise_multiplier"] > 0 else math.inf)
            rows.append({"label": label, "num_clients": n, "canaries": k, "claimed_epsilon": 4.0,
                         "applied_noise_multiplier": r["applied_noise_multiplier"],
                         "accounted_epsilon_of_applied_noise": actual, "audit": r["audit"],
                         "estimate_exceeds_claim": bool(r["audit"]["epsilon"] > 4.0),
                         "final_accuracy": r["final_accuracy"]})
            a = r["audit"]
            print(f"audit {label:<28} N={n} k={k}: mu={a['mu']:.3f} eps_hat={a['epsilon']:.2f} "
                  f"[{a['epsilon_interval95'][0]:.2f}, {a['epsilon_interval95'][1]:.2f}] "
                  f"(accounted for applied noise: {actual:.2f})", flush=True)
    return {"seed": AUDIT_SEED, "rows": rows,
            "reading": "one attack on the final model; a value below the claim is consistent with it, not a proof"}


def stage_ceiling(feats) -> Dict:
    """Non-private context: the same linear probe trained centrally on the pooled 45,000 images.

    Fixed configuration, not tuned: Adam, lr 1e-3, batch 256, 30 epochs, zero init, seed 0.
    """
    pool_x, pool_y = feats["train_x"][:POOL_SIZE], feats["train_y"][:POOL_SIZE]
    gen = torch.Generator().manual_seed(0)
    model = torch.nn.Linear(FEATURE_DIM, NUM_CLASSES)
    torch.nn.init.zeros_(model.weight), torch.nn.init.zeros_(model.bias)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(30):
        perm = torch.randperm(POOL_SIZE, generator=gen)
        for i in range(0, POOL_SIZE, 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            torch.nn.functional.cross_entropy(model(pool_x[b]), pool_y[b]).backward()
            opt.step()
    theta = torch.cat([model.weight.detach().reshape(-1), model.bias.detach()])
    val = _accuracy(theta, feats["train_x"][POOL_SIZE:POOL_SIZE + VAL_SIZE], feats["train_y"][POOL_SIZE:POOL_SIZE + VAL_SIZE])
    test = _accuracy(theta, feats["test_x"], feats["test_y"])
    print(f"central non-private probe: test accuracy {100 * test[0]:.2f}", flush=True)
    return {"config": "Adam lr 1e-3, batch 256, 30 epochs, zero init, seed 0; not tuned",
            "validation_accuracy": val[0], "test_accuracy": test[0], "test_loss": test[1]}


class _FullBatch:
    """One batch holding a client's whole dataset, so each LocalTrainer epoch is one full-batch step."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor):
        self.x, self.y, self.dataset = x, y, range(len(y))

    def __iter__(self):
        yield self.x, self.y


def _production_run(feats, *, num_clients: int, q: float, rounds: int, epsilon: Optional[float], hp: Dict,
                    seed: int) -> Dict:
    from collections import OrderedDict

    from fedlearn.client.local_trainer import LocalTrainer
    from fedlearn.server.composed_strategy import ComposedStrategy
    from fedlearn.simulation.federation import SimulatedFederation

    t0 = time.perf_counter()
    pool_x, pool_y = feats["train_x"][:POOL_SIZE], feats["train_y"][:POOL_SIZE]
    _sizes, _idx, _mask, parts = _partition(pool_y, num_clients, seed)
    z = noise_for(epsilon, q, rounds)[0] if epsilon is not None else 0.0
    init = OrderedDict(weight=torch.zeros(NUM_CLASSES, FEATURE_DIM), bias=torch.zeros(NUM_CLASSES))
    strategy = ComposedStrategy(init, rule="mean", clip_norm=float(hp["clip_norm"]), central_noise_multiplier=z,
                                adjacency="add_remove", fixed_denominator=q * num_clients,
                                noise_seed=seed + 2, optimizer="none")

    def factory(cid: int, _client_rng):
        ids = torch.from_numpy(parts[cid])
        return LocalTrainer(model=torch.nn.Linear(FEATURE_DIM, NUM_CLASSES),
                            train_loader=_FullBatch(pool_x[ids], pool_y[ids]))

    fed = SimulatedFederation(strategy=strategy, client_factory=factory, num_clients=num_clients,
                              clients_per_round=int(round(q * num_clients)), sampling_mode="poisson",
                              sampling_rate=q, seed=seed, initial_parameters=init,
                              client_config={"learning_rate": float(hp["local_lr"]),
                                             "local_epochs": int(hp["local_steps"])})
    res = fed.run(rounds)
    theta = torch.cat([res.final_params["weight"].float().reshape(-1), res.final_params["bias"].float()])
    acc, loss = _accuracy(theta, feats["test_x"], feats["test_y"])
    cohorts = [len(r.selected) for r in res.rounds]
    return {"_theta": theta, "_cohorts": [list(r.selected) for r in res.rounds],
            "seed": seed, "target_epsilon": epsilon, "noise_multiplier": z, "final_accuracy": acc,
            "final_loss": loss, "rounds_completed": len(res.rounds), "stopped_early": res.stopped_early,
            "realised_cohort": {"mean": float(np.mean(cohorts)), "min": int(min(cohorts)), "max": int(max(cohorts))},
            "seconds": time.perf_counter() - t0}


def stage_production(feats, hp: Dict, quick: bool) -> Dict:
    """The reference cell through the production simulator and strategy, beside the vectorised path.

    ``ComposedStrategy`` with ``optimizer="none"`` applies the estimate with step 1, so both paths
    run here with ``server_lr`` = 1 whatever the tuning stage selected. Two comparisons:

    * replay, no noise: the vectorised path is given the cohorts the production run drew. Nothing
      random is left, so the two final models must agree to floating-point error.
    * independent, with and without noise: each path draws its own cohorts and noise, so agreement
      is statistical (mean and spread over seeds).
    """
    from collections import OrderedDict

    from fedlearn.client.local_trainer import LocalTrainer

    hp1 = {**hp, "server_lr": 1.0}
    n, q, t = REFERENCE_CELL["num_clients"], REFERENCE_CELL["q"], REFERENCE_CELL["rounds"]
    seeds = EVAL_SEEDS[:1] if quick else EVAL_SEEDS[:3]
    if quick:
        t = 10

    # One client's update computed by both paths from the same starting model.
    pool_x, pool_y = feats["train_x"][:POOL_SIZE], feats["train_y"][:POOL_SIZE]
    sizes, idx_all, mask_all, parts = _partition(pool_y, n, seeds[0])
    gen = torch.Generator().manual_seed(7)
    theta0 = 0.01 * torch.randn(PARAM_DIM, generator=gen)
    cid = 3
    m = int(sizes[cid])
    idx_t = torch.from_numpy(idx_all[[cid], :m])
    vec_update = _local_updates(theta0, pool_x[idx_t], pool_y[idx_t], torch.from_numpy(mask_all[[cid], :m]),
                                torch.tensor([float(m)]), int(hp["local_steps"]), float(hp["local_lr"]))[0]
    start = OrderedDict(weight=theta0[: NUM_CLASSES * FEATURE_DIM].view(NUM_CLASSES, FEATURE_DIM).clone(),
                        bias=theta0[NUM_CLASSES * FEATURE_DIM:].clone())
    ids = torch.from_numpy(parts[cid])
    trained, _n = LocalTrainer(model=torch.nn.Linear(FEATURE_DIM, NUM_CLASSES),
                               train_loader=_FullBatch(pool_x[ids], pool_y[ids])).fit(
        start, {"learning_rate": float(hp["local_lr"]), "local_epochs": int(hp["local_steps"])})
    prod_update = torch.cat([(trained["weight"] - start["weight"]).reshape(-1), trained["bias"] - start["bias"]])
    client_diff = float((vec_update - prod_update).abs().max())

    rows, replay = [], []
    for eps in (None, 4.0):
        vec = [run_one(feats=feats, num_clients=n, q=q, rounds=t, epsilon=eps, hp=hp1, seed=s, eval_split="test")
               for s in seeds]
        prod = [_production_run(feats, num_clients=n, q=q, rounds=t, epsilon=eps, hp=hp1, seed=s) for s in seeds]
        if eps is None:
            for pr in prod:
                same = run_one(feats=feats, num_clients=n, q=q, rounds=t, epsilon=None, hp=hp1, seed=pr["seed"],
                               eval_split="test", cohorts=pr["_cohorts"], keep_theta=True)
                replay.append({"seed": pr["seed"],
                               "max_abs_parameter_difference": float((same["_theta"] - pr["_theta"]).abs().max()),
                               "production_parameter_l2": float(torch.linalg.vector_norm(pr["_theta"])),
                               "vectorised_test_accuracy": same["final_accuracy"],
                               "production_test_accuracy": pr["final_accuracy"]})
        for pr in prod:
            pr.pop("_theta"), pr.pop("_cohorts")
        rows.append({
            "target_epsilon": eps, "noise_multiplier": vec[0]["noise_multiplier"],
            "vectorised_test_accuracy": _mean_sd([r["final_accuracy"] for r in vec]),
            "production_test_accuracy": _mean_sd([r["final_accuracy"] for r in prod]),
            "vectorised_per_seed": [r["final_accuracy"] for r in vec],
            "production_per_seed": [r["final_accuracy"] for r in prod],
            "production_runs": prod,
        })
        row = rows[-1]
        print(f"production check eps={str(eps):>4}: vectorised {100 * row['vectorised_test_accuracy']['mean']:.2f} "
              f"+/- {100 * row['vectorised_test_accuracy']['sd']:.2f} | production "
              f"{100 * row['production_test_accuracy']['mean']:.2f} +/- {100 * row['production_test_accuracy']['sd']:.2f} "
              f"({np.mean([r['seconds'] for r in prod]):.1f}s per production run)", flush=True)
    print(f"production check, replayed cohorts without noise: max |parameter difference| = "
          f"{max(r['max_abs_parameter_difference'] for r in replay):.3e}; one client's update differs by "
          f"{client_diff:.3e}", flush=True)
    return {"cell": {"num_clients": n, "q": q, "rounds": t}, "seeds": seeds, "hyperparameters": hp1,
            "single_client_update_max_abs_difference": client_diff,
            "replayed_cohorts_no_noise": replay, "independent_runs": rows,
            "path": "SimulatedFederation(sampling_mode='poisson') -> FLCoordinator -> ComposedStrategy(rule='mean', "
                    "adjacency='add_remove', fixed_denominator=q*N, optimizer='none') -> LocalTrainer",
            "note": "same partitions as the vectorised runs; in independent_runs the sampling and noise streams differ"}


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke run: tiny grid, 2 seeds, one N")
    ap.add_argument("--tuning-pass", type=int, choices=[1, 2], default=1, help="tuning pass: 1 (initial grid) or 2 (Task D1 pass)")
    ap.add_argument("--tune-reference", action="store_true", help="Task D2: tune N=20, q=1 reference on its own")
    ap.add_argument("--clients", type=int, nargs="*", default=None, help="override client populations for matrix")
    ap.add_argument("--tag", type=str, default=None, help="optional tag for output filename")
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    t_start = time.perf_counter()

    feats = load_features()
    commit, dirty = _git("rev-parse", "--short", "HEAD"), bool(_git("status", "--porcelain"))

    grid = TUNE_GRID_PASS2 if args.tuning_pass == 2 else TUNE_GRID_PASS1
    tune = stage_tune(feats, args.quick, grid=grid)
    hp = tune["selected"]
    print(f"selected hyperparameters (pass {args.tuning_pass}): {hp} (on grid edge: {tune['selected_on_grid_edge']})", flush=True)

    matrix = stage_matrix(feats, hp, args.quick, client_list=args.clients)
    reference = stage_reference(feats, hp, args.quick)
    ref_tuned = stage_reference_tuned(feats, args.quick) if args.tune_reference else None
    audit = stage_audit(feats, hp, args.quick)
    production = stage_production(feats, hp, args.quick)
    ceiling = stage_ceiling(feats)
    check = accountant_check([(q, z) for (_e, q, _t), (z, _a) in _Z_CACHE.items()])
    print(f"accountant vs quadrature, max relative difference: {check['max_relative_difference']:.3e}", flush=True)

    report = {
        "experiment": "Poisson-sampled client-level DP-FedAvg, CIFAR-10 linear probe on frozen ResNet-18 features",
        "meta": {
            "harness": "research/benchmarks/run_poisson_population_dp.py", "quick": bool(args.quick),
            "tuning_pass": args.tuning_pass, "tune_reference": args.tune_reference,
            "git_commit": commit, "git_dirty": dirty, "git_diff_stat": _git("diff", "--stat"),
            "host": socket.gethostname().split(".")[0], "platform": platform.platform(),
            "machine": platform.machine(), "python": platform.python_version(),
            "torch": torch.__version__, "numpy": np.__version__, "device": "cpu",
            "dataset": "CIFAR-10; pool = train[0:45000], validation = train[45000:50000], test = official 10000",
            "features": "torchvision ResNet-18 IMAGENET1K_V1, fc removed, 112x112, ImageNet normalisation (public pretraining)",
            "model": f"zero-initialised linear head, {PARAM_DIM} parameters",
            "partition": f"fedlearn.simulation.partition.dirichlet_partition, alpha={ALPHA}, min_partition_size=1, seed = run seed",
            "sampling": "Poisson: each client independently with probability q, fresh every round",
            "estimator": "sum of clipped updates / (q * N), Gaussian noise std z * C / (q * N)",
            "adjacency": "add/remove one client; L2 sensitivity of the sum is C",
            "accountant": "fedlearn.privacy.dp_accountant (RDP of the sampled Gaussian mechanism)",
            "delta": DELTA, "local_training": "full-batch gradient steps, uniform client weighting",
            "server": "FedAvg step with server_lr; no server momentum or adaptivity",
            "tune_seeds": TUNE_SEEDS, "eval_seeds": EVAL_SEEDS, "audit_seed": AUDIT_SEED,
            "seed_use": "seed -> partition; seed+1 -> sampling; seed+2 -> noise; seed+3 -> canary directions",
            "wall_clock_seconds": time.perf_counter() - t_start,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "tuning": tune, "matrix": matrix, "reference_small_cohort": reference,
        "reference_tuned_small_cohort": ref_tuned, "audit": audit,
        "production_crosscheck": production, "central_nonprivate_ceiling": ceiling, "accountant_check": check,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag_str = f"_{args.tag}" if args.tag else (f"_pass{args.tuning_pass}" if args.tuning_pass != 1 else "")
    name = f"cifar10_probe_poisson_{commit}{tag_str}{'_dirty' if dirty else ''}{'_quick' if args.quick else ''}.json"
    out = OUT_DIR / name
    if out.exists():
        out = OUT_DIR / name.replace(".json", f"_{time.strftime('%Y%m%dT%H%M%S')}.json")
    out.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    print(f"wrote {out} ({time.perf_counter() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
