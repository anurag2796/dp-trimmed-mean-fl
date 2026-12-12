"""Counter-example harness for the 2026-11-13 adversarial audit of the DP / subspace / AD-FedAdam path.

Every check drives the PRODUCTION functions under ``framework/src/fedlearn`` (no re-derivations) on
small synthetic inputs, so each number below is reproducible in a few seconds on CPU:

  V1  un-noised moving anchor: replace-one sensitivity of the released centre grows with the round
  V2  random vs aligned subspace: alignment of the DP release with the true mean update
  V3  AD-FedAdam on a strongly convex quadratic: distance to the optimum over rounds
  V4  AD-FedAdam first step and BatchNorm ``running_var``
  V5  AD-FedAdam with strategy state and client updates on different devices
  V6  accountant epsilon for the noise multipliers the subspace benchmark actually used
  V7  recorded dual-regime JSON: are three of the six policies the same trajectory?
  V8  coordinate-wise normalisation vs the L2 bounded-influence guarantee of centred clipping

  V9  (``--cifar``) the repo's CIFAR-10 linear-probe task at 200 rounds instead of 25

Writes ``research/results/audits/dp_adfedadam_counterexamples.json``.
Run: ``python research/benchmarks/audit_dp_adfedadam_counterexamples.py [--cifar]``
"""
from __future__ import annotations
import sys
from pathlib import Path
_BUNDLE_FW = Path(__file__).resolve().parent.parent / 'framework' / 'src'
if _BUNDLE_FW.exists() and str(_BUNDLE_FW) not in sys.path:
    sys.path.insert(0, str(_BUNDLE_FW))


import json
import math
import platform
import sys
import time
from collections import OrderedDict
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "framework" / "src"))

from fedlearn.privacy.dp_accountant import compute_rdp, get_epsilon  # noqa: E402
from fedlearn.privacy.dp_mechanism import dp_aggregate, replace_one_sensitivity  # noqa: E402
from fedlearn.privacy.subspace import build_orthonormal_basis  # noqa: E402
from fedlearn.privacy.subspace_dp import subspace_dp_aggregate  # noqa: E402
from fedlearn.server.ad_fedadam import ADFedAdam, ad_fedadam_step  # noqa: E402
from fedlearn.server.robust_aggregation import centered_clip  # noqa: E402

SEED = 20261113


def _git_info() -> dict:
    import subprocess
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(REPO_ROOT), text=True, stderr=subprocess.DEVNULL
        ).strip()
        is_dirty = bool(status)
        return {"commit": commit, "short_commit": commit[:7], "dirty": is_dirty}
    except Exception:
        return {"commit": "unknown", "short_commit": "unknown", "dirty": False}


# ---------------------------------------------------------------------------------------------
# V1 — a centre that is internal, un-noised state is not "a previous release"
# ---------------------------------------------------------------------------------------------
def v1_anchor_sensitivity(n: int = 20, tau: float = 0.5, rounds: int = 25) -> dict:
    """Neighbouring cohorts differ in client 0 only. The centre is carried un-noised across rounds."""
    claimed = replace_one_sensitivity("centered_clip", n, clip_norm=2.0, centered_clip_tau=tau)

    # (a) AD-FedAdam's own anchor (no outer clip): every client far away, so every residual saturates.
    d, far = 4, 1e3
    c_a = torch.zeros(d)
    c_b = torch.zeros(d)
    zeros = torch.zeros(d)
    gap_a = []
    for t in range(1, rounds + 1):
        base = torch.zeros(n, d)
        base[:, 0] = far
        other = base.clone()
        other[0, 0] = -far
        _, c_a, _, _ = ad_fedadam_step(base, c_a, zeros, zeros, round_idx=t, tau=tau)
        _, c_b, _, _ = ad_fedadam_step(other, c_b, zeros, zeros, round_idx=t, tau=tau)
        gap_a.append(float(torch.linalg.vector_norm(c_a - c_b)))

    # (b) deltas pre-clipped to S=2 (the dp_robust_aggregate setting) but with a history centre: the
    # cohort's common direction rotates to a fresh axis every 3 rounds, keeping residuals saturated.
    S, d2 = 2.0, 64
    h_a = torch.zeros(d2)
    h_b = torch.zeros(d2)
    gap_b = []
    for t in range(1, rounds + 1):
        axis = ((t - 1) // 3) % d2
        base = torch.zeros(n, d2)
        base[:, axis] = S
        other = base.clone()
        other[0, axis] = -S
        h_a = centered_clip(base, centre=h_a, tau=tau, iterations=1)
        h_b = centered_clip(other, centre=h_b, tau=tau, iterations=1)
        gap_b.append(float(torch.linalg.vector_norm(h_a - h_b)))

    # (c) control: the same cohorts around a FIXED centre (what dp_robust_aggregate actually does).
    fixed = []
    for t in range(1, rounds + 1):
        axis = ((t - 1) // 3) % d2
        base = torch.zeros(n, d2)
        base[:, axis] = S
        other = base.clone()
        other[0, axis] = -S
        a = centered_clip(base, centre=torch.zeros(d2), tau=tau, iterations=1)
        b = centered_clip(other, centre=torch.zeros(d2), tau=tau, iterations=1)
        fixed.append(float(torch.linalg.vector_norm(a - b)))

    def rdp_inflation(gaps):
        return sum((g / claimed) ** 2 for g in gaps) / len(gaps)

    return {
        "n": n, "tau": tau, "rounds": rounds, "claimed_per_round_sensitivity": claimed,
        "anchor_gap_by_round_unbounded_deltas": gap_a,
        "anchor_gap_by_round_S_clipped_rotating": gap_b,
        "fixed_centre_gap_by_round": fixed,
        "max_ratio_unbounded": max(gap_a) / claimed,
        "max_ratio_S_clipped": max(gap_b) / claimed,
        "max_ratio_fixed_centre": max(fixed) / claimed,
        "rdp_inflation_unbounded": rdp_inflation(gap_a),
        "rdp_inflation_S_clipped": rdp_inflation(gap_b),
        "rdp_inflation_fixed_centre": rdp_inflation(fixed),
    }


# ---------------------------------------------------------------------------------------------
# V2 — random subspace does not raise the alignment of the release with the true mean
# ---------------------------------------------------------------------------------------------
def v2_subspace_alignment(d: int = 26112, k: int = 128, n: int = 20, trials: int = 8) -> dict:
    gen = torch.Generator().manual_seed(SEED)
    g = torch.randn(d, generator=gen)
    g = g / torch.linalg.vector_norm(g)
    zero = OrderedDict(w=torch.zeros(d))
    # Aligned basis: first column is the true direction, the rest a random orthonormal completion.
    raw = torch.randn(d, k, generator=gen)
    raw[:, 0] = g
    aligned, _ = torch.linalg.qr(raw, mode="reduced")
    aligned = aligned * torch.sign((aligned[:, 0] @ g)).item()

    def cohort(trial):
        cg = torch.Generator().manual_seed(SEED + 1000 * trial)
        return [(f"c{i}", OrderedDict(w=g + 0.05 * torch.randn(d, generator=cg) / math.sqrt(d)), 1)
                for i in range(n)]

    def cos(release):
        v = release["w"]
        return float((v @ g) / (torch.linalg.vector_norm(v) + 1e-30))

    out = {"d": d, "k": k, "n": n, "trials": trials, "claimed_snr_gain_sqrt_d_over_k": math.sqrt(d / k),
           "ceiling_cos_random_subspace_sqrt_k_over_d": math.sqrt(k / d), "by_noise_multiplier": {}}
    for z in (1.0, 6.48041):
        rows = {"ambient": [], "random_same_C": [], "random_retuned_C": [], "aligned_retuned_C": []}
        for trial in range(trials):
            res = cohort(trial)
            ng = lambda s: torch.Generator().manual_seed(SEED + 7 * trial + s)  # noqa: E731
            rows["ambient"].append(cos(dp_aggregate(res, zero, ["w"], 1.0, z, generator=ng(1))))
            rows["random_same_C"].append(cos(subspace_dp_aggregate(
                res, zero, ["w"], 1.0, z, subspace_dim=k, server_round=trial, generator=ng(2))))
            rows["random_retuned_C"].append(cos(subspace_dp_aggregate(
                res, zero, ["w"], math.sqrt(k / d), z, subspace_dim=k, server_round=trial, generator=ng(3))))
            rows["aligned_retuned_C"].append(cos(subspace_dp_aggregate(
                res, zero, ["w"], 1.0, z, subspace_dim=k, subspace_basis=aligned, generator=ng(4))))
        out["by_noise_multiplier"][str(z)] = {
            name: {"mean_cos": sum(v) / len(v), "min": min(v), "max": max(v), "per_trial": v}
            for name, v in rows.items()}
    return out


# ---------------------------------------------------------------------------------------------
# V3 — AD-FedAdam on f(w) = 0.5 * mean_i ||w - w_i*||^2
# ---------------------------------------------------------------------------------------------
def v3_quadratic(d: int = 10, n: int = 20, rounds: int = 300, client_lr: float = 0.1,
                 tau: float = 0.5, eta: float = 0.1) -> dict:
    """Variants: isotropic or anisotropic curvature (so the descent direction turns), and per-round
    stochastic client noise (so the innovation never vanishes). One 2000-round run checks the horizon."""
    def run(mode: str, seed: int, aniso: bool = False, noise: float = 0.0, rounds: int = rounds) -> dict:
        gen = torch.Generator().manual_seed(seed)
        spread = torch.randn(n, d, generator=gen)
        spread = spread - spread.mean(dim=0, keepdim=True)          # client optima average to w*
        w_star = torch.full((d,), 10.0)
        optima = w_star + spread
        curv = torch.logspace(-1.7, -0.7, d) if aniso else torch.full((d,), client_lr)
        w = torch.zeros(d)
        strat = ADFedAdam(OrderedDict(w=w.clone()), server_learning_rate=eta, tau=tau)
        m = torch.zeros(d)
        v = torch.zeros(d)
        dist, gnorm = {}, {}
        for t in range(1, rounds + 1):
            deltas = -curv * (w.unsqueeze(0) - optima)              # one local GD step per client
            if noise > 0.0:
                deltas = deltas + noise * torch.randn(n, d, generator=gen)
            if mode == "ad_fedadam":
                w = strat.aggregate_fit(t, [(f"c{i}", OrderedDict(w=w + deltas[i]), 1) for i in range(n)])["w"]
            elif mode == "fedadam_origin_clip":                     # centred clip around the global, then Adam
                agg = centered_clip(deltas, centre=torch.zeros(d), tau=tau, iterations=1)
                m = 0.9 * m + 0.1 * agg
                v = 0.99 * v + 0.01 * agg ** 2
                w = w + eta * (m / (1 - 0.9 ** t)) / (torch.sqrt(v / (1 - 0.99 ** t)) + 1e-4)
            elif mode == "fedavg_origin_clip":
                w = w + centered_clip(deltas, centre=torch.zeros(d), tau=tau, iterations=1)
            if t in (1, 5, 10, 25, 50, 100, 200, 300, 1000, rounds):
                dist[t] = float(torch.linalg.vector_norm(w - w_star))
                gnorm[t] = float(torch.linalg.vector_norm((curv * (w - optima)).mean(dim=0)))
        return {"distance_to_optimum": dist, "mean_client_delta_norm": gnorm}

    seeds = [SEED, SEED + 1, SEED + 2]
    modes = ("ad_fedadam", "fedadam_origin_clip", "fedavg_origin_clip")
    variants = OrderedDict()
    for aniso in (False, True):
        for noise in (0.0, 0.05, 0.5):
            name = f"{'anisotropic' if aniso else 'isotropic'}_noise{noise}"
            variants[name] = {mode: [run(mode, s, aniso, noise) for s in seeds] for mode in modes}
    return {"d": d, "n": n, "rounds": rounds, "client_lr": client_lr, "tau": tau, "eta": eta,
            "initial_distance": float(math.sqrt(d) * 10.0), "seeds": seeds,
            "variants": variants,
            "long_horizon_2000_rounds_anisotropic_noise0.05": {
                mode: run(mode, SEED, True, 0.05, rounds=2000) for mode in modes}}


# ---------------------------------------------------------------------------------------------
# V4 — first step is eta * sign(.) on every coordinate; BatchNorm variance goes negative
# ---------------------------------------------------------------------------------------------
def v4_first_step_and_bn() -> dict:
    d = 10_000
    init = OrderedDict([("layer.weight", torch.zeros(d)), ("bn.running_var", torch.full((8,), 0.05))])
    strat = ADFedAdam(init, server_learning_rate=0.1, tau=0.5)
    gen = torch.Generator().manual_seed(SEED)
    results = []
    for i in range(20):
        small = 1e-2 * torch.randn(d, generator=gen) / math.sqrt(d)        # ||delta|| ~ 1e-2
        results.append((f"c{i}", OrderedDict([("layer.weight", small),
                                              ("bn.running_var", torch.full((8,), 0.04))]), 1))
    mean_delta_norm = float(torch.linalg.vector_norm(
        torch.stack([r[1]["layer.weight"] for r in results]).mean(dim=0)))
    out = strat.aggregate_fit(1, results)
    step = out["layer.weight"]
    return {
        "param_dim": d, "server_lr": 0.1,
        "mean_client_delta_l2": mean_delta_norm,
        "server_step_l2_round1": float(torch.linalg.vector_norm(step)),
        "eta_sqrt_d": 0.1 * math.sqrt(d),
        "amplification": float(torch.linalg.vector_norm(step)) / mean_delta_norm,
        "running_var_before": 0.05, "client_reported_running_var": 0.04,
        "running_var_after_round1": [float(x) for x in out["bn.running_var"]],
        "running_var_negative": bool((out["bn.running_var"] < 0).any()),
    }


# ---------------------------------------------------------------------------------------------
# V5 — device alignment
# ---------------------------------------------------------------------------------------------
def v5_devices() -> dict:
    if not torch.backends.mps.is_available():
        return {"ran": False, "reason": "no MPS device on this host; CUDA not attempted"}
    cases = {}
    for name, init_dev, upd_dev in (("state_mps_updates_cpu", "mps", "cpu"),
                                    ("state_cpu_updates_mps", "cpu", "mps"),
                                    ("both_mps", "mps", "mps")):
        try:
            strat = ADFedAdam(OrderedDict(w=torch.zeros(16, device=init_dev)), tau=0.5)
            res = [(f"c{i}", OrderedDict(w=torch.full((16,), 0.1, device=upd_dev)), 1) for i in range(4)]
            out = strat.aggregate_fit(1, res)
            cases[name] = {"ok": True, "result_device": str(out["w"].device)}
        except Exception as exc:  # the error text is the finding
            cases[name] = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    return {"ran": True, "cases": cases}


# ---------------------------------------------------------------------------------------------
# V6 — epsilon actually bought by the subspace benchmark's noise
# ---------------------------------------------------------------------------------------------
def v6_accountant(delta: float = 1e-5) -> dict:
    rows = []
    for label, z, rounds in (
        ("subspace bench, replace-one (std = C*6.48041/N => z_eff = 3.240205), 5 rounds", 3.240205, 5),
        ("subspace bench extended horizon, replace-one, 25 rounds", 3.240205, 25),
        ("same noise read as add/remove (z = 6.48041), 25 rounds", 6.48041, 25),
        ("dual-regime 'exploratory' z = 0.5, 25 rounds", 0.5, 25),
    ):
        eps, order = get_epsilon(compute_rdp(1.0, z, rounds), delta)
        rows.append({"case": label, "z": z, "rounds": rounds, "epsilon": float(eps), "order": float(order)})
    return {"delta": delta, "sampling_rate": 1.0, "rows": rows}


# ---------------------------------------------------------------------------------------------
# V7 — recorded dual-regime JSON
# ---------------------------------------------------------------------------------------------
def v7_recorded_degeneracy() -> dict:
    path = REPO_ROOT / "research" / "results" / "production_fl" / "production_cifar_dual_regime_benchmark.json"
    if not path.exists():
        return {"ran": False, "reason": f"{path} not found"}
    data = json.loads(path.read_text())
    idx = {(r["policy"], r["setting_label"], r["seed"]): r for r in data["results"]}
    settings = sorted({r["setting_label"] for r in data["results"]})
    seeds = sorted({r["seed"] for r in data["results"]})
    trio = ("Mean512", "CenterQuarter_Origin", "EqualRadiusMean")
    per_setting = {}
    for s in settings:
        worst_final, worst_curve = 0.0, 0.0
        for seed in seeds:
            finals = [idx[(p, s, seed)]["final_accuracy"] for p in trio]
            worst_final = max(worst_final, max(finals) - min(finals))
            curves = [[h["test_accuracy"] for h in idx[(p, s, seed)]["round_history"]] for p in trio]
            for col in zip(*curves):
                worst_curve = max(worst_curve, max(col) - min(col))
        per_setting[s] = {"max_final_accuracy_gap": worst_final, "max_gap_at_any_logged_round": worst_curve}
    hist = idx[("CenterQuarter_History", "clean_private_eps4", seeds[0])]
    norms = hist["center_norms_per_round"]
    eps4 = [r["final_accuracy"] for r in data["results"] if r["setting_label"].endswith("eps4")]
    return {
        "ran": True, "source": str(path.relative_to(REPO_ROOT)), "compared_policies": list(trio),
        "per_setting": per_setting,
        "one_test_image": 1.0 / 1000,
        "history_centre_norm_eps4_seed%d" % seeds[0]: {
            "tau": 0.5, "noise_sigma": hist["noise_sigma"], "param_dimension": hist["param_dimension"],
            "expected_noise_l2_per_round": hist["noise_sigma"] * math.sqrt(hist["param_dimension"]),
            "round_2": norms[1], "round_5": norms[4], "round_25": norms[-1]},
        "certified_eps4_all_cells": {"n": len(eps4), "min": min(eps4), "max": max(eps4),
                                     "mean": sum(eps4) / len(eps4), "chance": 0.1},
    }


# ---------------------------------------------------------------------------------------------
# V8 — one attacker, coordinates the honest cohort never moves
# ---------------------------------------------------------------------------------------------
def v8_dead_coordinate_attack(d_live: int = 100, d_dead: int = 100, n: int = 20, rounds: int = 25,
                              tau: float = 0.5, eta: float = 0.1) -> dict:
    d = d_live + d_dead
    gen = torch.Generator().manual_seed(SEED)
    w_star = torch.zeros(d)
    w_star[:d_live] = 3.0
    spread = torch.zeros(n, d)
    spread[:, :d_live] = 0.3 * torch.randn(n, d_live, generator=gen)
    push = torch.zeros(d)
    push[d_live:] = 1.0 / math.sqrt(d_dead)                       # unit vector on the dead block

    def honest(w):
        delta = -0.1 * (w.unsqueeze(0) - (w_star + spread))
        delta[:, d_live:] = 0.0                                    # honest clients never move these
        return delta

    def run(mode: str) -> dict:
        w = torch.zeros(d)
        strat = ADFedAdam(OrderedDict(w=w.clone()), server_learning_rate=eta, tau=tau)
        m = torch.zeros(d)
        v = torch.zeros(d)
        for t in range(1, rounds + 1):
            deltas = honest(w)
            centre = strat._centre.clone() if mode == "ad_fedadam" else torch.zeros(d)
            deltas[0] = centre + tau * push                        # residual of norm exactly tau
            if mode == "ad_fedadam":
                w = strat.aggregate_fit(t, [(f"c{i}", OrderedDict(w=w + deltas[i]), 1) for i in range(n)])["w"]
            else:
                agg = centered_clip(deltas, centre=torch.zeros(d), tau=tau, iterations=1)
                if mode == "origin_clip_fedavg":
                    w = w + agg
                else:                                              # origin_clip_fedadam
                    m = 0.9 * m + 0.1 * agg
                    v = 0.99 * v + 0.01 * agg ** 2
                    w = w + eta * (m / (1 - 0.9 ** t)) / (torch.sqrt(v / (1 - 0.99 ** t)) + 1e-4)
        return {"dead_block_displacement_l2": float(torch.linalg.vector_norm(w[d_live:])),
                "live_block_distance_to_optimum": float(torch.linalg.vector_norm(w[:d_live] - w_star[:d_live]))}

    bound = rounds * tau * 1 / n
    runs = {mode: run(mode) for mode in ("origin_clip_fedavg", "origin_clip_fedadam", "ad_fedadam")}
    for r in runs.values():
        r["ratio_to_l2_bound"] = r["dead_block_displacement_l2"] / bound
    return {"d_live": d_live, "d_dead": d_dead, "n": n, "attackers": 1, "rounds": rounds, "tau": tau,
            "eta": eta, "centred_clipping_l2_influence_bound_T_tau_f_over_n": bound, "runs": runs}


# ---------------------------------------------------------------------------------------------
# V9 — the repo's own CIFAR-10 linear-probe task at a longer horizon (needs the dataset + weights)
# ---------------------------------------------------------------------------------------------
def v9_cifar_horizon(rounds: int = 200, tau: float = 0.5, clip_c: float = 2.0) -> dict:
    """Same data, partition, client training and hyper-parameters as run_ad_fedadam_benchmark.py; only
    the horizon is longer and the per-round curve is kept. Train loss is on the pooled 4000 features."""
    import torch.nn as nn

    sys.path.insert(0, str(REPO_ROOT))
    from fedlearn.simulation.partition import dirichlet_partition
    from research.benchmarks.run_production_fl_benchmark import (
        LinearClassifier, evaluate_model, extract_real_cifar10_resnet_features, train_client_local)

    train_x, train_y, test_x, test_y = extract_real_cifar10_resnet_features(4000, 1000)
    n, dim, log_at = 20, train_x.shape[1], (1, 2, 5, 10, 25, 50, 100, 150, rounds)

    def run(mode: str, seed: int, eta: float) -> dict:
        parts = dirichlet_partition(train_y.numpy(), num_clients=n, alpha=0.5, seed=seed, min_partition_size=10)
        model = LinearClassifier(in_dim=dim, num_classes=10)
        pd = model.get_flat_params().numel()
        centre, m, v = torch.zeros(pd), torch.zeros(pd), torch.zeros(pd)
        curve = []
        for r in range(1, rounds + 1):
            cur = model.get_flat_params()
            ups = []
            for cid in range(n):
                cm = LinearClassifier(in_dim=dim, num_classes=10)
                cm.set_flat_params(cur)
                ups.append(train_client_local(cm, train_x[parts[cid]], train_y[parts[cid]], epochs=2, lr=0.1,
                                              momentum=0.9, clip_c=clip_c, seed=seed + (cid + 1) * 1000 + r * 17))
            stacked = torch.stack(ups)
            if mode == "ad_fedadam":
                step, centre, m, v = ad_fedadam_step(stacked, centre, m, v, round_idx=r, tau=tau, eta_g=eta)
            elif mode == "fedadam_origin_clip":
                agg = centered_clip(stacked, centre=torch.zeros(pd), tau=tau, iterations=1)
                m = 0.9 * m + 0.1 * agg
                v = 0.99 * v + 0.01 * agg ** 2
                step = eta * (m / (1 - 0.9 ** r)) / (torch.sqrt(v / (1 - 0.99 ** r)) + 1e-4)
            else:  # fedavg_origin_clip
                step = centered_clip(stacked, centre=torch.zeros(pd), tau=tau, iterations=1)
            model.set_flat_params(cur + step)
            if r in log_at:
                test_loss, test_acc = evaluate_model(model, test_x, test_y)
                with torch.no_grad():
                    train_loss = float(nn.functional.cross_entropy(model(train_x), train_y))
                curve.append({"round": r, "test_accuracy": test_acc, "test_loss": test_loss,
                              "train_loss": train_loss, "server_step_l2": float(torch.linalg.vector_norm(step)),
                              "weight_l2": float(torch.linalg.vector_norm(model.get_flat_params()))})
        return {"mode": mode, "seed": seed, "eta": eta, "curve": curve}

    runs = []
    for seed in (42, 43, 44):
        runs.append(run("ad_fedadam", seed, 0.1))
        runs.append(run("ad_fedadam", seed, 0.01))
        runs.append(run("fedadam_origin_clip", seed, 0.1))
        runs.append(run("fedavg_origin_clip", seed, 1.0))
    return {"dataset": "CIFAR-10 first 4000 train / first 1000 test, frozen ImageNet ResNet-18 features (512-d)",
            "model": "zero-initialised linear head, 5130 parameters", "clients": n, "clients_per_round": n,
            "dirichlet_alpha": 0.5, "rounds": rounds, "tau": tau, "client_clip_C": clip_c,
            "local": "2 epochs SGD lr=0.1 momentum=0.9 batch=32", "seeds": [42, 43, 44],
            "not_run": "no DP noise, no attackers, one tau; cells outside this are not covered", "runs": runs}


def main() -> None:
    torch.manual_seed(SEED)
    t0 = time.perf_counter()
    checks = OrderedDict()
    extra = (("v9_cifar_horizon", v9_cifar_horizon),) if "--cifar" in sys.argv else ()
    for name, fn in (("v1_anchor_sensitivity", v1_anchor_sensitivity),
                     ("v2_subspace_alignment", v2_subspace_alignment),
                     ("v3_quadratic", v3_quadratic),
                     ("v4_first_step_and_bn", v4_first_step_and_bn),
                     ("v5_devices", v5_devices),
                     ("v6_accountant", v6_accountant),
                     ("v7_recorded_degeneracy", v7_recorded_degeneracy),
                     ("v8_dead_coordinate_attack", v8_dead_coordinate_attack)) + extra:
        s = time.perf_counter()
        try:
            checks[name] = fn()
        except Exception as exc:  # a crashed check is recorded, not dropped
            checks[name] = {"crashed": True, "error": f"{type(exc).__name__}: {exc}"}
        checks[name]["seconds"] = round(time.perf_counter() - s, 3)
        print(f"{name}: {checks[name]['seconds']}s")
    git_info = _git_info()
    commit_suffix = f"_{git_info['short_commit']}{'_dirty' if git_info['dirty'] else ''}"
    default_dir = REPO_ROOT / "research" / "results" / "audits"
    default_out = default_dir / f"dp_adfedadam_counterexamples{commit_suffix}.json"

    out_path = default_out
    for arg in sys.argv[1:]:
        if arg.startswith("--out="):
            out_path = Path(arg.split("=", 1)[1])

    if out_path.exists() and "--overwrite" not in sys.argv:
        ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        out_path = out_path.with_name(f"{out_path.stem}_{ts}{out_path.suffix}")

    report = {
        "meta": {
            "audit": "2026-11-13 adversarial audit: DP sensitivity, subspace projection, AD-FedAdam",
            "harness": "research/benchmarks/audit_dp_adfedadam_counterexamples.py",
            "git_commit": git_info["commit"],
            "git_short_commit": git_info["short_commit"],
            "git_dirty": git_info["dirty"],
            "seed": SEED, "host": platform.node(), "platform": platform.platform(),
            "machine": platform.machine(), "python": platform.python_version(),
            "torch": torch.__version__, "device": "cpu (V5 additionally touches mps when present)",
            "inputs": "synthetic, except V7 (re-reads a recorded result file) and V9 (CIFAR-10, --cifar only)",
            "v9_ran": "--cifar" in sys.argv,
            "wall_clock_seconds": round(time.perf_counter() - t0, 2),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "checks": checks,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
