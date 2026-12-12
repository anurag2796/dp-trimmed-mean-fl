"""Gate G3: Canary privacy audit and utility measurement under Poisson client subsampling.

Exercises the production stack:
  - Production `FLCoordinator` (fedlearn.server.coordinator)
  - Production `ComposedStrategy` (fedlearn.server.composed_strategy) with fixed-denominator estimator
  - Production `SimulatedFederation` (fedlearn.simulation.federation) with sampling_mode="poisson"
  - Production `LocalTrainer` (fedlearn.client.local_trainer)
  - Production `canary_direction` (fedlearn.simulation.behaviors)
  - Production `canary_audit` (fedlearn.privacy.audit)
  - Production RDP accountant for Sampled Gaussian Mechanism (fedlearn.privacy.dp_accountant)

Parameters:
  - Population: N = 1,000 simulated clients (950 honest clients, 50 canaries)
  - Subsampling rate: q = 0.05 (Bernoulli trial independently per client)
  - Expected cohort: E[S] = 50
  - Rounds: T = 20
  - Model: Linear head (d = 1,026: 2 x 512 + 2, matching Kermany feature head)
  - Clip norm: C = 1.0
  - Adjacency: add/remove
  - Denominator: fixed public denominator D = q * N = 50.0
  - Delta: 1e-5
  - Evaluation: 5 seeds (101-105), pooled canary audit (250 inserted, 1,000 unseen directions)

Pass criterion:
  Empirical epsilon_hat <= accounted epsilon for all calibrated privacy levels (8.0, 4.0, 2.0, 1.0),
  with utility (accuracy/loss) measured across rounds.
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
import platform
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "framework" / "src"))

from fedlearn.client.local_trainer import LocalTrainer  # noqa: E402
from fedlearn.privacy.audit import canary_audit  # noqa: E402
from fedlearn.privacy.dp_accountant import compute_rdp, get_epsilon, required_noise_multiplier  # noqa: E402
from fedlearn.server.composed_strategy import ComposedStrategy  # noqa: E402
from fedlearn.simulation.behaviors import canary_direction, orthogonal_canary_direction  # noqa: E402
from fedlearn.simulation.federation import SimulatedFederation  # noqa: E402


def _git_info() -> dict:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(REPO_ROOT), text=True, stderr=subprocess.DEVNULL
        ).strip()
        return {"commit": commit, "short_commit": commit[:7], "dirty": bool(status)}
    except Exception:
        return {"commit": "unknown", "short_commit": "unknown", "dirty": False}


class LinearProbeNet(nn.Module):
    """Linear probe model (d=1026: 2 classes, 512 features)."""

    def __init__(self, in_features: int = 512, num_classes: int = 2):
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class BatchListLoader:
    """Minimal list loader for in-memory batching."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor, indices: List[int], batch_size: int = 16):
        self.x = x
        self.y = y
        self.indices = indices
        self.batch_size = batch_size
        self.dataset = indices

    def __iter__(self):
        for i in range(0, len(self.indices), self.batch_size):
            sel = self.indices[i:i + self.batch_size]
            yield self.x[sel], self.y[sel]


class CanaryClient:
    """Canary client that uploads a fixed unit direction u_c scaled to clip_norm C."""

    def __init__(self, cid: int, direction: OrderedDict[str, torch.Tensor], clip_norm: float):
        self.cid = cid
        self.direction = direction
        self.clip_norm = float(clip_norm)

    def fit(self, global_params: OrderedDict[str, torch.Tensor], config: dict):
        upload = OrderedDict(
            (k, global_params[k].clone() + self.clip_norm * self.direction[k])
            for k in global_params
        )
        return upload, 1


def generate_task_data(
    num_clients: int, samples_per_client: int, in_features: int, num_classes: int, seed: int
) -> Tuple[torch.Tensor, torch.Tensor, List[List[int]]]:
    g = torch.Generator().manual_seed(seed)
    n_total = num_clients * samples_per_client
    w_true = torch.randn(in_features, num_classes, generator=g)
    x = torch.randn(n_total, in_features, generator=g)
    logits = x @ w_true
    y = logits.argmax(dim=1)
    partitions = [
        list(range(i * samples_per_client, (i + 1) * samples_per_client))
        for i in range(num_clients)
    ]
    return x, y, partitions


def run_single_federation(
    target_eps: Optional[float],
    seed: int,
    num_clients: int = 1000,
    q: float = 0.05,
    rounds: int = 20,
    clip_norm: float = 1.0,
    delta: float = 1e-5,
    num_canaries: int = 50,
    num_unseen_per_seed: int = 200,
    in_features: int = 512,
    num_classes: int = 2,
    samples_per_client: int = 20,
    noise_divisor: float = 1.0,
    canary_type: str = "orthogonal",
) -> Dict:
    """``noise_divisor`` > 1 is the negative control: the noise actually applied is the calibrated
    multiplier divided by it, while ``accounted_epsilon`` stays the claim for the calibrated one."""
    t0 = time.perf_counter()
    x_all, y_all, partitions = generate_task_data(
        num_clients, samples_per_client, in_features, num_classes, seed=seed
    )

    model_init = LinearProbeNet(in_features, num_classes)
    torch.manual_seed(seed)
    with torch.no_grad():
        model_init.fc.weight.normal_(mean=0.0, std=0.01)
        model_init.fc.bias.zero_()
    init_params = OrderedDict((k, v.clone()) for k, v in model_init.state_dict().items())

    # Calibration
    if target_eps is not None:
        z = required_noise_multiplier(target_eps, q, rounds, delta)
        accounted_eps, order = get_epsilon(compute_rdp(q, z, rounds), delta)
        accounted_eps = float(accounted_eps)
    else:
        z = 0.0
        accounted_eps = None
        order = None

    # Compute basis of honest gradient subspace when orthogonal canaries are requested
    basis = None
    if canary_type == "orthogonal":
        sample_deltas = []
        for cid in range(num_canaries, min(num_clients, num_canaries + 20)):
            m = LinearProbeNet(in_features, num_classes)
            trainer = LocalTrainer(
                model=m,
                train_loader=BatchListLoader(x_all, y_all, partitions[cid], batch_size=16),
            )
            p, _ = trainer.fit(init_params, {"learning_rate": 0.01, "local_epochs": 1})
            delta_flat = torch.cat([(p[k].float() - init_params[k].float()).reshape(-1) for k in init_params])
            sample_deltas.append(delta_flat)
        if sample_deltas:
            stacked_h = torch.stack(sample_deltas, dim=1)
            q_basis, _ = torch.linalg.qr(stacked_h)
            basis = q_basis[:, :len(sample_deltas)]

    # Canaries
    canary_dirs = {
        c: orthogonal_canary_direction(seed * 1000 + 7, c, init_params, basis=basis)
        for c in range(num_canaries)
    }

    def client_factory(cid: int, client_rng):
        if cid < num_canaries:
            return CanaryClient(cid, canary_dirs[cid], clip_norm)
        m = LinearProbeNet(in_features, num_classes)
        return LocalTrainer(
            model=m,
            train_loader=BatchListLoader(x_all, y_all, partitions[cid], batch_size=16),
        )

    eval_history = []

    def evaluate_fn(server_round: int, params: OrderedDict[str, torch.Tensor]):
        m = LinearProbeNet(in_features, num_classes)
        m.load_state_dict(params)
        m.eval()
        with torch.no_grad():
            logits = m(x_all)
            loss = float(F.cross_entropy(logits, y_all))
            acc = float((logits.argmax(dim=1) == y_all).float().mean())
        eval_history.append({"round": server_round, "loss": loss, "accuracy": acc})
        return loss, {"accuracy": acc}

    fixed_denom = float(q * num_clients)
    strategy = ComposedStrategy(
        init_params,
        rule="mean",
        clip_norm=clip_norm,
        central_noise_multiplier=z / float(noise_divisor),
        adjacency="add_remove",
        fixed_denominator=fixed_denom,
        noise_seed=seed * 10_003 + 19,
        evaluate_fn=evaluate_fn,
        optimizer="none",
    )

    fed = SimulatedFederation(
        strategy=strategy,
        client_factory=client_factory,
        num_clients=num_clients,
        clients_per_round=int(round(fixed_denom)),
        sampling_mode="poisson",
        sampling_rate=q,
        seed=seed,
        initial_parameters=init_params,
        # LocalTrainer reads ``learning_rate`` and ``local_epochs``. This harness used to pass
        # ``lr`` = 0.05 and ``epochs``, which LocalTrainer ignores, so every earlier record ran at
        # its default 0.01. The value that actually ran is kept and now stated.
        client_config={"learning_rate": 0.01, "local_epochs": 1},
    )

    sim_res = fed.run(rounds)
    wall_s = time.perf_counter() - t0

    # Final parameter delta
    final_delta = OrderedDict(
        (k, sim_res.final_params[k].detach().float() - init_params[k].float())
        for k in init_params
    )

    # Score inserted canaries
    inserted_scores = []
    for c in range(num_canaries):
        u = canary_dirs[c]
        s = sum(float((final_delta[k] * u[k]).sum()) for k in u)
        inserted_scores.append(s)

    # Score unseen directions
    unseen_scores = []
    for j in range(num_unseen_per_seed):
        u = orthogonal_canary_direction(seed * 1000 + 7, 10_000 + j, init_params, basis=basis)
        s = sum(float((final_delta[k] * u[k]).sum()) for k in u)
        unseen_scores.append(s)

    cohort_sizes = [len(r.selected) for r in sim_res.rounds]
    initial_loss = eval_history[0]["loss"] if eval_history else None
    final_loss = eval_history[-1]["loss"] if eval_history else None
    initial_acc = eval_history[0]["accuracy"] if eval_history else None
    final_acc = eval_history[-1]["accuracy"] if eval_history else None

    return {
        "target_epsilon": target_eps,
        "seed": seed,
        "canary_type": canary_type,
        "noise_multiplier": z,
        "noise_divisor": float(noise_divisor),
        "applied_noise_multiplier": z / float(noise_divisor),
        "accounted_epsilon": accounted_eps,
        "optimal_rdp_order": order,
        "inserted_scores": inserted_scores,
        "unseen_scores": unseen_scores,
        "utility": {
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "initial_accuracy": initial_acc,
            "final_accuracy": final_acc,
        },
        "cohort": {
            "mean": float(np.mean(cohort_sizes)),
            "std": float(np.std(cohort_sizes)),
            "min": int(min(cohort_sizes)),
            "max": int(max(cohort_sizes)),
            "num_rounds": len(sim_res.rounds),
            "stopped_early": sim_res.stopped_early,
        },
        "wall_seconds": round(wall_s, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Gate G3: Canary audit under Poisson subsampling")
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105], help="Random seeds")
    parser.add_argument("--eps-grid", type=float, nargs="+", default=[8.0, 4.0, 2.0, 1.0], help="Epsilon grid")
    parser.add_argument("--num-clients", type=int, default=1000, help="Client population size N")
    parser.add_argument("--q", type=float, default=0.05, help="Poisson sampling rate q")
    parser.add_argument("--rounds", type=int, default=20, help="FL rounds T")
    parser.add_argument("--delta", type=float, default=1e-5, help="DP delta")
    parser.add_argument("--canaries", type=int, default=50, help="Canaries per run")
    parser.add_argument("--unseen-per-seed", type=int, default=200, help="Unseen directions per run")
    parser.add_argument("--canary-type", choices=["isotropic", "orthogonal"], default="orthogonal",
                        help="Canary construction: isotropic (standard random) or orthogonal (subspace-aligned)")
    parser.add_argument("--out", type=str, default="", help="Output JSON path")
    parser.add_argument("--control-eps", type=float, default=4.0,
                        help="Claimed epsilon at which the under-noised negative controls run")
    parser.add_argument("--control-divisors", type=float, nargs="*", default=[2.0, 4.0, 8.0],
                        help="Applied noise = calibrated noise / divisor; empty disables the controls")
    args = parser.parse_args()

    git = _git_info()
    print("=" * 85)
    print(f"Gate G3: Canary Privacy Audit under Poisson Client Subsampling")
    print(f"Population: N={args.num_clients}, q={args.q} (Expected cohort: {args.q * args.num_clients:.0f}), T={args.rounds} rounds")
    print(f"Model: Linear Head (d=1,026), Canaries={args.canaries}/run, Seeds={args.seeds}")
    print(f"Git commit: {git['short_commit']}{' (dirty)' if git['dirty'] else ''}")
    print("=" * 85)

    all_targets = [None] + args.eps_grid
    regime_results = []
    all_runs = []

    for target in all_targets:
        label = f"eps={target}" if target is not None else "clean"
        t_regime = time.perf_counter()
        pooled_inserted = []
        pooled_unseen = []
        runs_in_regime = []

        for seed in args.seeds:
            res = run_single_federation(
                target_eps=target,
                seed=seed,
                num_clients=args.num_clients,
                q=args.q,
                rounds=args.rounds,
                delta=args.delta,
                num_canaries=args.canaries,
                num_unseen_per_seed=args.unseen_per_seed,
                canary_type=args.canary_type,
            )
            pooled_inserted.extend(res["inserted_scores"])
            pooled_unseen.extend(res["unseen_scores"])
            runs_in_regime.append(res)
            all_runs.append(res)

        # Pooled canary audit
        audit_res = canary_audit(pooled_inserted, pooled_unseen, delta=args.delta, seed=42)
        accounted_eps = runs_in_regime[0]["accounted_epsilon"]
        z = runs_in_regime[0]["noise_multiplier"]
        theory_mu = (args.q * math.sqrt(args.rounds) / z) if z > 0 else math.inf

        is_pass = True
        if accounted_eps is not None:
            is_pass = bool(audit_res["epsilon"] <= accounted_eps)

        mean_init_loss = float(np.mean([r["utility"]["initial_loss"] for r in runs_in_regime]))
        mean_final_loss = float(np.mean([r["utility"]["final_loss"] for r in runs_in_regime]))
        mean_init_acc = float(np.mean([r["utility"]["initial_accuracy"] for r in runs_in_regime]))
        mean_final_acc = float(np.mean([r["utility"]["final_accuracy"] for r in runs_in_regime]))
        total_wall = time.perf_counter() - t_regime

        regime_summary = {
            "target_epsilon": target,
            "noise_multiplier": round(z, 5),
            "accounted_epsilon": round(accounted_eps, 4) if accounted_eps is not None else None,
            "optimal_rdp_order": runs_in_regime[0]["optimal_rdp_order"],
            "theory_mu": round(theory_mu, 4) if math.isfinite(theory_mu) else None,
            "pooled_audit": {
                "empirical_mu": round(audit_res["mu"], 4),
                "empirical_mu_ci95": [round(audit_res["mu_interval95"][0], 4), round(audit_res["mu_interval95"][1], 4)],
                "empirical_epsilon": round(audit_res["epsilon"], 4),
                "empirical_epsilon_ci95": [
                    round(audit_res["epsilon_interval95"][0], 4),
                    round(audit_res["epsilon_interval95"][1], 4),
                ],
                "inserted_count": len(pooled_inserted),
                "unseen_count": len(pooled_unseen),
            },
            "pass_gate_g3": is_pass,
            "utility": {
                "initial_loss_mean": round(mean_init_loss, 4),
                "final_loss_mean": round(mean_final_loss, 4),
                "initial_accuracy_mean": round(mean_init_acc, 4),
                "final_accuracy_mean": round(mean_final_acc, 4),
            },
            "wall_seconds": round(total_wall, 2),
        }
        regime_results.append(regime_summary)

        acc_str = f"acc: {mean_init_acc*100:.1f}% -> {mean_final_acc*100:.1f}%"
        loss_str = f"loss: {mean_init_loss:.3f} -> {mean_final_loss:.3f}"
        if target is not None:
            print(
                f"[{label:8s}] z={z:6.3f} | "
                f"Accounted ε={accounted_eps:5.2f} | "
                f"Empirical ε̂={audit_res['epsilon']:5.2f} (CI95: [{audit_res['epsilon_interval95'][0]:.2f}, {audit_res['epsilon_interval95'][1]:.2f}]) | "
                f"μ̂={audit_res['mu']:5.2f} (theory: {theory_mu:5.2f}) | "
                f"{acc_str}, {loss_str} | PASS: {is_pass}"
            )
        else:
            print(
                f"[{label:8s}] z= 0.000 | "
                f"Clean baseline | Empirical μ̂={audit_res['mu']:5.2f} | "
                f"{acc_str}, {loss_str} | wall={total_wall:.2f}s"
            )

    dp_regimes = [r for r in regime_results if r["target_epsilon"] is not None]
    all_passed = all(r["pass_gate_g3"] for r in dp_regimes)

    # Negative controls: the same pipeline with the applied noise divided by k while the claim
    # stays at --control-eps. The gate criterion has to reject these for a pass to mean anything.
    controls = []
    for div in args.control_divisors:
        ins, uns, accs = [], [], []
        for seed in args.seeds:
            res = run_single_federation(
                target_eps=args.control_eps, seed=seed, num_clients=args.num_clients, q=args.q,
                rounds=args.rounds, delta=args.delta, num_canaries=args.canaries,
                num_unseen_per_seed=args.unseen_per_seed, noise_divisor=div,
                canary_type=args.canary_type,
            )
            ins.extend(res["inserted_scores"])
            uns.extend(res["unseen_scores"])
            accs.append(res["utility"]["final_accuracy"])
        audit = canary_audit(ins, uns, delta=args.delta, seed=42)
        applied = res["applied_noise_multiplier"]
        applied_eps = float(get_epsilon(compute_rdp(args.q, applied, args.rounds), args.delta)[0])
        controls.append({
            "claimed_epsilon": args.control_eps,
            "noise_divisor": div,
            "applied_noise_multiplier": round(applied, 5),
            "accountant_epsilon_of_applied_noise": round(applied_eps, 3),
            "empirical_epsilon": round(audit["epsilon"], 4),
            "empirical_epsilon_ci95": [round(audit["epsilon_interval95"][0], 4),
                                       round(audit["epsilon_interval95"][1], 4)],
            "empirical_mu": round(audit["mu"], 4),
            "detected_by_gate_criterion": bool(audit["epsilon"] > args.control_eps),
            "final_accuracy_mean": round(float(np.mean(accs)), 4),
        })
        c = controls[-1]
        print(
            f"[control /{div:g}] claim ε={args.control_eps:g} | applied z={applied:.3f} "
            f"(accountant ε={applied_eps:.1f}) | Empirical ε̂={c['empirical_epsilon']:.2f} "
            f"(CI95: [{c['empirical_epsilon_ci95'][0]:.2f}, {c['empirical_epsilon_ci95'][1]:.2f}]) | "
            f"DETECTED: {c['detected_by_gate_criterion']}"
        )
    detected = [c["noise_divisor"] for c in controls if c["detected_by_gate_criterion"]]
    missed = [c["noise_divisor"] for c in controls if not c["detected_by_gate_criterion"]]

    output_dir = REPO_ROOT / "research" / "results" / "audits"
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.out:
        out_path = Path(args.out)
    else:
        commit_tag = f"_{git['short_commit']}{'_dirty' if git['dirty'] else ''}"
        out_path = output_dir / f"gate_g3_poisson_audit{commit_tag}.json"
        if out_path.exists():
            ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
            out_path = output_dir / f"gate_g3_poisson_audit{commit_tag}_{ts}.json"

    # Strip raw scores from individual run records to keep JSON clean
    compact_runs = []
    for r in all_runs:
        r_copy = dict(r)
        r_copy.pop("inserted_scores", None)
        r_copy.pop("unseen_scores", None)
        compact_runs.append(r_copy)

    report = {
        "meta": {
            "gate": "G3 Sampled regime",
            "git_commit": git["commit"],
            "git_short_commit": git["short_commit"],
            "git_dirty": git["dirty"],
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "config": {
                "num_clients": args.num_clients,
                "q": args.q,
                "expected_cohort": args.q * args.num_clients,
                "rounds": args.rounds,
                "delta": args.delta,
                "seeds": args.seeds,
                "eps_grid": args.eps_grid,
                "canaries_per_run": args.canaries,
                "unseen_per_seed": args.unseen_per_seed,
                "total_pooled_canaries": len(args.seeds) * args.canaries,
                "total_pooled_unseen": len(args.seeds) * args.unseen_per_seed,
            },
            "gate_g3_verdict": "PASS" if all_passed else "FAIL",
            "gate_g3_power": {
                "criterion": "pooled point estimate of epsilon <= claimed epsilon",
                "under_noising_divisors_detected": detected,
                "under_noising_divisors_missed": missed,
                "reading": "a pass rules out only the under-noising factors listed as detected",
            },
            "client_config": {"learning_rate": 0.01, "local_epochs": 1, "batch_size": 16},
        },
        "negative_controls": controls,
        "regimes": regime_results,
        "runs": compact_runs,
    }

    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print("=" * 85)
    print(f"Gate G3 Verdict: {'PASS' if all_passed else 'FAIL'}")
    print(f"Report written to: {out_path}")
    print("=" * 85)


if __name__ == "__main__":
    main()
