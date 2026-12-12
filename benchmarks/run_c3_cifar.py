import sys
from pathlib import Path
_BUNDLE_FW = Path(__file__).resolve().parent.parent / 'framework' / 'src'
if _BUNDLE_FW.exists() and str(_BUNDLE_FW) not in sys.path:
    sys.path.insert(0, str(_BUNDLE_FW))

#!/usr/bin/env python3
"""Second-dataset replication of the capstone primary configuration (CIFAR-10) through the production engine.

Pre-registration: research/notes/capstone/2026-11-16-cifar-replication-design.md
Original study: research/notes/capstone/2026-10-05-pilot-and-preregistration.md

Usage:
    python3 research/benchmarks/run_c3_cifar.py --config research/benchmarks/configs/c3_cifar_main_n80_eps1.json
    python3 research/benchmarks/run_c3_cifar.py --all
    python3 research/benchmarks/run_c3_cifar.py --analyze
"""

import argparse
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
from typing import Any, Dict, List, Optional, Tuple

import torch

# Ensure framework/src is on path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FW_SRC = os.path.join(REPO_ROOT, "framework", "src")
if FW_SRC not in sys.path:
    sys.path.insert(0, FW_SRC)

from fedlearn.privacy.dp_accountant import compute_rdp, get_epsilon, required_noise_multiplier  # noqa: E402
from fedlearn.privacy.dp_mechanism import replace_one_sensitivity  # noqa: E402
from fedlearn.simulation.behaviors import BehaviorPlan  # noqa: E402
from fedlearn.simulation.engine import run as engine_run  # noqa: E402
from fedlearn.simulation.workloads import FeatureHeadWorkload  # noqa: E402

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


def check_git_clean() -> Tuple[str, bool]:
    """Verify framework repository is clean and return its git commit and dirty status."""
    status = subprocess.run(
        ["git", "-C", REPO_ROOT, "status", "--porcelain"],
        capture_output=True, text=True, check=True
    ).stdout.strip()
    if status:
        raise RuntimeError(f"Repository {REPO_ROOT} is dirty:\n{status}")
    commit = subprocess.run(
        ["git", "-C", REPO_ROOT, "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True
    ).stdout.strip()
    return commit, bool(status)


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
        "harness_sha256": harness_sha256,
        "config_sha256": config_sha256,
    }


def run_configuration(
    cfg_path: str,
    results_dir: str,
    features_path: str,
    git_commit: str,
    git_dirty: bool = False,
) -> str:
    """Run one 160-cell configuration (20 reps x 2 conditions x 4 cells)."""
    with open(cfg_path) as fh:
        config = json.load(fh)

    cfg_name = config["name"]
    role = config.get("role", "confirmatory")
    seed_base = int(config["seed_base"])
    reps = int(config["reps"])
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
    attack_scale = float(attack_cfg.get("scale", 1.0))

    z_config = float(required_noise_multiplier(target_epsilon, 1.0, rounds, delta))
    accounted_eps_config = float(get_epsilon(compute_rdp(1.0, z_config, rounds), delta)[0])

    os.makedirs(results_dir, exist_ok=True)
    out_json = os.path.join(results_dir, f"{cfg_name}.json")
    out_log = os.path.join(results_dir, f"{cfg_name}.log")

    print(f"\n{'='*70}")
    print(f"STARTING CONFIGURATION: {cfg_name} [{role}]")
    print(f"Clients={num_clients}, Attack={attack_type} ({attack_fraction*100:.0f}%, scale={attack_scale}), Epsilon={target_epsilon}, Partition={partition_type}")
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

    expanded_features_path = os.path.expanduser(features_path)
    if not os.path.isabs(expanded_features_path):
        expanded_features_path = os.path.join(REPO_ROOT, expanded_features_path)

    for rep in range(reps):
        seeds = {
            "partition": seed_base + rep,
            "init": seed_base + rep,
            "client": seed_base + rep,
            # Config-set bases for new studies; the original replication used 13000/14000.
            "attack": int(config.get("attack_seed_base", 13000)) + rep,
            "noise": int(config.get("noise_seed_base", 14000)) + rep,
        }
        for attacked in (False, True):
            quartet_round0_digest = None
            quartet_z = None

            for cell, mode, rule, trim in cell_specs:
                t_cell0 = time.time()
                behaviors = [
                    {"type": attack_type, "fraction": attack_fraction, **({"scale": attack_scale} if attack_type != "fang_trim" else {})}
                ] if attacked else []

                engine_cfg = {
                    "seed": seed_base,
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

                rec = engine_run(engine_cfg)
                wall_s = round(time.time() - t_cell0, 3)

                r0_digest = rec["meta"]["round0_upload_digest"]
                final_head_digest = rec["meta"]["final_digest"]
                z = rec["meta"]["noise_multiplier"]
                accounted_eps = rec["meta"]["accounted_epsilon"]

                if quartet_round0_digest is None:
                    quartet_round0_digest = r0_digest
                else:
                    if r0_digest != quartet_round0_digest:
                        raise RuntimeError(
                            f"Quartet round0 digest mismatch rep={rep} att={attacked}: "
                            f"{r0_digest} vs {quartet_round0_digest}"
                        )

                if quartet_z is None:
                    quartet_z = z

                # Client sizes from workload
                wl_meta = rec["meta"]["workload"]
                n_train = wl_meta["n_train"]
                n_test = wl_meta["n_test"]
                feat_dim = wl_meta["feat_dim"]
                n_classes = wl_meta["n_classes"]

                # Sensitivity calculation matching theorem 1 & replace_one_sensitivity
                sens = replace_one_sensitivity(rule, num_clients, clip_norm, trim_ratio=trim)

                # Malicious IDs
                plan = BehaviorPlan(behaviors, num_clients, int(seeds["attack"]), n_classes)
                attacker_ids = sorted(list(plan.malicious_ids()))

                per_round_acc = [round(l["accuracy"], 6) for l in rec["rounds"]]
                per_round_loss = [l["loss"] for l in rec["rounds"]]
                final_acc = per_round_acc[-1]
                final_auc = round(rec["rounds"][-1]["auc"], 6) if rec["rounds"][-1]["auc"] is not None else None

                comm_bytes = rec["meta"]["totals"]["down_bytes"] + rec["meta"]["totals"]["up_bytes"]

                # Approximate client sizes (equal or within 1)
                base_sz = n_train // num_clients
                rem = n_train % num_clients
                client_sizes = [base_sz + (1 if i < rem else 0) for i in range(num_clients)]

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
                    "noise_std": float(z_config * sens) if mode != "none" else 0.0,
                    "target_epsilon": target_epsilon,
                    "delta": delta,
                    "accounted_epsilon": accounted_eps_config,
                    "attack": attack_type if attacked else None,
                    "attack_fraction": attack_fraction if attacked else 0.0,
                    "attack_scale": attack_scale if attacked else None,
                    "attacker_ids": attacker_ids if attacked else [],
                    "seeds": seeds,
                    "round0_upload_digest": r0_digest,
                    "final_head_digest": final_head_digest,
                    "chance_accuracy": round(1.0 / n_classes, 4),
                    "per_round_accuracy": per_round_acc,
                    "final_accuracy": final_acc,
                    "per_round_loss": per_round_loss,
                    "final_auc": final_auc,
                    "comm_bytes_total": comm_bytes,
                    "wall_seconds": wall_s,
                    "rep": rep,
                }
                records.append(rec_out)

                msg = (
                    f"rep {rep:2d} {'att' if attacked else 'cln'} {cell} "
                    f"acc={final_acc:.4f} loss={per_round_loss[-1]:.4f} wall={wall_s:.2f}s"
                )
                print(msg)
                log_lines.append(msg)

    total_wall = time.time() - t_start
    print(f"Completed {len(records)} runs in {total_wall:.1f}s ({total_wall/len(records):.3f}s/cell)")

    prov = get_research_provenance(cfg_path)
    out_obj = {
        "meta": {
            "study": "capstone matched privacy x robustness quartets (cifar-10 replication)",
            "harness": "research/benchmarks/run_c3_cifar.py",
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "research_git_commit": prov["research_git_commit"],
            "research_git_dirty": prov["research_git_dirty"],
            "harness_sha256": prov["harness_sha256"],
            "config_sha256": prov["config_sha256"],
            "torch_version": torch.__version__,
            "platform": platform.platform(),
            "host": platform.node(),
            "features": features_path,
            "balanced": True,
            "n_train": n_train,
            "n_test": n_test,
            "feat_dim": feat_dim,
            "n_classes": n_classes,
            "clients": num_clients,
            "rounds": rounds,
            "local_epochs": local_epochs,
            "lr": lr,
            "clip": clip_norm,
            "trim_ratio": trim_ratio,
            "target_epsilon": target_epsilon,
            "delta": delta,
            "sampling_rate_q": 1.0,
            "adjacency": "replace-one",
            "attack": attack_type,
            "attack_fraction": attack_fraction,
            "attack_scale": attack_scale,
            "attack_placement": "before common server-side clipping",
            "partition": partition_type,
            "alpha": alpha,
            "seed_base": seed_base,
            "reps": reps,
            "total_seconds": round(total_wall, 1),
            "date": time.strftime("%Y-%m-%d %H:%M %Z"),
        },
        "records": records,
    }

    with open(out_json, "w") as fh:
        json.dump(out_obj, fh, indent=2)

    with open(out_log, "w") as fh:
        fh.write("\n".join(log_lines) + "\n")

    print(f"Wrote record: {out_json}")
    print(f"Wrote log: {out_log}")
    return out_json


def analyze_directory(results_dir: str) -> Dict[str, Any]:
    """Analyze all run records in results_dir following analyze_capstone_final.py logic."""
    print(f"\n{'='*70}")
    print(f"ANALYZING CAPSTONE RESULTS IN: {results_dir}")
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
        is_primary = base_name in ("c3_cifar_main_n80_eps1.json", "cifar_main_n80_eps1.json")
        return {
            "role": "confirmatory" if is_primary else "exploratory",
            "config": {
                k: meta.get(k) for k in (
                    "clients", "target_epsilon", "partition", "alpha", "attack", "attack_fraction",
                    "attack_scale", "clip", "trim_ratio", "rounds", "n_train", "n_test",
                    "reps", "seed_base", "features", "lr"
                )
            },
            "noise_multiplier": any_rec_z["noise_multiplier"],
            "accounted_epsilon": any_rec.get("accounted_epsilon"),
            "complete_seeds": len(ok),
            "problems": problems,
            "total_seconds": meta["total_seconds"],
            "cells": cells,
            "contrasts": contrasts,
            "cost_per_cell": cost,
        }

    configs, missing = {}, []
    for json_file in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        if os.path.basename(json_file) in ("final_summary.json", "cifar_summary.json"):
            continue
        name = os.path.basename(json_file)[:-5]
        res = analyse_file(json_file)
        if res is not None:
            configs[name] = res

    primary_key = next((k for k in ("c3_cifar_main_n80_eps1", "cifar_main_n80_eps1") if k in configs), None)
    primary = configs[primary_key]["contrasts"]["benefit_private_attacked"] if primary_key else None

    summary = {
        "preregistration": "research/notes/capstone/2026-11-16-cifar-replication-design.md",
        "harness": "research/benchmarks/run_c3_cifar.py",
        "primary_comparison": {
            "definition": "Q11 - Q10 under attack, c3_cifar_main_n80_eps1",
            "result": primary,
        },
        "configs": configs,
        "missing_configs": missing,
    }

    sum_path = os.path.join(results_dir, "final_summary.json")
    with open(sum_path, "w") as fh:
        json.dump(summary, fh, indent=2)

    with open(os.path.join(results_dir, "cifar_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    for name, s in configs.items():
        acc_eps = s.get("accounted_epsilon")
        eps_str = f"{acc_eps:.3f}" if acc_eps is not None else "none"
        print(f"\n== {name} [{s['role']}]  z={s['noise_multiplier']:.3f} eps_acc={eps_str} "
              f"seeds={s['complete_seeds']} problems={len(s['problems'])}")
        for c in CELLS:
            a, b = s["cells"][f"{c}_clean"], s["cells"][f"{c}_attacked"]
            print(f"  {c}  clean {a['mean']:6.2f} ± {a['sd']:5.2f}   attacked {b['mean']:6.2f} ± {b['sd']:5.2f}")
        for k in ("benefit_private_attacked", "benefit_nonprivate_attacked", "interaction_attacked", "interaction_clean"):
            v = s["contrasts"][k]
            print(f"  {k:<28} {v['mean']:7.2f}  95% CI [{v['ci95'][0]:6.2f}, {v['ci95'][1]:6.2f}]  {v['verdict']}")

    if primary:
        print("\n" + "=" * 70)
        print("PRIMARY CONTRAST (c3_cifar_main_n80_eps1, Q11 - Q10 under attack):")
        print(f"  Mean difference : {primary['mean']:+.2f} percentage points")
        print(f"  Standard dev    : {primary['sd']:.2f}")
        print(f"  95% Student-t CI: [{primary['ci95'][0]:+.2f}, {primary['ci95'][1]:+.2f}]")
        print(f"  Pre-reg Verdict : {primary['verdict'].upper()}")
        print("=" * 70)
    else:
        print("\nPRIMARY CONTRAST: Not available in this run")

    return summary


def main():
    parser = argparse.ArgumentParser(description="CIFAR-10 Capstone Replication Harness")
    parser.add_argument("--config", type=str, help="Path to one configuration JSON to run")
    parser.add_argument("--all", action="store_true", help="Run primary confirmatory configuration")
    parser.add_argument("--analyze", action="store_true", help="Run analysis only on existing results")
    parser.add_argument("--features", type=str, default="research/cache/cifar10_resnet18_engine_features.pt", help="Path to features.pt")
    parser.add_argument("--results-dir", type=str, default="research/results/capstone/2026-11-16-cifar", help="Directory for results")
    args = parser.parse_args()

    results_dir = os.path.abspath(args.results_dir) if os.path.isabs(args.results_dir) else os.path.join(REPO_ROOT, args.results_dir)

    if args.analyze:
        analyze_directory(results_dir)
        sys.exit(0)

    # Git clean check
    commit, git_dirty = check_git_clean()
    print(f"Repository check: clean at commit {commit}")

    if args.config:
        cfg_path = os.path.abspath(args.config) if os.path.isabs(args.config) else os.path.join(REPO_ROOT, args.config)
        run_configuration(cfg_path, results_dir, args.features, commit, git_dirty)
        analyze_directory(results_dir)
        sys.exit(0)

    if args.all:
        configs_dir = os.path.join(REPO_ROOT, "research", "benchmarks", "configs")
        primary_cfg = os.path.join(configs_dir, "c3_cifar_main_n80_eps1.json")
        print("\n>>> RUNNING PRIMARY CONFIRMATORY CIFAR-10 REPLICATION <<<")
        run_configuration(primary_cfg, results_dir, args.features, commit, git_dirty)
        analyze_directory(results_dir)
        sys.exit(0)

    parser.print_help()


if __name__ == "__main__":
    main()
