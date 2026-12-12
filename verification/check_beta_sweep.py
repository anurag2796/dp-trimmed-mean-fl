"""Verify the registered lower trim-fraction sweep and render its paired estimates."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_1samp

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/capstone/2026-11-24-audit-beta-sweep"
CONFIGS = ROOT / "benchmarks/configs/audit-beta"
TEX = ROOT / "paper/latex/sections/audit_beta_table.tex"
CONDITIONS = {(n, beta, attack) for n, beta, attack in product(
    (80, 320), (0.05, 0.1), ("ipm", "fang_trim")
)}
CELLS = set(product(("Q00", "Q01", "Q10", "Q11"), (False, True)))


def project(record_path):
    data = json.loads(record_path.read_text())
    meta = data["meta"]
    config_file = CONFIGS / record_path.name
    config = json.loads(config_file.read_text())
    assert meta["config_sha256"] == sha256(config_file.read_bytes()).hexdigest()
    assert not meta["git_dirty"] and not meta["research_git_dirty"]
    assert meta["features_sha256"] == "31ff0447c90a68e59e1c1f5de8ef9d7d25bf7729320cc4f5fb4a9d4071d46dcd"
    assert meta["research_git_commit"].startswith("rev35")
    assert meta["git_commit"].startswith("rev38")
    assert meta["reps"] == 40 and meta["rounds"] == 8 and meta["target_epsilon"] == 1
    assert meta["attack_fraction"] == .1 and meta["sampling_rate_q"] == 1
    assert len(data["records"]) == 320
    pairs = {}
    for row in data["records"]:
        rep = row["rep"]
        key = row["cell"], bool(row["attack"])
        pair = pairs.setdefault(rep, {"seeds": row["seeds"], "cells": {}})
        assert pair["seeds"] == row["seeds"] and key not in pair["cells"]
        assert 0 <= row["final_accuracy"] <= 1
        pair["cells"][key] = row["final_accuracy"]
    assert set(pairs) == set(range(40))
    assert all(set(pair["cells"]) == CELLS for pair in pairs.values())
    for rep, pair in pairs.items():
        assert pair["seeds"]["partition"] == config["seed_base"] + rep
        assert pair["seeds"]["noise"] == config["noise_seed_base"] + rep
        assert pair["seeds"]["attack"] == config["attack_seed_base"] + rep
    return {
        "source_config": str(config_file.relative_to(ROOT)),
        "config_sha256": meta["config_sha256"],
        "features_sha256": meta["features_sha256"],
        "registration_commit": meta["research_git_commit"],
        "platform_revision": meta["git_commit"],
        "clients": meta["clients"],
        "trim_ratio": meta["trim_ratio"],
        "attack": meta["attack"],
        "reps": meta["reps"],
        "rows": [
            {"pair": rep, "cell": cell, "attacked": attacked, "accuracy": acc}
            for rep, pair in sorted(pairs.items())
            for (cell, attacked), acc in sorted(pair["cells"].items())
        ],
    }


def analyze(data):
    results = {}
    for record in data:
        key = record["clients"], record["trim_ratio"], record["attack"]
        assert key not in results
        rows = {(r["pair"], r["cell"], r["attacked"]): r["accuracy"] for r in record["rows"]}
        assert len(rows) == len(record["rows"]) == 320
        assert set(rows) == {(rep, *cell) for rep in range(40) for cell in CELLS}
        d = np.array([100 * (rows[rep, "Q11", True] - rows[rep, "Q10", True])
                      for rep in range(record["reps"])])
        test = ttest_1samp(d, 0)
        ci = test.confidence_interval()
        results[key] = {
            "mean": float(d.mean()), "sd": float(d.std(ddof=1)), "n": len(d),
            "ci": [float(ci.low), float(ci.high)], "p": float(test.pvalue),
            "cell_means": {
                f"{cell}_{condition}": 100 * float(np.mean([
                    rows[rep, cell, attacked] for rep in range(record["reps"])
                ]))
                for condition, attacked in (("attacked", True), ("clean", False))
                for cell in ("Q00", "Q01", "Q10", "Q11")
            },
        }
    assert set(results) == CONDITIONS
    running = 0.
    for remaining, row in zip(range(len(results), 0, -1), sorted(results.values(), key=lambda r: r["p"])):
        running = max(running, min(1., remaining * row["p"]))
        row["holm"] = running
        resolved = running <= .05 and (row["ci"][0] > 0 or row["ci"][1] < 0)
        row["verdict"] = ("Gain" if row["mean"] > 0 else "Cost") if resolved else "Unresolved"
    return results


def table(results):
    lines = [
        r"\begin{table*}[t]", r"\centering\small",
        r"\caption{Lower trim fractions with 10\% attackers, 40 paired seeds per setting and classic target $\epsilon=1$. Top: nominal two-sided 95\% intervals in percentage points and Holm decisions across eight comparisons. Bottom: final accuracy means (\%) and the private clean cost $Q_{10}^{\mathrm{cln}}-Q_{11}^{\mathrm{cln}}$ (points).}",
        r"\label{tab:audit-beta}", r"\begin{tabular}{rrlrrrrl}",
        r"\toprule", r"$N$ & $\beta$ & Attack & $D$ & SD & 95\% CI & Holm $p$ & Verdict \\",
        r"\midrule",
    ]
    for (n, beta, attack), row in sorted(results.items()):
        name = "Fang" if attack == "fang_trim" else "IPM"
        lo, hi = row["ci"]
        lines.append(
            f"{n} & {beta:.2f} & {name} & {row['mean']:+.2f} & {row['sd']:.2f} "
            f"& $[{lo:+.2f}, {hi:+.2f}]$ & {row['holm']:.3g} & {row['verdict']}" + r" \\"
        )
    lines.extend([
        r"\bottomrule", r"\end{tabular}", r"\par\medskip",
        r"\begin{tabular}{rrlrrrrrrrrr}", r"\toprule",
        r"& & & \multicolumn{4}{c}{Attacked} & \multicolumn{4}{c}{Clean} & \\",
        r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}",
        r"$N$ & $\beta$ & Attack & $Q_{00}$ & $Q_{01}$ & $Q_{10}$ & $Q_{11}$ & $Q_{00}$ & $Q_{01}$ & $Q_{10}$ & $Q_{11}$ & Clean cost \\",
        r"\midrule",
    ])
    for (n, beta, attack), row in sorted(results.items()):
        name = "Fang" if attack == "fang_trim" else "IPM"
        means = row["cell_means"]
        clean_cost = means["Q10_clean"] - means["Q11_clean"]
        printed_means = " & ".join(f"{value:.2f}" for value in means.values())
        lines.append(f"{n} & {beta:.2f} & {name} & {printed_means} & {clean_cost:+.2f}" + r" \\")
    lines.extend((r"\bottomrule", r"\end{tabular}", r"\end{table*}"))
    return "\n".join(lines) + "\n"


def main():
    parser = ArgumentParser()
    parser.add_argument("--ingest", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.ingest:
        records = sorted(args.ingest.rglob("audit_beta*.json"))
        assert len(records) == len(CONDITIONS)
        projected = {path.name: project(path) for path in records}
        analyze(projected.values())
        RESULTS.mkdir(parents=True, exist_ok=True)
        for name, record in projected.items():
            (RESULTS / name).write_text(json.dumps(record, indent=2) + "\n")
    records = [json.loads(path.read_text()) for path in sorted(RESULTS.glob("audit_beta*.json"))]
    results = analyze(records)
    payload = [{"clients": key[0], "beta": key[1], "attack": key[2], **row}
               for key, row in sorted(results.items())]
    # Stabilize insignificant floating-point differences across BLAS/SciPy builds.
    for entry in payload:
        for field in ("mean", "sd", "p", "holm"):
            entry[field] = float(f"{entry[field]:.13g}")
        entry["cell_means"] = {cell: float(f"{value:.13g}") for cell, value in entry["cell_means"].items()}
        entry["ci"] = [float(f"{bound:.13g}") for bound in entry["ci"]]
    outputs = {
        TEX: table(results),
        ROOT / "verification/beta_statistics.json": json.dumps(payload, indent=2) + "\n",
    }
    for path, contents in outputs.items():
        if args.check:
            if path.suffix == ".json":
                assert json.loads(path.read_text()) == json.loads(contents), path
            else:
                assert path.read_text() == contents, path
        else:
            path.write_text(contents)
    print(f"{sum(len(r['rows']) for r in records)} runs; " +
          ", ".join(f"{sum(r['verdict']==label for r in results.values())} {label.lower()}"
                    for label in ("Cost", "Unresolved", "Gain")))


if __name__ == "__main__":
    main()
