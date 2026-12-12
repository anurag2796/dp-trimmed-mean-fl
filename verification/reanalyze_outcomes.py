"""Regenerate matched-seed diagnostics, C22 tables and the adaptive-attack comparison."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
from matplotlib import pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
CAPSTONE = Path("results/capstone")
C22_DIR = "2026-11-21-c22-partial-participation"
CELL_ORDER = ("Q00", "Q01", "Q10", "Q11")
ALPHA = 0.05
COLLAPSE = 55
DRAWS = 10_000
INFERENCE_SEED = 20261124

RECORD_META_FIELDS = (
    "clients", "rounds", "local_epochs", "lr", "clip", "trim_ratio",
    "target_epsilon", "delta", "sampling_rate_q", "attack", "attack_fraction",
    "attack_params", "research_git_commit",
)
RECORD_FIELDS = (
    "rep", "cell", "attack", "final_accuracy", "seeds", "noise_multiplier",
    "sensitivity", "noise_std", "accounted_epsilon",
)


def records_for(root, directory, prefix):
    return sorted((root / CAPSTONE / directory).glob(prefix + "*.json"))


def adaptive_record_paths(root):
    for study, directory in (
        ("C16", "2026-11-20-c16-adaptive-attack"),
        ("C17", "2026-11-20-c17-adaptive-attack-repeat"),
        ("C18", "2026-11-20-c18-adaptive-attack-large-n"),
    ):
        paths = records_for(root, directory, f"{study.lower()}_pgd_*/{study.lower()}_pgd_")
        if len(paths) != 3:
            raise ValueError(f"{study} expected 3 result records, found {len(paths)}")
        yield from ((study, path) for path in paths)

    paths = records_for(root, "2026-11-21-c21-trim-aware-attack", "c21_")
    if len(paths) != 4:
        raise ValueError(f"C21 expected 4 result records, found {len(paths)}")
    yield from (("C21", path) for path in paths)

    paths = records_for(root, "2026-11-24-audit-c21", "audit_c21_")
    if len(paths) != 2:
        raise ValueError(f"C21 follow-up expected 2 result records, found {len(paths)}")
    yield from (("C21 follow-up", path) for path in paths)

    paths = records_for(root, C22_DIR, "c22_")
    if len(paths) != 2:
        raise ValueError(f"C22 expected 2 result records, found {len(paths)}")
    yield from (("C22", path) for path in paths)


def baseline_record_paths(root):
    return (
        ("C1, N=80", root / CAPSTONE / "2026-10-05-final/main_n80_eps1.json"),
        ("C4, N=80", root / CAPSTONE / "2026-11-16-c4-price-map/c4_ipm_n80_eps1.json"),
    )


def export_accuracy_records(root, destination):
    """Write only final public-test accuracy and fields required to reproduce the tables."""
    paths = (*baseline_record_paths(root), *adaptive_record_paths(root))
    pairing_ids = {}
    for _, path in paths:
        source = json.loads(path.read_text())
        records = []
        for row in source["records"]:
            seed_vector = tuple(sorted(row["seeds"].items()))
            pairing_id = pairing_ids.setdefault(seed_vector, len(pairing_ids))
            projected_row = {key: row[key] for key in RECORD_FIELDS if key in row}
            projected_row["seeds"] = {"pairing_id": pairing_id}
            records.append(projected_row)
        projected = {
            "meta": {key: source["meta"][key] for key in RECORD_META_FIELDS if key in source["meta"]},
            "records": records,
        }
        output = destination / path.relative_to(root)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(projected, separators=(",", ":")) + "\n")


@dataclass
class Experiment:
    meta: dict
    outcomes: dict
    rows: dict
    seed_keys: tuple

    @classmethod
    def read(cls, path):
        data = json.loads(path.read_text())
        rows = {}
        seeds = {}
        for row in data["records"]:
            rep = row["rep"]
            condition = "attacked" if row["attack"] else "clean"
            key = (row["cell"], condition)
            if row["cell"] not in CELL_ORDER:
                raise ValueError(f"{path}: unrecognized cell {row['cell']}")
            if key not in rows:
                rows[key] = {}
            if rep in rows[key]:
                raise ValueError(f"{path}: duplicate {key}, replication {rep}")
            if not math.isfinite(row["final_accuracy"]) or not 0 <= row["final_accuracy"] <= 1:
                raise ValueError(f"{path}: invalid final accuracy at {key}, replication {rep}")
            rows[key][rep] = row
            if rep in seeds and row["seeds"] != seeds[rep]:
                raise ValueError(f"{path}: mismatched matched-seed cell at replication {rep}")
            seeds[rep] = row["seeds"]

        reps = sorted(seeds)
        if reps != list(range(len(reps))):
            raise ValueError(f"{path}: expected complete contiguous replications")
        seed_keys = tuple(tuple(sorted(seeds[rep].items())) for rep in reps)
        if len(set(seed_keys)) != len(reps):
            raise ValueError(f"{path}: duplicate seed vectors")
        ordered_rows = {}
        outcomes = {}
        for cell in CELL_ORDER:
            for condition in ("clean", "attacked"):
                key = cell, condition
                if key not in rows or set(rows[key]) != set(reps):
                    raise ValueError(f"{path}: missing cells at {key}")
                ordered_rows[key] = [rows[key][rep] for rep in reps]
                outcomes[key] = 100 * np.array([row["final_accuracy"] for row in ordered_rows[key]])
        return cls(data["meta"], outcomes, ordered_rows, seed_keys)

    def attacked(self):
        return self.outcomes["Q10", "attacked"], self.outcomes["Q11", "attacked"]


def t_summary(values):
    n = len(values)
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(1 - ALPHA / 2, n - 1))
    p = float(2 * stats.t.sf(abs(mean / se), n - 1)) if se else float(mean == 0)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "t_crit": t_crit,
        "t95": [mean - t_crit * se, mean + t_crit * se],
        "t_p": p,
    }


def holm(p_values):
    adjusted = np.empty(len(p_values))
    running_max = 0
    for rank, index in enumerate(np.argsort(p_values)):
        running_max = max(running_max, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running_max)
    return adjusted


def sign_flip_interval(d, positive, alpha=ALPHA):
    """Invert two-sided sign-flip tests for a symmetric paired-difference location."""
    positive_counts = positive.sum(axis=1)
    negative_counts = d.size - positive_counts
    positive_sums = np.where(positive, d, 0).sum(axis=1)
    positive_means = np.divide(
        positive_sums,
        positive_counts,
        out=np.zeros(positive.shape[0]),
        where=positive_counts != 0,
    )
    negative_means = np.divide(
        d.sum() - positive_sums,
        negative_counts,
        out=np.zeros(positive.shape[0]),
        where=negative_counts != 0,
    )
    # For any mixed sign vector, |mean(s * (d - θ))| >= |mean(d - θ)|
    # exactly between the two subgroup means. Each interval contains mean(d).
    lower = np.minimum(positive_means, negative_means)
    upper = np.maximum(positive_means, negative_means)
    constant = (positive_counts == 0) | (negative_counts == 0)
    lower[constant], upper[constant] = -np.inf, np.inf
    required = math.floor(alpha * (len(positive) + 1))
    p = (1 + np.count_nonzero((lower <= 1e-12) & (upper >= -1e-12))) / (len(positive) + 1)
    if required == 0:
        return [-math.inf, math.inf], p
    lower_endpoint = float(np.partition(lower, required - 1)[required - 1])
    upper_endpoint = float(np.partition(upper, len(upper) - required)[len(upper) - required])
    return [lower_endpoint, upper_endpoint], p


def collapse_mask(accuracy):
    return accuracy <= COLLAPSE


def analyze_pair(mean, trim, rng):
    d = trim - mean
    mean_collapse, trim_collapse = collapse_mask(mean), collapse_mask(trim)
    retained = ~(mean_collapse | trim_collapse)
    boot_indices = rng.integers(0, d.size, (DRAWS, d.size))
    bootstrap = np.quantile(d[boot_indices].mean(axis=1), [ALPHA / 2, 1 - ALPHA / 2])
    flips = rng.integers(0, 2, (DRAWS, d.size), dtype=np.int8).astype(bool)
    sign_flip, sign_flip_p = sign_flip_interval(d, flips)
    num_mean, num_trim = int(mean_collapse.sum()), int(trim_collapse.sum())
    mean_only = int((mean_collapse & ~trim_collapse).sum())
    trim_only = int((trim_collapse & ~mean_collapse).sum())
    return {
        **t_summary(d),
        "mean_collapse": num_mean,
        "trim_collapse": num_trim,
        "mean_collapse_rate": num_mean / d.size,
        "trim_collapse_rate": num_trim / d.size,
        "fisher_p": float(stats.fisher_exact(
            [[num_mean, d.size - num_mean], [num_trim, d.size - num_trim]]
        ).pvalue),
        "mean_only_collapse": mean_only,
        "trim_only_collapse": trim_only,
        "mcnemar_p": (
            float(stats.binomtest(mean_only, mean_only + trim_only).pvalue)
            if mean_only + trim_only else 1.0
        ),
        "excluded_n": int(retained.sum()),
        "excluded_d": float(d[retained].mean()) if retained.any() else None,
        "median": float(np.median(d)),
        "bootstrap95": bootstrap.tolist(),
        "sign_flip95": sign_flip,
        "sign_flip_p": sign_flip_p,
        "d": d,
        "collapsed": ~retained,
    }


def stable_value(rows, field):
    values = {row[field] for row in rows}
    if len(values) != 1:
        raise ValueError(f"Expected a unique {field}, found {values}")
    return values.pop()


def c22_summary(experiment):
    meta = experiment.meta
    q = Fraction(str(meta["sampling_rate_q"]))
    n_public = q * meta["clients"]
    k = math.floor(Fraction(str(meta["trim_ratio"])) * n_public)
    denominator = float(n_public - 2 * k)
    expected_sensitivities = {
        "Q10": meta["clip"] / float(n_public),
        "Q11": math.sqrt(2) * meta["clip"] / denominator,
    }
    cells = experiment.outcomes
    mean_att, trim_att = experiment.attacked()
    mean_clean, trim_clean = cells["Q10", "clean"], cells["Q11", "clean"]
    differences = {
        "private_effect": trim_att - mean_att,
        "nonprivate_benefit": cells["Q01", "attacked"] - cells["Q00", "attacked"],
        "clean_cost": mean_clean - trim_clean,
        "damage_avoided": (mean_clean - mean_att) - (trim_clean - trim_att),
    }
    np.testing.assert_allclose(
        differences["private_effect"], differences["damage_avoided"] - differences["clean_cost"],
        atol=1e-12,
    )
    multiplier = stable_value(experiment.rows["Q10", "attacked"], "noise_multiplier")
    accounted_epsilon = stable_value(experiment.rows["Q10", "attacked"], "accounted_epsilon")
    for cell, sensitivity in expected_sensitivities.items():
        for condition in ("clean", "attacked"):
            rows = experiment.rows[cell, condition]
            np.testing.assert_allclose(
                (
                    stable_value(rows, "noise_multiplier"),
                    stable_value(rows, "sensitivity"),
                    stable_value(rows, "noise_std"),
                    stable_value(rows, "accounted_epsilon"),
                ),
                (multiplier, sensitivity, multiplier * sensitivity, accounted_epsilon),
                rtol=1e-8,
            )
    return {
        "q": float(q),
        "n_public": float(n_public),
        "k": k,
        "denominator": denominator,
        "noise_multiplier": multiplier,
        "accounted_epsilon": accounted_epsilon,
        "noise_ratio": expected_sensitivities["Q11"] / expected_sensitivities["Q10"],
        "t": meta["rounds"],
        "clip": meta["clip"],
        "lr": meta["lr"],
        "local_epochs": meta["local_epochs"],
        "n_pop": meta["clients"],
        "beta": meta["trim_ratio"],
        "delta": meta["delta"],
        "target_epsilon": meta["target_epsilon"],
        "attack_fraction": meta["attack_fraction"],
        "attack_params": meta["attack_params"],
        "registration_commit": meta["research_git_commit"],
        "cells": {
            f"{cell}_{condition}": {
                **t_summary(cells[cell, condition]),
                "collapse": int(collapse_mask(cells[cell, condition]).sum()),
                "collapse_rate": float(collapse_mask(cells[cell, condition]).mean()),
            }
            for cell, condition in cells
        },
        "contrasts": {key: t_summary(values) for key, values in differences.items()},
    }


def show_value(value):
    return f"{value:.2f}"


def signed(value):
    return f"{value:+.2f}"


def interval(bounds):
    lo, hi = bounds
    return f"[{signed(lo)}, {signed(hi)}]"


def p_value(value):
    rendered = f"{value:.3g}"
    if "e" not in rendered:
        return rendered
    mantissa, power = rendered.split("e")
    return rf"${mantissa}\times10^{{{int(power)}}}$"


def row(*entries):
    return " & ".join(map(str, entries)) + r" \\" + "\n"


def c22_tex(summaries):
    s = r"""% Run verification/reanalyze_outcomes.py to regenerate.
\begin{table}[t]
\centering
\small
\caption{C22 final test accuracy (\%) and collapsed runs at each rate. Collapse means accuracy $\le55\%$. The count in parentheses is out of 80 matched seeds per cell.}
\label{tab:c22-cells}
\begin{tabular}{llrr}
\toprule
Cell & Condition & $q=0.25$ & $q=0.50$ \\
\midrule
"""
    for cell in CELL_ORDER:
        for condition in ("clean", "attacked"):
            key = f"{cell}_{condition}"
            columns = [f"{c['cells'][key]['mean']:.2f} ({c['cells'][key]['collapse']})" for c in summaries]
            s += row(f"${cell[0]}_{{{cell[1:]}}}$", condition, *columns)
    s += "\\bottomrule\n\\end{tabular}\n\\end{table}\n\n"
    s += r"""\begin{table*}[t]
\centering
\small
\caption{C22 mean paired contrasts in percentage points, with sample SD and nominal 95\% Student-$t$ intervals. The two $D$ contrasts form the Holm family. Positive clean cost is the accuracy sacrificed by trimming without attack.}
\label{tab:c22-contrasts}
\begin{tabular}{clrrrrr}
\toprule
$q$ & Contrast & Mean & SD & Nominal 95\% CI & $p$ & Holm $p$ \\
\midrule
"""
    for i, c in enumerate(summaries):
        if i:
            s += "\\midrule\n"
        for key, label in (
            ("private_effect", r"$D=Q_{11}^{\rm att}-Q_{10}^{\rm att}$"),
            ("nonprivate_benefit", r"$Q_{01}^{\rm att}-Q_{00}^{\rm att}$"),
            ("clean_cost", r"$Q_{10}^{\rm clean}-Q_{11}^{\rm clean}$"),
            ("damage_avoided", "Private damage avoided"),
        ):
            stats_row = c["contrasts"][key]
            s += row(
                f"{c['q']:.2f}" if key == "private_effect" else "",
                label,
                signed(stats_row["mean"]),
                show_value(stats_row["sd"]),
                interval(stats_row["t95"]),
                p_value(stats_row["t_p"]),
                p_value(stats_row["holm_p"]) if key == "private_effect" else "--",
            )
    s += "\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    s += "\n"
    for q, name in ((0.25, "Quarter"), (0.5, "Half")):
        c = next(c for c in summaries if c["q"] == q)
        s += f"\\newcommand{{\\AuditCxxii{name}Noise}}{{{c['noise_multiplier']:.6f}}}\n"
        s += f"\\newcommand{{\\AuditCxxii{name}K}}{{{c['k']}}}\n"
        s += f"\\newcommand{{\\AuditCxxii{name}D}}{{{c['denominator']:.0f}}}\n"
    ratios = {round(c["noise_ratio"], 8) for c in summaries}
    if len(ratios) != 1:
        raise ValueError("C22 noise ratios differ")
    s += f"\\newcommand{{\\AuditCxxiiNoiseRatio}}{{{ratios.pop():.2f}}}\n"
    return s


def plot_strip(series, out):
    rng = np.random.default_rng(INFERENCE_SEED)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(6.8, 2.65), layout="constrained")
        ax.axvline(0, color="0.35", ls="--", lw=0.8, zorder=0)
        for j, (label, pair) in enumerate(series.items()):
            jitter = j + rng.uniform(-0.20, 0.20, pair["n"])
            y = pair["d"]
            mask = pair["collapsed"]
            ax.scatter(y[~mask], jitter[~mask], s=13, color="#245888", alpha=0.70,
                       label="Neither arm collapsed" if j == 0 else None)
            ax.scatter(y[mask], jitter[mask], s=17, marker="x", linewidths=0.85,
                       color="#a43624", alpha=0.78,
                       label="At least one arm collapsed" if j == 0 else None)
            ax.scatter([pair["median"]], [j - 0.30], marker="D", color="black", s=16,
                       label="Median" if j == 0 else None)
        ax.set_yticks(range(len(series)), list(series))
        ax.set_xlabel("Attacked trimmed minus attacked mean accuracy (percentage points)")
        ax.invert_yaxis()
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3, frameon=False,
                  borderaxespad=0, handletextpad=0.35, columnspacing=1.2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_axisbelow(True)
        ax.yaxis.grid(color="#e0e4ea", linewidth=0.6)
        fig.savefig(out, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)


def robust_tex(series):
    s = r"""% Run verification/reanalyze_outcomes.py to regenerate.
\begin{table*}[t]
\centering
\small
\caption{Post-hoc collapse sensitivity of paired attacked accuracy. Intervals are nominal 95\% and in percentage points, as are $D$ and the median. The conditional column gives the mean and retained pair count after excluding any pair that collapsed.}
\label{tab:audit-robust}
\begin{tabular}{lrrrrrr}
\toprule
Setting & $n$ & $D$ & Median & Conditional $D$ ($n$) & Bootstrap CI & Sign-flip CI \\
\midrule
"""
    for label, p in series.items():
        s += row(
            label, p["n"], signed(p["mean"]), signed(p["median"]),
            f"{signed(p['excluded_d'])} ({p['excluded_n']})" if p["excluded_d"] is not None else "--",
            interval(p["bootstrap95"]), interval(p["sign_flip95"]),
        )
    s += "\\bottomrule\n\\end{tabular}\n\\end{table*}\n\n"
    s += r"""\begin{table}[t]
\centering
\small
\caption{Collapse counts by attacked arm ($n$ as in Table~\ref{tab:audit-robust}). Fisher's exact test is descriptive for these paired runs. The exact McNemar test uses only discordant pairs.}
\label{tab:audit-collapse}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrr}
\toprule
Setting & Mean & Trim & Fisher $p$ & McNemar $p$ \\
\midrule
"""
    for label, p in series.items():
        s += row(
            label, p["mean_collapse"], p["trim_collapse"],
            p_value(p["fisher_p"]), p_value(p["mcnemar_p"]),
        )
    s += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    return s


ATTACK_TYPES = ("owned_pgd", "owned_trim")


def compare_attacks(adaptive):
    rows = []
    for study, path, experiment in adaptive:
        a, b = experiment.attacked()
        meta = experiment.meta
        rows.append({
            "study": study,
            "record": path,
            "n": len(a),
            "clients": meta["clients"],
            "target_epsilon": meta["target_epsilon"],
            "q": meta["sampling_rate_q"],
            "fraction": meta["attack_fraction"],
            "attack": meta["attack"],
            "Q10": float(a.mean()),
            "Q11": float(b.mean()),
            "D": float((b - a).mean()),
        })
    matched = {}
    for n, target in ((80, 4), (80, 1), (320, 1)):
        pair = [
            (exp, row) for (_, _, exp), row in zip(adaptive, rows)
            if row["study"] in ("C21", "C21 follow-up")
            and row["clients"] == n and row["target_epsilon"] == target
        ]
        if len(pair) != 2 or pair[0][0].seed_keys != pair[1][0].seed_keys:
            raise ValueError(f"C21 N={n}, target={target}: missing same-seed comparison")
        if {row["attack"] for _, row in pair} != set(ATTACK_TYPES):
            raise ValueError("Expected mean and trim attack surrogates")
        for cell in CELL_ORDER:
            if not np.array_equal(pair[0][0].outcomes[cell, "clean"], pair[1][0].outcomes[cell, "clean"]):
                raise ValueError(f"C21 N={n}, target={target}: mismatched clean cell {cell}")
        pair_rows = [row for _, row in pair]
        matched[f"{n}/{target}"] = {
            "dstar": min(r["Q11"] for r in pair_rows) - min(r["Q10"] for r in pair_rows),
            "sources": [r["record"] for r in pair_rows],
        }
    return rows, matched


def attack_tex(rows, matched):
    s = r"""% Run verification/reanalyze_outcomes.py to regenerate.
\begin{table}[t]
\centering
\small
\caption{Attacked final test accuracy (\%) under the available adaptive attacks. Settings give the cohort or population size, target $\epsilon$, sample rate $q$, and compromised share $\rho$. PGD denotes a mean surrogate. Trim denotes a trim-aware surrogate. C21 and its follow-up compare attacks on the same seed streams in the three C21 settings.}
\label{tab:audit-attack}
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{llrrrr}
\toprule
Study / attack & $(N,\epsilon,q,\rho)$ & $n$ & $Q_{10}$ & $Q_{11}$ & $D$ \\
\midrule
"""
    for r in rows:
        settings = ", ".join(
            (str(r["clients"]), f"{r['target_epsilon']:g}", f"{r['q']:g}", f"{r['fraction']:g}")
        )
        attack = "PGD" if r["attack"] == "owned_pgd" else "Trim"
        s += row(
            f"{r['study'].replace(' follow-up', ' repeat')} {attack}", settings, r["n"], show_value(r["Q10"]), show_value(r["Q11"]), signed(r["D"]),
        )
    s += "\\bottomrule\n\\end{tabular}\n\\end{table}\n\n"
    s += f"\\newcommand{{\\AuditCxxiMatchedDStar}}{{{signed(matched['80/4']['dstar'])}}}\n"
    s += f"\\newcommand{{\\AuditCxxiEightyDStar}}{{{signed(matched['80/1']['dstar'])}}}\n"
    s += f"\\newcommand{{\\AuditCxxiThreeTwentyDStar}}{{{signed(matched['320/1']['dstar'])}}}\n"
    return s


def c22_macros_tex(summaries, series):
    lines = ["% Run verification/reanalyze_outcomes.py to regenerate."]
    population = stable_value(summaries, "n_pop")
    trim_ratio = stable_value(summaries, "beta")
    coalition_fraction = stable_value(summaries, "attack_fraction")
    seed_counts = [series[f"C22, q={row['q']:.2f}"] for row in summaries]
    cohort = {
        "Population": population,
        "TrimRatio": f"{trim_ratio:.2f}",
        "CoalitionPercent": f"{100 * coalition_fraction:g}",
        "Seeds": stable_value(seed_counts, "n"),
    }
    for name, value in cohort.items():
        lines.append(rf"\newcommand{{\Cxxii{name}}}{{{value}}}")
    coalition_size = round(population * coalition_fraction)
    for label, entry in zip(("Quarter", "Half"), sorted(summaries, key=lambda row: row["q"]), strict=True):
        q = entry["q"]
        pair = series[f"C22, q={q:.2f}"]
        primary = entry["contrasts"]["private_effect"]
        low, high = primary["t95"]
        values = {
            "Rate": f"{q:.2f}",
            "D": "$" + f"{primary['mean']:+.2f}$",
            "CI": f"$[{low:+.2f}, {high:+.2f}]$",
            "Holm": "$" + f"{primary['holm_p']:.5f}$",
            "MeanAttacked": f"{entry['cells']['Q10_attacked']['mean']:.2f}",
            "TrimAttacked": f"{entry['cells']['Q11_attacked']['mean']:.2f}",
            "MeanCollapse": pair["mean_collapse"],
            "TrimCollapse": pair["trim_collapse"],
            "Median": f"{pair['median']:+.2f}" if pair["median"] else "0.00",
            "ExceedsTrim": f"{100 * stats.binom.sf(entry['k'], coalition_size, q):.1f}",
        }
        for name, value in values.items():
            lines.append(rf"\newcommand{{\Cxxii{label}{name}}}{{{value}}}")
    return "\n".join(lines) + "\n"


def check_archived_c22(archive_path, summaries):
    archive = json.loads(archive_path.read_text())
    for entry in summaries:
        original = next(v for v in archive["configs"].values() if v["q"] == entry["q"])
        regenerated = entry["contrasts"]["private_effect"]
        stored = original["primary"]
        np.testing.assert_allclose(
            (regenerated["mean"], regenerated["sd"], *regenerated["t95"], regenerated["holm_p"]),
            (stored["mean"], stored["sd"], *stored["ci95"], stored["holm_p"]),
            atol=1e-5,
        )
        for cell, outcome in entry["cells"].items():
            np.testing.assert_allclose(outcome["mean"], original["cell_means"][cell]["mean"], atol=1e-10)


def config_label(study, experiment):
    if study == "C22":
        return f"C22, q={experiment.meta['sampling_rate_q']:.2f}"
    return f"{study}, N={experiment.meta['clients']}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records-root", type=Path, default=ROOT)
    ap.add_argument("--output-root", type=Path, default=ROOT)
    ap.add_argument("--export-accuracy-records", type=Path)
    opts = ap.parse_args()
    if opts.export_accuracy_records:
        export_accuracy_records(opts.records_root, opts.export_accuracy_records)
        return

    out_sections = opts.output_root / "paper/latex/sections"
    out_figures = opts.output_root / "paper/latex/figures"
    out_verification = opts.output_root / "verification"
    for p in (out_sections, out_figures, out_verification):
        p.mkdir(exist_ok=True, parents=True)

    adaptive = [
        (study, path.relative_to(opts.records_root).as_posix(), Experiment.read(path))
        for study, path in adaptive_record_paths(opts.records_root)
    ]
    baselines = [
        (label, path.relative_to(opts.records_root).as_posix(), Experiment.read(path))
        for label, path in baseline_record_paths(opts.records_root)
    ]
    selected = [*baselines] + [
        (config_label(study, exp), source, exp)
        for study, source, exp in adaptive if study in ("C18", "C22")
    ]
    rng = np.random.default_rng(INFERENCE_SEED)
    series = {
        label: {**analyze_pair(*experiment.attacked(), rng), "record": path}
        for label, path, experiment in selected
    }
    for labels in (
        [label for label in series if label.startswith("C1,")],
        [label for label in series if label.startswith("C4,")],
        [label for label in series if label.startswith("C18,")],
        [label for label in series if label.startswith("C22,")],
    ):
        # The C4 panel only includes one of its original 12 tests. A singleton
        # adjustment here would be new and cannot represent the historical family.
        if labels[0].startswith("C4,"):
            continue
        for field in ("t_p", "sign_flip_p"):
            for label, p_adjusted in zip(labels, holm([series[label][field] for label in labels])):
                series[label][field + "_holm"] = float(p_adjusted)

    summaries = [c22_summary(exp) for study, _, exp in adaptive if study == "C22"]
    for entry, p_adjusted in zip(summaries, holm([e["contrasts"]["private_effect"]["t_p"] for e in summaries])):
        entry["contrasts"]["private_effect"]["holm_p"] = float(p_adjusted)
    archive_path = opts.records_root / CAPSTONE / C22_DIR / "analysis.json"
    if archive_path.exists():
        check_archived_c22(archive_path, summaries)
        print("C22 primary means, SDs, intervals, Holm p-values, and all cell means agree with archived analysis.")

    attacks, matched = compare_attacks(adaptive)
    (out_sections / "audit_c22_table.tex").write_text(c22_tex(summaries))
    (out_sections.parent / "macros_c22.tex").write_text(c22_macros_tex(summaries, series))
    (out_sections / "audit_robust_table.tex").write_text(robust_tex(series))
    (out_sections / "audit_attack_table.tex").write_text(attack_tex(attacks, matched))
    plot_strip(series, out_figures / "audit_paired_differences.pdf")
    result = {
        "collapse_accuracy_percent": COLLAPSE,
        "bootstrap_and_sign_flip_draws": DRAWS,
        "inference_seed": INFERENCE_SEED,
        "paired": {
            label: {key: val for key, val in values.items() if key not in ("d", "collapsed")}
            for label, values in series.items()
        },
        "c22": summaries,
        "adaptive_attacks": attacks,
        "c21_matched_dstar": matched,
    }
    (out_verification / "outcome_statistics.json").write_text(json.dumps(result, indent=2) + "\n")
    for label, p in series.items():
        conditional = signed(p['excluded_d']) if p['excluded_d'] is not None else 'undefined'
        print(
            f"{label}: n={p['n']}, D={p['mean']:+.4f}, median={p['median']:+.4f}, "
            f"collapse={p['mean_collapse']}/{p['trim_collapse']}, "
            f"Fisher p={p['fisher_p']:.5f}, conditional D={conditional} "
            f"(n={p['excluded_n']}), bootstrap {interval(p['bootstrap95'])}, "
            f"sign-flip {interval(p['sign_flip95'])}, sign p={p['sign_flip_p']:.5f}"
        )
    for setting, comparison in matched.items():
        print(f"C21 same-seed D* for N/target={setting}: {comparison['dstar']:+.6f} pp.")


if __name__ == "__main__":
    main()
