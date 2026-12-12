#!/usr/bin/env python3
"""Regenerate the historical test inventory from the recorded analyses."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
import math
from pathlib import Path
import re
import warnings

from scipy.stats import t

from generate_limits_macros import RESEARCH_DIR, analyze_study

CAPSTONE = RESEARCH_DIR / "results" / "capstone"
JOINT_PATH = CAPSTONE / "2026-11-21-joint-eps1" / "analysis.json"
TEX_PATH = RESEARCH_DIR / "paper" / "latex" / "sections" / "appendix_families.tex"
CSV_PATH = RESEARCH_DIR / "verification" / "family_membership.csv"
ANALYSIS_DIRS = {
    "c13": "2026-11-19-c13b-eval",
    "c14": "2026-11-19-c14b-eval",
    "c15": "2026-11-20-c15-unclipped-attacks",
    "c16": "2026-11-20-c16-adaptive-attack",
    "c17": "2026-11-20-c17-adaptive-attack-repeat",
    "c18": "2026-11-20-c18-adaptive-attack-large-n",
    "c19": "2026-11-20-c19-all-attacks-large-n",
}
LIMIT_STUDIES = {"c6", "c7", "c8", "c9", "c10", "c11", *ANALYSIS_DIRS}
FIGURE_REFERENCE = "c4_ipm_n80_eps1"
BASELINE_TESTS = {
    "c1_main_n80_eps1",
    FIGURE_REFERENCE,
    "c6_clip0.4_ipm_n80_eps1",
    "c15d_ipm4_n80_eps1",
}
VERDICTS = {
    "trimming pays": "pays",
    "trimming costs": "costs",
    "unresolved": "unresolved",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def short_verdict(label: str) -> str:
    try:
        return VERDICTS[label.lower()]
    except KeyError as error:
        raise ValueError(f"Unexpected verdict: {label}") from error


def unadjusted_p(stats: dict) -> float:
    if stats["se"] == 0:
        return float(stats["mean"] == 0)
    return float(2 * t.sf(abs(stats["mean"] / stats["se"]), stats["df"]))


def close(observed: float, expected: float, label: str) -> None:
    if not math.isclose(observed, expected, rel_tol=0, abs_tol=0.01):
        raise ValueError(f"{label}: recorded {observed:.6g}, recomputed {expected:.6g}")


def validate_stats(stats: dict, label: str) -> None:
    se = stats["sd"] / math.sqrt(stats["n"])
    close(stats["se"], se, f"{label} SE")
    half_width = t.ppf(0.975, stats["df"]) * se
    close(stats["ci95"][0], stats["mean"] - half_width, f"{label} lower CI")
    close(stats["ci95"][1], stats["mean"] + half_width, f"{label} upper CI")
    close(stats["p_val"], unadjusted_p(stats), f"{label} Student-t p")


def validate_holm(rows: list[dict], id_key: str, archived_tally: dict) -> Counter:
    ordered = sorted(rows, key=lambda row: unadjusted_p(row["stats"]))
    previous = 0.0
    verdicts = Counter()
    for index, row in enumerate(ordered):
        stats = row["stats"]
        adjusted = min(1.0, max(previous, (len(ordered) - index) * unadjusted_p(stats)))
        close(row["holm_p"], adjusted, f"{row[id_key]} Holm p")
        previous = adjusted
        verdict = "unresolved"
        if adjusted < 0.05 and stats["mean"] != 0:
            verdict = "pays" if stats["mean"] > 0 else "costs"
        if verdict != short_verdict(row["holm_label"]):
            raise ValueError(f"{row[id_key]}: Holm verdict changed to {verdict}")
        verdicts[verdict] += 1

    if archived_tally != {**verdicts, "total": len(ordered)}:
        raise ValueError(f"{id_key}: archived Holm tally disagrees with recomputation")
    return verdicts


def local_labels(tests: list[dict]) -> dict[str, str]:
    sources = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for study in ("c6", "c7", "c8", "c9", "c10", "c11"):
            sources[study] = analyze_study(study)
    for study, directory in ANALYSIS_DIRS.items():
        sources[study] = read_json(CAPSTONE / directory / "analysis.json")
    sources["c4"] = read_json(CAPSTONE / "2026-11-16-c4-price-map" / "c4_summary.json")
    sources["c5"] = read_json(CAPSTONE / "2026-11-16-c5-attacks" / "c5_summary.json")
    sources["c15"] = sources["c15"]["arms"]["arm_d"]

    labels = {}
    for test in tests:
        study, name, test_id = (test[key] for key in ("study", "config_name", "test_id"))
        if study == "c1":
            low, high = test["stats"]["ci95"]
            label = "trimming costs" if high < 0 else "trimming pays" if low > 0 else "unresolved"
        elif study in ("c13", "c14"):
            config = sources[study]["settings"][test_id.removeprefix(study + "_")]["primary"]
            label = config["label"] if study == "c14" else config["holm_label"]
        else:
            config = sources[study]["configs"][name]
            contrast = config["D"] if "D" in config else config["primary"]
            nominal = study == "c10" or name == "c5_alie_n80_eps1"
            label = contrast["nominal_label" if nominal else "holm_label"]
        labels[test_id] = short_verdict(label)
    return labels


def config_description(test: dict) -> str:
    study, name, clients = (test[key] for key in ("study", "config_name", "cohort_size"))
    attack = {
        "ipm": "IPM",
        "fangtrim": "Fang",
        "fang": "Fang",
        "alie": "ALIE",
        "minmax": "Min-Max",
        "signflip": "Sign-flip",
        "owned_pgd": "PGD",
    }[test["attack_name"]]
    params = [f"N={clients}"]
    if study == "c6":
        params.append("C=" + re.search(r"_clip([.0-9]+)_", name)[1])
    if study in {"c7", "c16", "c17", "c18"}:
        params.append(f"{float(re.search(r'_frac([.0-9]+)_', name)[1]):.0%} attackers")
    if study == "c8":
        params.append("Dirichlet " + re.search(r"_a([.0-9]+)_", name)[1])
    if study == "c9":
        params.append("fixed shard size")
    if study == "c10" and "cifar" in name:
        params.append("CIFAR-10")
    if study == "c11":
        params.append("T=" + re.search(r"_T(\d+)_", name)[1])
    if study in {"c13", "c14"}:
        params.append("extended tuning" if study == "c14" else "tuned")
    if study == "c15":
        params.append("scale " + re.search(r"(?:ipm|signflip)(\d+)_", name)[1])
    return ", ".join([attack, *params])


def assemble() -> tuple[list[dict], list[tuple[str, dict]], float]:
    archive = read_json(JOINT_PATH)
    tests = archive["tests"]
    local = local_labels(tests)
    pooled = archive["sensitivity_merged"]
    units = pooled["units"]
    if len(tests) != 55 or len(local) != 55 or len(units) != 47:
        raise ValueError("Expected 55 unique tests and 47 pooled units")
    if sum(test["study"] in LIMIT_STUDIES for test in tests) != 48:
        raise ValueError("Expected 48 study-local tests")

    group_ids = {}
    named_groups = []
    for unit in units:
        unit_id = unit["unit_id"]
        stats = unit["stats"]
        validate_stats(stats, unit_id)
        pool_id = f"P{len(named_groups) + 1}" if unit["is_pooled"] else ""
        if pool_id:
            named_groups.append((pool_id, unit))
        for test_id in unit["source_test_ids"]:
            if test_id in group_ids:
                raise ValueError(f"Test belongs to two pooled units: {test_id}")
            group_ids[test_id] = (pool_id, unit_id, short_verdict(unit["holm_label"]))

    if group_ids.keys() != local.keys():
        raise ValueError("Each test must belong to exactly one comparison unit")

    joint_tally = validate_holm(tests, "test_id", archive["joint_holm_55"]["tally"])
    pooled_tally = validate_holm(units, "unit_id", pooled["holm_tally"])
    baseline = [test["stats"] for test in tests if test["test_id"] in BASELINE_TESTS]
    if len(baseline) != len(BASELINE_TESTS):
        raise ValueError("Missing comparable baseline")
    mean_baseline = sum(st["n"] * st["mean"] for st in baseline) / sum(st["n"] for st in baseline)

    rows = []
    for test in tests:
        test_id = test["test_id"]
        stats = test["stats"]
        validate_stats(stats, test_id)
        is_limit = test["study"] in LIMIT_STUDIES
        pool_id, unit_id, pooled_verdict = group_ids[test_id]
        rows.append({
            "study": test["study"].upper(),
            "test_id": test_id,
            "configuration": config_description(test),
            "record": test["relative_path"],
            "n": stats["n"],
            "mean": stats["mean"],
            "sd": stats["sd"],
            "ci95_low": stats["ci95"][0],
            "ci95_high": stats["ci95"][1],
            "local_verdict": local[test_id],
            "joint_holm_p": test["holm_p"],
            "joint_holm_verdict": short_verdict(test["holm_label"]),
            "limits_48": is_limit,
            "joint_55": True,
            "figure_7": is_limit or test_id == FIGURE_REFERENCE,
            "pooled_unit": unit_id,
            "pooled_group": pool_id,
            "pooled_holm_verdict": pooled_verdict,
        })

    limits_tally = Counter(row["local_verdict"] for row in rows if row["limits_48"])
    if limits_tally != {"costs": 33, "unresolved": 13, "pays": 2}:
        raise ValueError(f"Study-local tally mismatch: {dict(limits_tally)}")
    print(f"Local (48): {dict(limits_tally)}; joint (55): {dict(joint_tally)}; "
          f"pooled (47): {dict(pooled_tally)}.")
    print(f"Figure 7 rows: {sum(row['figure_7'] for row in rows)}. "
          f"Four-test seed-weighted baseline: {mean_baseline:+.4f} points.")
    print("Recomputed 55 individual and 47 unit CIs and Holm p-values within 0.01.")
    return rows, named_groups, mean_baseline


def interval(row: dict) -> str:
    return f"${row['mean']:+.2f}$ & $[{row['ci95_low']:+.2f}, {row['ci95_high']:+.2f}]$"


def tex_inventory(rows: list[dict], named_groups: list[tuple[str, dict]], baseline: float) -> str:
    lines = [
        r"\section{Historical Test Families}\label{app:test-families}",
        "",
        r"Tables~\ref{tab:test-families-a} and~\ref{tab:test-families-b} list all 55 tests at "
        r"target $\epsilon=1$. Study-local verdicts use each study's decision rule. "
        r"Intervals are nominal 95\% Student-$t$ intervals. The limits panel contains the 48 rows "
        r"marked in the Limits column. Figure~\ref{fig:limits_forest} adds the C4 anchor "
        r"at $N=80$. Each pool ID combines its rows into one comparison unit. Each ungrouped "
        r"test is its own unit, yielding 47 units in the sensitivity analysis.",
        "",
        f"The seed-weighted descriptive mean across the IPM $N=80$, $C=0.4$ baseline "
        f"tests in C1, C4, C6 and C15 (scale 4) is ${baseline:+.2f}$ points. "
        r"C1 remains separate in the protocol-matched analysis because it used a legacy "
        r"harness and seed schema. The scale-10 C15 IPM row counts as a separate registered "
        r"setting, but server clipping produces the same attack vector as scale 4. "
        r"These totals count settings and can include repeated evidence.",
        "",
    ]
    for part, selected in zip("ab", (rows[:28], rows[28:]), strict=True):
        lines.extend([
            r"\begin{table*}[!t]", r"\centering",
            r"\small",
            rf"\caption{{Historical tests at target $\epsilon=1$ (part {part.upper()}). "
            r"Local and joint columns give verdicts. Limits marks membership in the "
            r"48-setting panel. Pool IDs identify merged units. Pooled gives the verdict after merging and adjusting across 47 units.}",
            rf"\label{{tab:test-families-{part}}}",
            r"\begin{tabular}{llrrlllll}",
            r"\toprule",
            r"Study & Configuration & $D$ & 95\% CI & Local & Joint & Limits & Pool & Pooled \\",
            r"\midrule",
        ])
        for row in selected:
            configuration = row["configuration"].replace("%", r"\%")
            pool = row["pooled_group"] or "--"
            limits = "yes" if row["limits_48"] else "--"
            lines.append(
                f"{row['study']} & {configuration} & {interval(row)} & "
                f"{row['local_verdict']} & {row['joint_holm_verdict']} & {limits} & {pool} & {row['pooled_holm_verdict']} " + r"\\"
            )
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])

    lines.extend([
        r"\begin{table*}[!t]", r"\centering",
        r"\small",
        r"\caption{Merged estimates in the 47-unit sensitivity analysis, with nominal "
        r"95\% intervals and Holm verdicts.}",
        r"\label{tab:pooled-families}",
        r"\begin{tabular}{lrrl}",
        r"\toprule",
        r"Pool & $D$ & 95\% CI & Holm \\",
        r"\midrule",
    ])
    for pool_id, unit in named_groups:
        stats = unit["stats"]
        pooled_row = {"mean": stats["mean"], "ci95_low": stats["ci95"][0], "ci95_high": stats["ci95"][1]}
        lines.append(f"{pool_id} & {interval(pooled_row)} & {short_verdict(unit['holm_label'])} " + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare with archived outputs")
    args = parser.parse_args()
    rows, units, baseline = assemble()
    csv_output = io.StringIO(newline="")
    csv_writer = csv.DictWriter(csv_output, fieldnames=rows[0], lineterminator="\n")
    csv_writer.writeheader()
    csv_writer.writerows(rows)
    for path, contents in (
        (TEX_PATH, tex_inventory(rows, units, baseline)),
        (CSV_PATH, csv_output.getvalue()),
    ):
        if args.check:
            if path.read_text(encoding="utf-8") != contents:
                raise SystemExit(f"Stale family inventory: {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents, encoding="utf-8")


if __name__ == "__main__":
    main()
