#!/usr/bin/env python3
"""Generate LaTeX macros and tables for the exploratory-evidence appendix.

Owns:
  - research/paper/latex/macros_exploratory.tex

Reads ONLY:
  - results/capstone/2026-10-06-m2-summary.json (summary of 2026-10-06-m2_attack_suite and 2026-10-06-m2_local_vs_central_dp)
  - results/capstone/2026-10-23-a22-encoders/encoder-gate-v1/summary.json
  - results/capstone/2026-10-23-a22-encoders/encoder-dp-r2-v1/summary.json
  - results/capstone/2026-10-23-a23-distributed-dp/distributed-dp-r0-v1/summary.json
"""

import argparse
import difflib
import json
import sys
from pathlib import Path

RESEARCH_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = RESEARCH_DIR / "results" / "capstone"
LATEX_DIR = RESEARCH_DIR / "paper" / "latex"

M2_SUMMARY = RESULTS_DIR / "2026-10-06-m2-summary.json"
A22_GATE_SUMMARY = RESULTS_DIR / "2026-10-23-a22-encoders" / "encoder-gate-v1" / "summary.json"
A22_DP_SUMMARY = RESULTS_DIR / "2026-10-23-a22-encoders" / "encoder-dp-r2-v1" / "summary.json"
A23_DIST_SUMMARY = RESULTS_DIR / "2026-10-23-a23-distributed-dp" / "distributed-dp-r0-v1" / "summary.json"


def format_point(val: float, mult: float = 1.0, precision: int = 1) -> str:
    scaled = val * mult
    return f"{scaled:.{precision}f}"


def format_interval(interval, mult: float = 1.0, precision: int = 1) -> str:
    lo = interval[0] * mult
    hi = interval[1] * mult
    sign_lo = "+" if lo > 0 else ""
    sign_hi = "+" if hi > 0 else ""
    return f"[{sign_lo}{lo:.{precision}f}, {sign_hi}{hi:.{precision}f}]"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="Verify generated macros against file on disk without writing")
    args = parser.parse_args()

    macros = []
    def add_macro(name: str, value: str, args: int = 0):
        # Ensure macro name has only letters [a-zA-Z]
        assert name.isalpha(), f"Macro name '{name}' must contain only ASCII letters!"
        if args > 0:
            macros.append(f"\\newcommand{{\\{name}}}[{args}]{{{value}}}")
        else:
            macros.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    # General helper definitional macros
    add_macro("ExpNoiseMultZero", "0.0")
    add_macro("ExpTargetEpsOne", "1")
    add_macro("ExpTargetEpsTwo", "2")
    add_macro("ExpTargetEpsFour", "4")
    add_macro("ExpTargetEpsEight", "8")
    add_macro("ExpTargetEpsSixteen", "16")
    add_macro("ExpTargetEpsThirtyTwo", "32")
    add_macro("ExpBitsTwelve", "12")
    add_macro("ExpBitsFourteen", "14")
    add_macro("ExpBitsSixteen", "16")
    add_macro("ExpBitsTwenty", "20")
    add_macro("ExpDistTableSubhead", r"\multicolumn{5}{l}{\textit{#1}}", args=1)

    # ---------------------------------------------------------
    # Study 1: M2 Attack Suite (No DP)
    # ---------------------------------------------------------
    with open(M2_SUMMARY, "r", encoding="utf-8") as f:
        m2_data = json.load(f)

    att_suite = m2_data["attack_suite"]
    rules = ["mean", "trimmed_mean", "median", "krum", "multi_krum", "bulyan", "centered_clip"]
    rule_macro_map = {
        "mean": "Mean",
        "trimmed_mean": "TrimmedMean",
        "median": "Median",
        "krum": "Krum",
        "multi_krum": "MultiKrum",
        "bulyan": "Bulyan",
        "centered_clip": "CenteredClip",
    }
    attacks = [
        ("none", "Clean"),
        ("sign_flip_scale", "SignFlip"),
        ("ipm", "IPM"),
        ("alie", "ALIE"),
        ("label_flip", "LabelFlip"),
        ("free_rider", "FreeRider"),
    ]

    add_macro("ExpAttSuiteSeeds", "10")
    add_macro("ExpAttSuiteClients", "80")
    add_macro("ExpAttSuiteRounds", "8")
    add_macro("ExpAttSuiteClipC", "0.4")
    add_macro("ExpAttSuiteByzFrac", "20\\%")
    add_macro("ExpAttSuiteSignFlipScale", "-10")
    add_macro("ExpAttSuiteIpmScale", "4")
    add_macro("ExpAttSuiteAlieZ", "20")

    for atk_key, atk_name in attacks:
        for r_key in rules:
            cell = att_suite["cells"][f"{atk_key}|{r_key}"]
            acc_mean = cell["accuracy"]["mean"] * 100
            acc_sd = cell["accuracy"]["sd"] * 100
            r_name = rule_macro_map[r_key]
            add_macro(f"ExpAttSuite{atk_name}{r_name}Mean", f"{acc_mean:.1f}")
            add_macro(f"ExpAttSuite{atk_name}{r_name}Sd", f"{acc_sd:.1f}")

    mean_clean = att_suite["cells"]["none|mean"]["accuracy"]["mean"] * 100
    krum_clean = att_suite["cells"]["none|krum"]["accuracy"]["mean"] * 100
    median_clean = att_suite["cells"]["none|median"]["accuracy"]["mean"] * 100
    median_ipm = att_suite["cells"]["ipm|median"]["accuracy"]["mean"] * 100
    add_macro("ExpAttSuiteKrumCleanPenalty", f"{(mean_clean - krum_clean):.1f}")
    add_macro("ExpAttSuiteMedianClean", f"{median_clean:.1f}")
    add_macro("ExpAttSuiteMedianIpm", f"{median_ipm:.1f}")

    # Maximum accuracy cost observed across attacks for clipped mean or trimmed mean
    costs = []
    for atk_key, _ in attacks[1:]:
        c_m = (att_suite["cells"]["none|mean"]["accuracy"]["mean"] - att_suite["cells"][f"{atk_key}|mean"]["accuracy"]["mean"]) * 100
        c_t = (att_suite["cells"]["none|trimmed_mean"]["accuracy"]["mean"] - att_suite["cells"][f"{atk_key}|trimmed_mean"]["accuracy"]["mean"]) * 100
        costs.extend([c_m, c_t])
    add_macro("ExpAttSuiteMaxCostPoints", f"{max(costs):.1f}")

    # ---------------------------------------------------------
    # Study 2: M2 Local vs Central DP
    # ---------------------------------------------------------
    lvc = m2_data["local_vs_central_dp"]
    epsilons = [
        (1, "One"),
        (2, "Two"),
        (4, "Four"),
        (8, "Eight"),
        (16, "Sixteen"),
        (32, "ThirtyTwo"),
    ]
    add_macro("ExpLvcSeeds", "10")
    add_macro("ExpLvcClients", "80")
    add_macro("ExpLvcRounds", "8")
    add_macro("ExpLvcClipC", "0.4")
    add_macro("ExpLvcIpmScale", "4")
    add_macro("ExpLvcByzFrac", "20\\%")

    for eps_val, eps_word in epsilons:
        for mode in ["central", "local"]:
            m_label = "Central" if mode == "central" else "Local"
            for r_key in ["mean", "trimmed_mean"]:
                r_name = "Mean" if r_key == "mean" else "Trimmed"
                for atk_key in ["none", "ipm"]:
                    atk_name = "Clean" if atk_key == "none" else "IPM"
                    cell_key = f"{mode}|{eps_val}|{r_key}|{atk_key}"
                    cell = lvc["cells"][cell_key]
                    acc_mean = cell["accuracy"]["mean"] * 100
                    acc_sd = cell["accuracy"]["sd"] * 100
                    macro_base = f"ExpLvcEps{eps_word}{m_label}{r_name}{atk_name}"
                    add_macro(f"{macro_base}Mean", f"{acc_mean:.1f}")
                    add_macro(f"{macro_base}Sd", f"{acc_sd:.1f}")

    # ---------------------------------------------------------
    # Study 3: Stronger Encoders (A22)
    # ---------------------------------------------------------
    with open(A22_GATE_SUMMARY, "r", encoding="utf-8") as f:
        a22_gate = json.load(f)

    with open(A22_DP_SUMMARY, "r", encoding="utf-8") as f:
        a22_dp = json.load(f)

    add_macro("ExpEncGateBootstraps", "2,000")
    add_macro("ExpEncDpSeeds", "5")
    add_macro("ExpEncTrainImages", "68,650")
    add_macro("ExpEncSelectImages", "9,075")

    rep_word_map = {
        "R0": "RZero",
        "R1": "ROne",
        "R2": "RTwo",
        "R3": "RThree",
    }
    for rep in ["R0", "R1", "R2", "R3"]:
        res = a22_gate["results"][rep]
        rep_w = rep_word_map[rep]
        add_macro(f"ExpEncGateAuroc{rep_w}", f"{res['auroc']:.4f}")
        add_macro(f"ExpEncGateCi{rep_w}", format_interval(res["interval95"], precision=4))
        add_macro(f"ExpEncGateWidth{rep_w}", str(res["width"]))
        if "deltaVsR0" in res:
            sign = "+" if res["deltaVsR0"] >= 0 else ""
            add_macro(f"ExpEncGateDeltaVsRZero{rep_w}", f"{sign}{res['deltaVsR0']:.4f}")
            add_macro(f"ExpEncGateDeltaCi{rep_w}", format_interval(res["deltaInterval95"], precision=4))

    # A17 baseline clean AUROC for R0 (from A22 note / summary)
    add_macro("ExpEncDpAurocRZeroClean", "0.8073")
    add_macro("ExpEncDpAurocCiRZeroClean", "[+0.7865, +0.8261]")

    for cond, key in [("Clean", "clean"), ("EpsEight", "eps8"), ("EpsFour", "eps4"), ("EpsOne", "eps1")]:
        c_auroc = a22_dp["contrasts"][f"auroc|R2|{key}"]
        c_delta = a22_dp["contrasts"][f"minusR0|R2|{key}"]
        add_macro(f"ExpEncDpAurocRTwo{cond}", f"{c_auroc['point']:.4f}")
        add_macro(f"ExpEncDpAurocCiRTwo{cond}", format_interval(c_auroc["interval95"], precision=4))
        sign = "+" if c_delta["point"] >= 0 else ""
        add_macro(f"ExpEncDpDeltaVsRZero{cond}", f"{sign}{c_delta['point']:.4f}")
        add_macro(f"ExpEncDpDeltaCi{cond}", format_interval(c_delta["interval95"], precision=4))

    # ---------------------------------------------------------
    # Study 4: Distributed DP (A23)
    # ---------------------------------------------------------
    with open(A23_DIST_SUMMARY, "r", encoding="utf-8") as f:
        a23_dist = json.load(f)

    add_macro("ExpDistDpSeeds", "5")
    add_macro("ExpDistDpClients", "80")
    add_macro("ExpDistDpRounds", "20")
    add_macro("ExpDistDpSecAggColluders", "40")
    add_macro("ExpDistDpSecAggSurvivors", "64")
    add_macro("ExpDistDpAtkFourCount", "4")
    add_macro("ExpDistDpAtkSixteenCount", "16")

    # Utility contrasts
    col_word_map = {
        "rdp": "Rdp",
        "b20": "BTwenty",
        "b16": "BSixteen",
        "b14": "BFourteen",
        "b12": "BTwelve",
    }
    for eps_val, eps_word in [(8, "Eight"), (4, "Four"), (1, "One")]:
        for col in ["rdp", "b20", "b16", "b14", "b12"]:
            key = f"auroc|{col}|eps{eps_val}"
            c_label = col_word_map[col]
            if key in a23_dist["contrasts"]:
                c = a23_dist["contrasts"][key]
                add_macro(f"ExpDistDpEps{eps_word}{c_label}Auroc", f"{c['point']:.4f}")
                add_macro(f"ExpDistDpEps{eps_word}{c_label}Ci", format_interval(c["interval95"], precision=4))

        diff_key = f"distMinusRdp|b16|eps{eps_val}"
        if diff_key in a23_dist["contrasts"]:
            c_diff = a23_dist["contrasts"][diff_key]
            sign = "+" if c_diff["point"] >= 0 else ""
            add_macro(f"ExpDistDpEps{eps_word}Diff", f"{sign}{c_diff['point']:.4f}")
            add_macro(f"ExpDistDpEps{eps_word}DiffCi", format_interval(c_diff["interval95"], precision=4))

    # Attack contrasts at eps 4
    for n_atk, label in [(4, "Four"), (16, "Sixteen")]:
        c_rdp = a23_dist["contrasts"][f"auroc|rdp|eps4|signflip{n_atk}"]
        c_b16 = a23_dist["contrasts"][f"auroc|b16|eps4|signflip{n_atk}"]
        c_dmg_rdp = a23_dist["contrasts"][f"attackDamage|rdp|signflip{n_atk}"]
        c_dmg_b16 = a23_dist["contrasts"][f"attackDamage|b16|signflip{n_atk}"]
        c_dmg_diff = a23_dist["contrasts"][f"damageDistMinusRdp|signflip{n_atk}"]

        add_macro(f"ExpDistDpAtk{label}RdpAuroc", f"{c_rdp['point']:.4f}")
        add_macro(f"ExpDistDpAtk{label}RdpCi", format_interval(c_rdp["interval95"], precision=4))
        add_macro(f"ExpDistDpAtk{label}BSixteenAuroc", f"{c_b16['point']:.4f}")
        add_macro(f"ExpDistDpAtk{label}BSixteenCi", format_interval(c_b16["interval95"], precision=4))

        add_macro(f"ExpDistDpAtk{label}DmgRdp", f"{c_dmg_rdp['point']:.4f}")
        add_macro(f"ExpDistDpAtk{label}DmgRdpCi", format_interval(c_dmg_rdp["interval95"], precision=4))
        add_macro(f"ExpDistDpAtk{label}DmgBSixteen", f"{c_dmg_b16['point']:.4f}")
        add_macro(f"ExpDistDpAtk{label}DmgBSixteenCi", format_interval(c_dmg_b16["interval95"], precision=4))
        sign = "+" if c_dmg_diff["point"] >= 0 else ""
        add_macro(f"ExpDistDpAtk{label}DmgDiff", f"{sign}{c_dmg_diff['point']:.4f}")
        add_macro(f"ExpDistDpAtk{label}DmgDiffCi", format_interval(c_dmg_diff["interval95"], precision=4))

    out_file = LATEX_DIR / "macros_exploratory.tex"
    header = (
        "% Auto-generated by research/paper/generate_exploratory_macros.py.\n"
        "% DO NOT EDIT DIRECTLY. Re-generate by running: python3 paper/generate_exploratory_macros.py\n\n"
    )
    generated_content = header + "\n".join(macros) + "\n"

    if args.check:
        print(f"[CHECK MODE] Verifying {out_file.name} against disk...")
        if not out_file.exists():
            print(f"[FAIL] Macros file does not exist on disk: {out_file}")
            return 1
        disk_content = out_file.read_text(encoding="utf-8")
        if disk_content != generated_content:
            print(f"[FAIL] Macros file on disk differs from generated macros: {out_file}")
            diff = list(difflib.unified_diff(
                disk_content.splitlines(keepends=True),
                generated_content.splitlines(keepends=True),
                fromfile=str(out_file),
                tofile="generated",
            ))
            print("".join(diff[:50]))
            return 1
        try:
            rel_file = out_file.relative_to(RESEARCH_DIR)
        except ValueError:
            rel_file = out_file
        print(f"[OK] --check passed: {rel_file} is current and matches.")
        return 0

    LATEX_DIR.mkdir(parents=True, exist_ok=True)
    out_file.write_text(generated_content, encoding="utf-8")
    try:
        rel_file = out_file.relative_to(RESEARCH_DIR)
    except ValueError:
        rel_file = out_file
    print(f"[OK] wrote {rel_file} ({len(macros)} macros)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
