#!/usr/bin/env python3
"""Generate the paper's LaTeX macros and tables from research JSON records, and check the text.

This script traces each macro it emits to a named record key. The legacy
`--check-text` lint checks prose for off-macro numbers under the earlier drafting
convention. The audit revision also uses separately regenerated numeric tables and
explicitly sourced values, so macro verification and prose style lint run separately.

Records read (each path is printed in the provenance table this script writes):
- results/subsampled-dp/cifar10_probe_poisson_rev06_pass2.json      population study
- results/audits/gate_g3_poisson_audit_*.json                         canary audit (see AUDIT_CANDIDATES)
- results/audits/trimmed_sum_add_remove_witness_rev02.json          add/remove trimmed-mean witness
- results/audits/trimmed_mean_replace_one_audit_rev03.json          replace-one witness search
- results/audits/planted_defect_suite_*.json                          planted-defect suite (J3 b)
- results/practice/fedml_composition_check.json                      FedML defense composition check
- results/audits/generic_search_*.json                                generic defect-agnostic witness search
- results/atlas/trimmed_mean_bound_check.json                        Theorem 1 numerical check

Outputs: paper/latex/macros.tex, paper/latex/macros_provenance.json

Usage: python3 research/paper/generate_latex_macros.py [--check]
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from scipy.optimize import minimize_scalar

from privacy_accounting import classic_rdp_epsilon, gaussian_epsilon, improved_rdp_epsilon

RESEARCH_DIR = Path(__file__).resolve().parents[1]
LATEX_DIR = RESEARCH_DIR / "paper" / "latex"
OUTPUT_MACROS_FILE = LATEX_DIR / "macros.tex"
PROVENANCE_FILE = LATEX_DIR / "macros_provenance.json"
AUDITS = RESEARCH_DIR / "results" / "audits"

PASS2_JSON = RESEARCH_DIR / "results" / "subsampled-dp" / "cifar10_probe_poisson_rev06_pass2.json"
ADD_REMOVE_WITNESS_JSON = AUDITS / "trimmed_sum_add_remove_witness_rev02.json"
REPLACE_ONE_AUDIT_JSON = AUDITS / "trimmed_mean_replace_one_audit_rev03.json"
MOVING_CENTRE_JSON = AUDITS / "dp_adfedadam_counterexamples_rev01.json"

# Canary audit: the candidate recorded on a clean tree WITH negative controls takes priority; otherwise the
# candidate with negative controls is used and the paper says it came from a modified tree.
AUDIT_CANDIDATES_GLOB = "gate_g3_poisson_audit_*.json"
AUDIT_FALLBACK = AUDITS / "gate_g3_poisson_audit_rev43_dirty.json"

PLANTED_GLOB = "planted_defect_suite_*.json"

PRACTICE_DIR = RESEARCH_DIR / "results" / "practice"
ATLAS_DIR = RESEARCH_DIR / "results" / "atlas"

FEDML_CHECK_JSON = PRACTICE_DIR / "fedml_composition_check.json"
GENERIC_SEARCH_GLOB = "generic_search_*.json"
TRIM_BOUND_CHECK_JSON = ATLAS_DIR / "trimmed_mean_bound_check.json"

# Rule 18: the only numeric literals allowed in prose outside math. Each is definitional, not measured.
DEFINITIONAL_LITERALS = {
    "95": "confidence level of every interval in the paper",
    "0.01": "grid value: Poisson sampling rate q=0.01 evaluated in population study",
    "0.05": "grid value: Poisson sampling rate q=0.05 or learning rate in tuning grid",
    "0.5": "grid value: Dirichlet parameter alpha=0.5 or clipping radius tau=0.5",
    "16": "PLAN.md rule 16: checker must target shipped code or state re-implementation",
}


class Macros:
    """Collects macros with their provenance; refuses a macro without a source."""

    def __init__(self) -> None:
        self.lines: List[str] = []
        self.provenance: List[Dict[str, str]] = []

    def add(self, name: str, value: Any, source: str) -> None:
        if not source:
            raise AssertionError(f"\\{name} has no provenance")
        if value is None:
            raise AssertionError(f"\\{name} has value None ({source})")
        if not re.fullmatch(r"[A-Za-z]+", name):
            raise AssertionError(f"macro name must be letters only: {name}")
        self.lines.append(rf"\newcommand{{\{name}}}{{{value}}}")
        self.provenance.append({"macro": name, "value": str(value), "source": source})

    def block(self, name: str, body: List[str], source: str) -> None:
        self.lines.append(rf"\newcommand{{\{name}}}{{%")
        self.lines.extend(body)
        self.lines.append("}")
        self.provenance.append({"macro": name, "value": "<table>", "source": source})

    def comment(self, text: str) -> None:
        self.lines.append("")
        self.lines.append(f"% {text}")


def load(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Required record not found: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def rel(path: Path) -> str:
    return str(path.relative_to(RESEARCH_DIR))


# Double-blind review: our own repositories' commit identifiers must not appear in the paper (they are
# searchable). Record names drop their commit suffix; ARTIFACT.md maps each shown name to the full record.
ANONYMOUS = True


def anon_name(name: str) -> str:
    """Strip commit-hash segments (7-40 hex chars) from a record file name when ANONYMOUS."""
    return re.sub(r"_(?:[0-9a-f]{7,40}|rev[0-9]{2})(?=[_.])", "", name) if ANONYMOUS else name


def tex_path(path: Path) -> str:
    return r"\texttt{" + anon_name(path.name).replace("_", r"\_") + "}"


def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


# --------------------------------------------------------------------------------------------------
# Population study
# --------------------------------------------------------------------------------------------------

def population(m: Macros) -> None:
    d = load(PASS2_JSON)
    src = rel(PASS2_JSON)
    meta, tuning = d["meta"], d["tuning"]
    m.comment(f"Population study: {src}")

    m.add("PopMatrixNumSeeds", len(meta["eval_seeds"]), f"{src}:meta.eval_seeds (length)")
    params = re.search(r"(\d+) parameters", meta["model"])
    m.add("PopModelParams", fmt_int(int(params.group(1))), f"{src}:meta.model (parsed)")
    alpha = re.search(r"alpha=([0-9.]+)", meta["partition"])
    m.add("PopPartitionAlpha", alpha.group(1), f"{src}:meta.partition (parsed alpha)")

    ref = tuning["reference_cell"]
    m.add("TuningRefN", fmt_int(ref["num_clients"]), f"{src}:tuning.reference_cell.num_clients")
    m.add("TuningRefQ", ref["q"], f"{src}:tuning.reference_cell.q")
    m.add("TuningRefT", ref["rounds"], f"{src}:tuning.reference_cell.rounds")
    m.add("TuningRefEps", ref["epsilon"], f"{src}:tuning.reference_cell.epsilon")
    m.add("TuningLocalLr", tuning["selected"]["local_lr"], f"{src}:tuning.selected.local_lr")
    if not tuning["selected_on_grid_edge"]["local_lr"]:
        raise AssertionError("main.tex says local_lr is on its grid edge; the record says it is not")
    m.add("TuningLocalLrOnGridEdge", "yes", f"{src}:tuning.selected_on_grid_edge.local_lr")

    ceil = d["central_nonprivate_ceiling"]
    m.add("CeilingTestAcc", f"{ceil['test_accuracy'] * 100:.2f}\\%", f"{src}:central_nonprivate_ceiling.test_accuracy")
    cfg = ceil["config"]
    lr_raw = re.search(r"lr ([0-9.e-]+)", cfg).group(1)
    mant, _, exp = lr_raw.partition("e")
    lr = (f"10^{{{int(exp)}}}" if mant in ("1", "1.0") else f"{mant}\\times 10^{{{int(exp)}}}") if exp else lr_raw
    batch = re.search(r"batch (\d+)", cfg).group(1)
    epochs = re.search(r"(\d+) epochs", cfg).group(1)
    tuned = "not tuned" if "not tuned" in cfg else "tuned"
    m.add("CeilingConfig", f"Adam, learning rate ${lr}$, batch ${batch}$, ${epochs}$ epochs, {tuned}",
          f"{src}:central_nonprivate_ceiling.config (parsed)")

    cells: Dict[Tuple[int, float, int, Optional[float]], dict] = {}
    for c in d["matrix"]["cells"]:
        cells[(c["num_clients"], c["q"], c["rounds"], c["target_epsilon"])] = c

    def acc(n: int, q: float, t: int, eps: Optional[float]) -> float:
        return cells[(n, q, t, eps)]["test_accuracy"]["mean"] * 100.0

    def key(n, q, t, eps) -> str:
        return f"{src}:matrix.cells[N={n},q={q},T={t},eps={eps}].test_accuracy.mean"

    m.add("PopNTenKCleanAcc", f"{acc(10000, 0.05, 50, None):.2f}\\%", key(10000, 0.05, 50, None))
    m.add("PopNTenKEpsOneAcc", f"{acc(10000, 0.05, 50, 1.0):.2f}\\%", key(10000, 0.05, 50, 1.0))
    m.add("PopNTenKCleanAccTwoHundred", f"{acc(10000, 0.05, 200, None):.2f}\\%", key(10000, 0.05, 200, None))
    m.add("PopNTenKEpsOneAccTwoHundred", f"{acc(10000, 0.05, 200, 1.0):.2f}\\%", key(10000, 0.05, 200, 1.0))

    small_n, q_hi, q_lo = 1000, 0.05, 0.01
    m.add("PopSmallN", fmt_int(small_n), "definitional: the smallest population in the grid")
    m.add("PopQHigh", q_hi, "definitional: grid value")
    m.add("PopQLow", q_lo, "definitional: grid value")
    hi, lo, clean_lo = acc(small_n, q_hi, 50, 1.0), acc(small_n, q_lo, 50, 1.0), acc(small_n, q_lo, 50, None)
    m.add("PopSmallCohortQHighEpsOneAcc", f"{hi:.2f}\\%", key(small_n, q_hi, 50, 1.0))
    m.add("PopSmallCohortEpsOneAcc", f"{lo:.2f}\\%", key(small_n, q_lo, 50, 1.0))
    m.add("PopSmallCohortCleanAcc", f"{clean_lo:.2f}\\%", key(small_n, q_lo, 50, None))
    m.add("PopQDropEpsOne", f"{hi - lo:.2f}", f"computed: ({key(small_n, q_hi, 50, 1.0)}) - ({key(small_n, q_lo, 50, 1.0)})")
    m.add("PopSmallCohortEpsOneDropFifty", f"{clean_lo - lo:.2f}",
          f"computed: ({key(small_n, q_lo, 50, None)}) - ({key(small_n, q_lo, 50, 1.0)})")

    rows = [
        r"\begin{table*}[t]", r"\centering", r"\small",
        r"\caption{DP-FedAvg under Poisson sampling: test accuracy (\%, mean $\pm$ sd over "
        + str(len(meta["eval_seeds"]))
        + r" seeds) of a linear head on frozen ResNet-18 features of CIFAR-10, Dirichlet partition ($\alpha="
        + alpha.group(1) + r"$), $\delta=" + f"{meta['delta']:.0e}".replace("e-0", r"\times 10^{-") + r"}$. "
        + r"Hyperparameters tuned once at $\epsilon=" + str(ref["epsilon"]) + r"$ and reused. Centrally trained non-private head: "
        + f"{ceil['test_accuracy'] * 100:.2f}" + r"\% (" + cfg.replace("%", r"\%") + r").}",
        r"\label{tab:population_dp_matrix}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lllccccc}", r"\toprule",
        r"\textbf{$T$} & \textbf{$N$} & \textbf{$q$ ($qN$)} & \textbf{clipped, no noise} & $\epsilon=8$ & $\epsilon=4$ & $\epsilon=2$ & $\epsilon=1$ \\",
        r"\midrule",
    ]
    for t in (50, 200):
        for n in (1000, 5000, 10000):
            for q in (0.01, 0.05):
                cs = [cells[(n, q, t, e)]["test_accuracy"] for e in (None, 8.0, 4.0, 2.0, 1.0)]
                vals = " & ".join(f"{a['mean'] * 100:.2f} $\\pm$ {a['sd'] * 100:.2f}" for a in cs)
                rows.append(f"${t}$ & ${fmt_int(n)}$ & ${q}$ (${int(round(n * q))}$) & {vals} \\\\")
        if t == 50:
            rows.append(r"\midrule")
    rows += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    m.block("PopulationDPTable", rows, f"{src}:matrix.cells (every cell), meta, tuning.reference_cell, central_nonprivate_ceiling")


# --------------------------------------------------------------------------------------------------
# Canary audit
# --------------------------------------------------------------------------------------------------

def pick_audit_record() -> Tuple[Path, dict, bool]:
    candidates = sorted(AUDITS.glob(AUDIT_CANDIDATES_GLOB))
    clean = []
    for p in candidates:
        if "orthogonal" in p.name:
            continue
        d = load(p)
        if d.get("negative_controls") and d["meta"].get("git_dirty") is False:
            clean.append((p, d))
    if clean:
        # Latest clean record with controls.
        clean.sort(key=lambda x: x[1]["meta"].get("timestamp_utc", ""))
        p, d = clean[-1]
        return p, d, True
    return AUDIT_FALLBACK, load(AUDIT_FALLBACK), False


def audit(m: Macros) -> None:
    path, d, is_clean = pick_audit_record()
    src = rel(path)
    m.comment(f"Canary audit: {src} (clean tree: {is_clean})")
    cfg = d["meta"]["config"]
    m.add("AuditPopulation", fmt_int(cfg["num_clients"]), f"{src}:meta.config.num_clients")
    m.add("AuditExpectedCohort", int(cfg["expected_cohort"]), f"{src}:meta.config.expected_cohort")
    m.add("AuditRoundsCount", cfg["rounds"], f"{src}:meta.config.rounds")
    m.add("AuditNumCanaries", cfg["total_pooled_canaries"], f"{src}:meta.config.total_pooled_canaries")
    m.add("AuditNumUnseen", fmt_int(cfg["total_pooled_unseen"]), f"{src}:meta.config.total_pooled_unseen")
    m.add("AuditSeedsCount", len(cfg["seeds"]), f"{src}:meta.config.seeds (length)")
    provenance_note = "recorded on a clean tree" if is_clean else "recorded on a modified working tree"
    m.add("AuditRecordName", f"{tex_path(path)} ({provenance_note})",
          f"{src}:meta.git_commit, meta.git_dirty")

    exponent = int(round(math.log10(cfg["delta"])))
    delta_tex = rf"10^{{{exponent}}}" if cfg["delta"] == 10.0 ** exponent else f"{cfg['delta']:g}"
    nominal = None
    rows = [
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\caption{Canary audit on synthetic data, Poisson sampling ($N=" + fmt_int(cfg["num_clients"])
        + r"$, $q=" + str(cfg["q"]) + r"$, $T=" + str(cfg["rounds"]) + r"$, $\delta=" + delta_tex
        + r"$; " + str(cfg["total_pooled_canaries"])
        + r" canaries pooled over " + str(len(cfg["seeds"])) + r" seeds). A defect counts as detected when the "
        + r"lower end of the 95\% interval exceeds the nominal $\epsilon$. Record: " + tex_path(path) + r".}",
        r"\label{tab:isotropic_canary_audit}",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{lrrrrc}", r"\toprule",
        r"\textbf{Run} & $z$ & $\epsilon_{\mathrm{acc}}$ & $\hat\epsilon$ & 95\% CI & \textbf{Verdict} \\", r"\midrule",
    ]
    for r in d["regimes"]:
        if r["target_epsilon"] is None:
            continue
        pa = r["pooled_audit"]
        lo, hi = pa["empirical_epsilon_ci95"]
        consistent = lo <= r["accounted_epsilon"]
        verdict = "consistent" if consistent else r"\textbf{exceeds}"
        rows.append(f"calibrated & {r['noise_multiplier']:.3f} & {r['accounted_epsilon']:.2f} & "
                    f"{pa['empirical_epsilon']:.2f} & [{lo:.2f}, {hi:.2f}] & {verdict} \\\\")
    rows.append(r"\midrule")
    for nc in d["negative_controls"]:
        nominal = nc.get("nominal_epsilon", nc.get("target_epsilon", 4.0))
        lo, hi = nc["empirical_epsilon_ci95"]
        verdict = r"\textbf{detected}" if lo > nominal else "missed"
        rows.append(f"noise $\\div {int(nc['noise_divisor'])}$ (nominal $\\epsilon={nominal:g}$) & "
                    f"{nc['applied_noise_multiplier']:.3f} & {nc['accountant_epsilon_of_applied_noise']:.1f} & "
                    f"{nc['empirical_epsilon']:.2f} & [{lo:.2f}, {hi:.2f}] & {verdict} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    m.block("IsotropicCanaryAuditTable", rows, f"{src}:regimes[*], negative_controls[*] (verdicts computed)")


# --------------------------------------------------------------------------------------------------
# Atlas witnesses
# --------------------------------------------------------------------------------------------------

def atlas(m: Macros) -> None:
    w = load(ADD_REMOVE_WITNESS_JSON)
    src = rel(ADD_REMOVE_WITNESS_JSON)
    if w["meta"]["repo_dirty"]:
        raise AssertionError(f"{src} was recorded on a modified tree")
    m.comment(f"Atlas witnesses: {src}, {rel(REPLACE_ONE_AUDIT_JSON)}")
    m.add("AddRemoveMixedOwnerBreach", f"{w['summary']['mixed_owner_breach_ratio']:.4f}",
          f"{src}:summary.mixed_owner_breach_ratio")
    m.add("AddRemoveZeroVectorBreach", f"{w['summary']['zero_vector_breach_ratio']:.4f}",
          f"{src}:summary.zero_vector_breach_ratio")
    a = load(REPLACE_ONE_AUDIT_JSON)
    asrc = rel(REPLACE_ONE_AUDIT_JSON)
    m.add("TrimRepOneCases", a["summary"]["total_cases_evaluated"], f"{asrc}:summary.total_cases_evaluated")
    m.add("TrimRepOneMaxBreach", f"{a['summary']['max_breach_factor']:.4f}", f"{asrc}:summary.max_breach_factor")

    mc = load(MOVING_CENTRE_JSON)
    mc_src = rel(MOVING_CENTRE_JSON)
    if mc["meta"].get("git_dirty"):
        raise AssertionError(f"{mc_src} was recorded on a modified tree")
    mc_check = mc["checks"]["v1_anchor_sensitivity"]
    m.add("MovingCentreRounds", mc_check["rounds"], f"{mc_src}:checks.v1_anchor_sensitivity.rounds")
    m.add("MovingCentreCohort", mc_check["n"], f"{mc_src}:checks.v1_anchor_sensitivity.n")
    m.add("MovingCentreTau", mc_check["tau"], f"{mc_src}:checks.v1_anchor_sensitivity.tau")
    m.add("MovingCentreMaxRatio", f"{mc_check['max_ratio_unbounded']:.2f}",
          f"{mc_src}:checks.v1_anchor_sensitivity.max_ratio_unbounded")
    m.add("MovingCentreMaxRatioDetailed", f"{mc_check['max_ratio_unbounded']:.4f}",
          f"{mc_src}:checks.v1_anchor_sensitivity.max_ratio_unbounded")
    m.add("MovingCentreMaxRatioClipped", f"{mc_check['max_ratio_S_clipped']:.2f}",
          f"{mc_src}:checks.v1_anchor_sensitivity.max_ratio_S_clipped")
    m.add("MovingCentreMaxRatioClippedDetailed", f"{mc_check['max_ratio_S_clipped']:.4f}",
          f"{mc_src}:checks.v1_anchor_sensitivity.max_ratio_S_clipped")


# --------------------------------------------------------------------------------------------------
# Planted-defect suite (J3 b)
# --------------------------------------------------------------------------------------------------

def planted(m: Macros, loader: Callable[[], Tuple[Path, dict, Path, dict]]) -> None:
    p_on, on, p_off, off = loader()
    s_on, s_off = rel(p_on), rel(p_off)
    m.comment(f"Planted-defect suite: {s_on} (structured on), {s_off} (structured off)")
    defects_on = {k: v for k, v in on["results"].items() if v["kind"] == "defect"}
    defects_off = {k: v for k, v in off["results"].items() if v["kind"] == "defect"}
    sound_on = {k: v for k, v in on["results"].items() if v["kind"] == "sound"}
    if set(defects_on) != set(defects_off):
        raise AssertionError("the two planted-defect runs cover different defects")
    m.add("PlantedTotalDefects", len(defects_on), f"{s_on}:results[kind=defect] (count)")
    m.add("PlantedStructuredFound", sum(v["detected"] for v in defects_on.values()), f"{s_on}:results[kind=defect].detected (sum)")
    m.add("PlantedRandomFound", sum(v["detected"] for v in defects_off.values()), f"{s_off}:results[kind=defect].detected (sum)")
    m.add("PlantedSoundTotal", len(sound_on), f"{s_on}:results[kind=sound] (count)")
    m.add("PlantedSoundFalseAlarms", sum(v["detected"] for v in sound_on.values()), f"{s_on}:results[kind=sound].detected (sum)")

    def cell(v: dict) -> str:
        if not v["detected"]:
            return "not found"
        return f"{v['breach_factor']:.2f}$\\times$ ({v['witness_kind']})"

    rows = [
        r"\begin{table*}[t]", r"\centering", r"\small",
        r"\caption{Planted-defect suite. Each cell gives the largest breach factor found and the kind of witness that "
        r"found it; ``structured'' means a construction written for the case, and the random mode reuses the "
        r"harness's per-defect setup, so it is not a generic search. Records: " + tex_path(p_on) + r" and "
        + tex_path(p_off) + r".}",
        r"\label{tab:planted}",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{p{3.0cm}p{5.1cm}lll}", r"\toprule",
        r"\textbf{Case} & \textbf{Target} & \textbf{Structured} & \textbf{Guided random} & \textbf{Generic} \\", r"\midrule",
    ]
    p_generic, generic = pick_generic_search_record()
    for k in sorted(on["results"], key=lambda x: (on["results"][x]["kind"], x)):
        v_on, v_off = on["results"][k], off["results"].get(k)
        label = v_on.get("label", k).replace("_", r"\_")
        kind = "" if v_on["kind"] == "defect" else " (sound)"
        off_cell = cell(v_off) if v_off else "not run"
        # Anonymity: drop the package prefix so the table does not name the project.
        target = v_on["target"].removeprefix("fedlearn.").removeprefix("server.")
        generic_result = generic["overall_results"][k]
        generic_cell = f"{generic_result['breach_factor']:.2f}$\\times$" if generic_result["detected"] else "not found"
        rows.append(f"{label}{kind} & \\path{{{target}}} & {cell(v_on)} & {off_cell} & {generic_cell} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    m.block("PlantedDefectTable", rows, f"{s_on}:results[*], {s_off}:results[*], {rel(p_generic)}:overall_results[*]")


def default_planted_loader() -> Tuple[Path, dict, Path, dict]:
    on, off = None, None
    for p in sorted(AUDITS.glob(PLANTED_GLOB)):
        d = load(p)
        flag = d["meta"].get("structured")
        if flag is True:
            on = (p, d)
        elif flag is False:
            off = (p, d)
    if not on or not off:
        raise FileNotFoundError("planted-defect suite records (structured on and off) not found")
    return on[0], on[1], off[0], off[1]


# --------------------------------------------------------------------------------------------------
# FedML defense composition check
# --------------------------------------------------------------------------------------------------

def fedml(m: Macros) -> None:
    d = load(FEDML_CHECK_JSON)
    src = rel(FEDML_CHECK_JSON)
    m.comment(f"FedML defense composition check: {src}")
    params = d["parameters"]
    acct = d["accountant_evaluation"]
    acct_params = acct["parameters"]
    acct_sens = acct["sensitivities"]
    acct_scales = acct["noise_scales"]
    acct_res = acct["accountant_results"]
    verdict = d["verdict"]

    # Witness search configuration (C=2, d=10, N=20, beta=0.2)
    m.add("FedMLClientsN", params["num_clients"], f"{src}:parameters.num_clients")
    m.add("FedMLDim", params["dim"], f"{src}:parameters.dim")
    m.add("FedMLClipNorm", f"{params['clip_norm']:.1f}", f"{src}:parameters.clip_norm")
    m.add("FedMLTrimBeta", f"{params['beta']:.1f}", f"{src}:parameters.beta")
    m.add("FedMLTrimK", params["k_trimmed"], f"{src}:parameters.k_trimmed")
    m.add("FedMLKeptClients", params["kept_clients"], f"{src}:parameters.kept_clients")
    m.add("FedMLWitnessNominalSens", f"{params['claimed_nominal_sensitivity']:.2f}", f"{src}:parameters.claimed_nominal_sensitivity")
    m.add("FedMLWitnessNominalSensDetailed", f"{params['claimed_nominal_sensitivity']:.4f}", f"{src}:parameters.claimed_nominal_sensitivity")
    m.add("FedMLWitnessTrueSens", f"{params['true_reference_sensitivity']:.2f}", f"{src}:parameters.true_reference_sensitivity")
    m.add("FedMLWitnessTrueSensDetailed", f"{params['true_reference_sensitivity']:.4f}", f"{src}:parameters.true_reference_sensitivity")
    m.add("FedMLNominalSens", f"{params['claimed_nominal_sensitivity']:.2f}", f"{src}:parameters.claimed_nominal_sensitivity")
    m.add("FedMLNominalSensDetailed", f"{params['claimed_nominal_sensitivity']:.4f}", f"{src}:parameters.claimed_nominal_sensitivity")
    m.add("FedMLTrueSens", f"{params['true_reference_sensitivity']:.2f}", f"{src}:parameters.true_reference_sensitivity")
    m.add("FedMLTrueSensDetailed", f"{params['true_reference_sensitivity']:.4f}", f"{src}:parameters.true_reference_sensitivity")
    m.add("FedMLBreachFactor", f"{verdict['sensitivity_breach_factor']:.2f}", f"{src}:verdict.sensitivity_breach_factor")
    m.add("FedMLBreachFactorDetailed", f"{verdict['sensitivity_breach_factor']:.4f}", f"{src}:verdict.sensitivity_breach_factor")

    # Accountant evaluation configuration (C=1, N=20, beta=0.2, target_eps=0.5, delta=1e-4)
    m.add("FedMLAcctClipNorm", f"{acct_params['clip_norm']:.1f}", f"{src}:accountant_evaluation.parameters.clip_norm")
    m.add("FedMLAcctDelta", f"{acct_params['delta']:.0e}".replace("e-0", r"\times 10^{-") + "}", f"{src}:accountant_evaluation.parameters.delta")
    m.add("FedMLAcctRounds", 1, f"{src}:accountant_evaluation (steps=1 evaluated)")
    m.add("FedMLAcctNominalSens", f"{acct_sens['fedml_assumed_nominal']:.2f}", f"{src}:accountant_evaluation.sensitivities.fedml_assumed_nominal")
    m.add("FedMLAcctTrueSens", f"{acct_sens['true_defense_sensitivity']:.2f}", f"{src}:accountant_evaluation.sensitivities.true_defense_sensitivity")
    m.add("FedMLAcctNoiseScale", f"{acct_scales['sigma_fedml_parameter_space']:.2f}", f"{src}:accountant_evaluation.noise_scales.sigma_fedml_parameter_space")
    m.add("FedMLAcctNominalMultiplier", f"{acct_scales['normalized_multiplier_assumed']:.2f}", f"{src}:accountant_evaluation.noise_scales.normalized_multiplier_assumed")
    m.add("FedMLAcctEffectiveMultiplier", f"{acct_scales['effective_multiplier_actual']:.2f}", f"{src}:accountant_evaluation.noise_scales.effective_multiplier_actual")
    m.add("FedMLAccountantTargetEps", f"{acct_params['target_epsilon']:.1f}", f"{src}:accountant_evaluation.parameters.target_epsilon")
    m.add("FedMLAccountantReportedEps", f"{acct_res['reported_epsilon']:.2f}", f"{src}:accountant_evaluation.accountant_results.reported_epsilon")
    m.add("FedMLAccountantReportedEpsDetailed", f"{acct_res['reported_epsilon']:.4f}", f"{src}:accountant_evaluation.accountant_results.reported_epsilon")
    m.add("FedMLAccountantTrueEps", f"{acct_res['true_epsilon']:.2f}", f"{src}:accountant_evaluation.accountant_results.true_epsilon")
    m.add("FedMLAccountantTrueEpsDetailed", f"{acct_res['true_epsilon']:.4f}", f"{src}:accountant_evaluation.accountant_results.true_epsilon")
    m.add("FedMLAccountantUnderstatement", f"{acct_res['epsilon_understatement_factor']:.2f}", f"{src}:accountant_evaluation.accountant_results.epsilon_understatement_factor")
    m.add("FedMLAccountantUnderstatementDetailed", f"{acct_res['epsilon_understatement_factor']:.4f}", f"{src}:accountant_evaluation.accountant_results.epsilon_understatement_factor")

    z_nom = float(acct_scales["normalized_multiplier_assumed"])
    z_eff = float(acct_scales["effective_multiplier_actual"])
    delta = float(acct_params["delta"])
    computed = src + ":accountant_evaluation.noise_scales and parameters.delta; paper/privacy_accounting.py"

    def improve(z):
        return minimize_scalar(
            lambda order: improved_rdp_epsilon(z, 1, delta, (order,)),
            bounds=(1.01, 128),
            method="bounded",
        ).fun

    nominal, trimmed = improve(z_nom), improve(z_eff)
    m.add("FedMLImprovedNominalEps", f"{nominal:.4f}", computed)
    m.add("FedMLImprovedTrimEps", f"{trimmed:.4f}", computed)
    m.add("FedMLImprovedUnderstatement", f"{trimmed/nominal:.4f}", computed)
    m.add("FedMLClassicNominalEps", f"{classic_rdp_epsilon(z_nom, 1, delta):.4f}", computed)
    m.add("FedMLClassicTrimEps", f"{classic_rdp_epsilon(z_eff, 1, delta):.4f}", computed)
    m.add("FedMLGaussianNominalEps", f"{gaussian_epsilon(z_nom, 1, delta):.4f}", computed)
    m.add("FedMLGaussianTrimEps", f"{gaussian_epsilon(z_eff, 1, delta):.4f}", computed)


# --------------------------------------------------------------------------------------------------
# Generic defect-agnostic witness search
# --------------------------------------------------------------------------------------------------

def pick_generic_search_record() -> Tuple[Path, dict]:
    candidates = sorted(AUDITS.glob(GENERIC_SEARCH_GLOB))
    if not candidates:
        raise FileNotFoundError(f"No {GENERIC_SEARCH_GLOB} found in results/audits/")
    for p in candidates:
        if "rev05" in p.name:
            return p, load(p)
    p = candidates[-1]
    return p, load(p)


def generic_search(m: Macros) -> None:
    path, d = pick_generic_search_record()
    src = rel(path)
    m.comment(f"Generic defect-agnostic witness search: {src}")
    meta = d["meta"]
    summary = d["summary"]

    m.add("GenericSearchTotalDefects", summary["total_defects"], f"{src}:summary.total_defects")
    m.add("GenericSearchDetectedCount", summary["defects_detected_overall"], f"{src}:summary.defects_detected_overall")
    m.add("GenericSearchSoundTotal", summary["total_sound"], f"{src}:summary.total_sound")
    m.add("GenericSearchFalseAlarms", summary["sound_false_alarms_overall"], f"{src}:summary.sound_false_alarms_overall")
    m.add("GenericSearchNumSeeds", len(meta["seeds"]), f"{src}:meta.seeds (length)")
    seeds = meta["seeds"]
    if len(seeds) == 1:
        seeds_str = str(seeds[0])
    elif len(seeds) == 2:
        seeds_str = f"{seeds[0]} and {seeds[1]}"
    else:
        seeds_str = ", ".join(str(s) for s in seeds[:-1]) + f", and {seeds[-1]}"
    m.add("GenericSearchSeeds", seeds_str, f"{src}:meta.seeds")
    m.add("GenericSearchTrialsPerTarget", meta["total_trials_per_target_per_seed"], f"{src}:meta.total_trials_per_target_per_seed")
    m.add("GenericSearchFamiliesCount", len(meta["families"]), f"{src}:meta.families (length)")


# --------------------------------------------------------------------------------------------------
# Theorem 1 numerical check
# --------------------------------------------------------------------------------------------------

def theorem_check(m: Macros) -> None:
    d = load(TRIM_BOUND_CHECK_JSON)
    src = rel(TRIM_BOUND_CHECK_JSON)
    m.comment(f"Theorem 1 numerical check: {src}")
    summary = d["summary"]
    tightness = summary["witness_tightness"]

    m.add("TrimBoundCases", fmt_int(summary["total_cases_evaluated"]), f"{src}:summary.total_cases_evaluated")
    m.add("TrimBoundMaxRatio", f"{summary['max_ratio_overall']:.4f}", f"{src}:summary.max_ratio_overall")
    m.add("TrimBoundMaxRatioSixDec", f"{summary['max_ratio_overall']:.6f}", f"{src}:summary.max_ratio_overall")
    m.add("TrimBoundWitnessEvaluations", fmt_int(tightness["total_witness_evaluations"]), f"{src}:summary.witness_tightness.total_witness_evaluations")
    m.add("TrimBoundWitnessAttainment", fmt_int(tightness["attains_one_exact_or_within_1e6"]), f"{src}:summary.witness_tightness.attains_one_exact_or_within_1e6")
    m.add("TrimBoundWitnessAttainmentFraction", f"{tightness['fraction_attaining_one'] * 100:.0f}\\%", f"{src}:summary.witness_tightness.fraction_attaining_one")


# --------------------------------------------------------------------------------------------------
# Rule 18 check
# --------------------------------------------------------------------------------------------------

_MATH_DECIMAL = re.compile(r"(?<![A-Za-z0-9.])(\d+\.\d+)")

_COMMAND_STRIP = re.compile(
    r"\\(begin|end|cite|ref|label|input|include|bibliography|bibliographystyle|texttt|url|path|nolinkurl|"
    r"documentclass|usepackage|settopmatter|acmConference|newcommand|renewcommand|renewenvironment|newenvironment|"
    r"newtheorem|theoremstyle|srclines|srcline|setlength|CapWrapSecondaryTable)\*?(\[[^\]]*\])?(\{(?:[^{}]*|\{[^{}]*\})*\})*"
)

_MACRO_STRIP = re.compile(r"\\[A-Za-z]+")

_PROSE_NUMBER = re.compile(r"(?<![A-Za-z0-9.])(?<![A-Za-z]-)(\d[\d,]*(?:\.\d+)?)")


def numeric_literals(tex: str) -> List[Tuple[int, str, str]]:
    """Return (line, literal, context) for each numeric literal that is not definitional."""
    out = []
    offset = 0
    if r"\begin{document}" in tex:
        head, body = tex.split(r"\begin{document}", 1)
        offset = head.count("\n")
        tex = body

    tex_clean = re.sub(r"(?<!\\)%.*", "", tex)

    # Flag any non-definitional decimal with a decimal point inside inline or display math
    for m in re.finditer(r"((?<!\\)\$.*?(?<!\\)\$|\\\(.*?\\\))", tex_clean, re.S):
        content = m.group(1)
        line = tex_clean[:m.start()].count("\n") + 1 + offset
        for d in _MATH_DECIMAL.finditer(content):
            val = d.group(1)
            if val not in DEFINITIONAL_LITERALS:
                out.append((line, val, "inline math: " + content.strip()[:60]))

    for m in re.finditer(r"(\\\[.*?\\\]|\\begin\{(equation|align|gather|multline)\*?\}.*?\\end\{\2\*?\})", tex_clean, re.S):
        content = m.group(1)
        line = tex_clean[:m.start()].count("\n") + 1 + offset
        for d in _MATH_DECIMAL.finditer(content):
            val = d.group(1)
            if val not in DEFINITIONAL_LITERALS:
                out.append((line, val, "display math: " + content.strip()[:60]))

    # Strip math environments
    stripped = re.sub(r"\\begin\{(equation|align|gather|multline)\*?\}.*?\\end\{\1\*?\}", " ", tex_clean, flags=re.S)
    stripped = re.sub(r"\\\[.*?\\\]", " ", stripped, flags=re.S)
    stripped = re.sub(r"\\\(.*?\\\)", " ", stripped, flags=re.S)
    stripped = re.sub(r"(?<!\\)\$.*?(?<!\\)\$", " ", stripped, flags=re.S)

    # Strip LaTeX commands and macros
    stripped = _COMMAND_STRIP.sub(" ", stripped)
    stripped = _MACRO_STRIP.sub(" ", stripped)

    for i, line in enumerate(stripped.splitlines(), 1):
        for mt in _PROSE_NUMBER.finditer(line):
            lit = mt.group(1).rstrip(".,")
            if not lit or lit in DEFINITIONAL_LITERALS:
                continue
            out.append((i + offset, lit, line.strip()[:100]))
    return out


def _selftest_literals() -> None:
    """Validate numeric_literals with positive and negative snippets. Runs on every invocation."""
    positives = [
        ("E-snippet-1", r"The adversary produces a 5x breach in sensitivity."),
        ("E-snippet-2", r"We observed a 25x breach ratio across the cohort."),
        ("E-snippet-3", r"The resulting drop was $18.20$ percentage points."),
        ("E-snippet-4", r"We evaluated a 5-seed cohort across clients."),
        ("E-snippet-5", r"The per-round communication cost is 50MB per client."),
        ("ordinal-1st", r"In the 1st round, clipping is applied."),
        ("range-dash", r"The breach ratio was 12x--18.4x across rounds."),
        ("percent-prose", r"The centrally trained model reached 83.5\% accuracy."),
        ("plain-number", r"We evaluate over 25 rounds of training."),
        ("prose-decimal", r"The observed degradation was 2.40 points."),
        ("display-math-text", r"\[ \text{The baseline accuracy is 78.87 points.} \]"),
    ]

    negatives = [
        ("cifar-10", r"We evaluated on the CIFAR-10 dataset."),
        ("resnet-18", r"Feature extraction used a frozen ResNet-18 backbone."),
        ("imagenet-1k", r"Pretraining on ImageNet-1k provided representations."),
        ("l2-free", r"The platform enforces an L2-free guarantee on updates."),
        ("confidence-95", r"We report two-sided 95\% confidence intervals."),
        ("grid-q-001", r"The sampling rate was fixed to $q=0.01$ throughout."),
        ("grid-q-005", r"Hyperparameters were tuned at $q=0.05$ on the grid."),
        ("grid-tau-05", r"We set the clipping threshold to $\tau=0.5$ in evaluation."),
        ("theorem-ref", r"Under replace-one adjacency, Theorem~\ref{thm:trim} holds."),
        ("rule-16", r"We confirmed compliance with Rule~16 of the protocol."),
        ("citation", r"Differential privacy was analyzed by \cite{abadi2016deep}."),
        ("macro", r"The primary contrast is \CapPrimaryDiffMean{} points."),
    ]

    failures = []
    for name, snippet in positives:
        res = numeric_literals(snippet)
        if not res:
            failures.append(f"Positive test {name!r} failed to flag literal in: {snippet!r}")
    for name, snippet in negatives:
        res = numeric_literals(snippet)
        if res:
            failures.append(f"Negative test {name!r} falsely flagged literals {res} in: {snippet!r}")

    if failures:
        msg = "\n".join(failures)
        raise AssertionError(f"_selftest_literals failed with {len(failures)} error(s):\n{msg}")


def check_text() -> int:
    files = [LATEX_DIR / "main.tex"] + sorted((LATEX_DIR / "sections").glob("*.tex"))
    bad = 0
    for f in files:
        if not f.exists():
            continue
        for line, lit, ctx in numeric_literals(f.read_text(encoding="utf-8")):
            print(f"[LITERAL] {f.relative_to(RESEARCH_DIR)}:{line}: {lit!r} in: {ctx}")
            bad += 1
    print(f"[{'FAIL' if bad else 'OK'}] rule 18 literal check: {bad} literal(s) outside math in {len(files)} file(s)")
    return 1 if bad else 0


def build(planted_loader: Callable = default_planted_loader) -> Macros:
    _selftest_literals()
    m = Macros()
    m.lines += [
        "% Auto-generated by research/paper/generate_latex_macros.py. DO NOT EDIT.",
        "% Every value below is traced in macros_provenance.json.",
    ]
    population(m)
    audit(m)
    atlas(m)
    planted(m, planted_loader)
    fedml(m)
    generic_search(m)
    theorem_check(m)
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="verify macros against files on disk without writing")
    ap.add_argument("--check-text", action="store_true", help="apply the legacy prose-literal lint")
    args = ap.parse_args()
    if args.check_text:
        _selftest_literals()
        return check_text()
    _selftest_literals()
    print("[OK] _selftest_literals passed (11 positive, 12 negative snippets)")
    m = build()
    generated_macros = "\n".join(m.lines) + "\n"
    generated_prov = json.dumps(m.provenance, indent=2) + "\n"

    if args.check:
        print("[CHECK MODE] Verifying macros.tex and macros_provenance.json against disk...")
        if not OUTPUT_MACROS_FILE.exists():
            print(f"[FAIL] Macros file does not exist on disk: {OUTPUT_MACROS_FILE}")
            return 1

        disk_macros = OUTPUT_MACROS_FILE.read_text(encoding="utf-8")
        disk_defs = [ln for ln in disk_macros.splitlines() if not ln.lstrip().startswith('%')]
        gen_defs = [ln for ln in generated_macros.splitlines() if not ln.lstrip().startswith('%')]
        if disk_defs != gen_defs:
            print(f"[FAIL] Macros file on disk differs from generated macros: {OUTPUT_MACROS_FILE}")
            diff = list(difflib.unified_diff(
                disk_macros.splitlines(keepends=True),
                generated_macros.splitlines(keepends=True),
                fromfile=str(OUTPUT_MACROS_FILE),
                tofile="generated",
            ))
            print("".join(diff[:50]))
            return 1

        if PROVENANCE_FILE.exists():
            disk_prov = PROVENANCE_FILE.read_text(encoding="utf-8")
            if disk_prov != generated_prov:
                print(f"[FAIL] Provenance file on disk differs from generated provenance: {PROVENANCE_FILE}")
                diff = list(difflib.unified_diff(
                    disk_prov.splitlines(keepends=True),
                    generated_prov.splitlines(keepends=True),
                    fromfile=str(PROVENANCE_FILE),
                    tofile="generated",
                ))
                print("".join(diff[:50]))
                return 1

        print(f"[OK] --check passed: {OUTPUT_MACROS_FILE.relative_to(RESEARCH_DIR)} is current and matches.")
        return 0

    OUTPUT_MACROS_FILE.write_text(generated_macros, encoding="utf-8")
    PROVENANCE_FILE.write_text(generated_prov, encoding="utf-8")
    print(f"[OK] wrote {OUTPUT_MACROS_FILE.relative_to(RESEARCH_DIR)} ({len(m.provenance)} macros) "
          f"and {PROVENANCE_FILE.relative_to(RESEARCH_DIR)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
