#!/usr/bin/env python3
"""Apply the pre-registered decision rules of studies C6-C12 to their records.

Specification: notes/capstone/2026-11-18-limits-studies-preregistration.md ("Outcome and decision rules");
C12: notes/capstone/2026-11-18-c12-noise-matched-preregistration.md.
Statistics reuse benchmarks/analyze_c4_price_map.py (paired Student-t, Holm, OLS with HC3) so C6-C11 are judged
exactly as C4/C5 were.

Usage:
    python3 benchmarks/analyze_limits_studies.py --study c6 --out /path/out.json
    python3 benchmarks/analyze_limits_studies.py --study all --out /path/out.json
    python3 benchmarks/analyze_limits_studies.py --gate      # reproduce published C4/C5 numbers first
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
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(HERE))

from analyze_c4_price_map import (  # noqa: E402
    CELLS,
    analyze_single_config,
    compute_t_stats,
    fit_ols_hc3,
    holm_adjust_pvalues,
    inspect_config_file,
    sha256_file,
)

RES = RESEARCH / "results" / "capstone"
CFG = HERE / "configs"

# study -> list of (results folder, config-name glob); Holm family size as registered (None = no adjustment)
STUDIES: Dict[str, Dict[str, Any]] = {
    "c6": {"parts": [("2026-11-18-c6-clip-sweep", "c6_*.json")], "family": 6},
    "c7": {"parts": [("2026-11-18-c7-attacker-count", "c7_*.json")], "family": 4},
    "c8": {"parts": [("2026-11-18-c8-noniid", "c8_*.json")], "family": 3},
    "c9": {"parts": [("2026-11-18-c9-fixed-volume", "c9_*.json")], "family": 12},
    "c10": {"parts": [("2026-11-18-c10-repeats", "c10_signflip_*.json"),
                      ("2026-11-18-c10-repeats-cifar", "c10_cifar_*.json")], "family": None},
    "c11": {"parts": [("2026-11-18-c11-rounds", "c11_*.json")], "family": 2},
    "c12": {"parts": [("2026-11-18-c12-noise-matched", "c12_*.json")], "family": None},
}
# C12 registered predictions (notes/capstone/2026-11-18-c12-noise-matched-preregistration.md)
C12_DIP, C12_TREND, C12_FAIL_BELOW = -3.05, -1.53, 60.0
FIXED_VOLUME_MANIFEST = RES / "2026-11-18-fixed-volume-features" / "manifest.json"


def label(ci: List[float]) -> str:
    if ci[0] > 0:
        return "trimming pays"
    if ci[1] < 0:
        return "trimming costs"
    return "unresolved"


def stats(values: List[float]) -> Dict[str, Any]:
    s = compute_t_stats(values)
    return {"mean": s["mean"], "sd": s["sd"], "ci95": s["ci95"], "p_val": s["p_val"], "n": len(values)}


def extras(data: Dict[str, Any], valid_reps: List[int]) -> Dict[str, Any]:
    """Quantities the C6-C11 registration adds to the C4 per-configuration analysis."""
    by = {}
    for r in data["records"]:
        att = r.get("attack") not in (None, "")
        by[(r["rep"], att, r["cell"])] = r

    def acc(rep: int, att: bool, cell: str) -> float:
        return 100.0 * float(by[(rep, att, cell)]["final_accuracy"])

    out: Dict[str, Any] = {
        # non-private benefit of trimming under attack (C6 key secondary; descriptive elsewhere)
        "nonprivate_benefit_attacked": stats([acc(r, True, "Q01") - acc(r, True, "Q00") for r in valid_reps]),
        # attack damage to every rule: clean minus attacked
        "attack_damage": {c: stats([acc(r, False, c) - acc(r, True, c) for r in valid_reps]) for c in CELLS},
    }
    meta = data["meta"]
    out["provenance"] = {k: meta.get(k) for k in (
        "harness", "harness_sha256", "config_sha256", "research_git_commit", "research_git_dirty",
        "git_commit", "git_dirty", "features", "features_sha256", "torch_version")}
    return out


def c12_verdict(ci: List[float]) -> str:
    """Registered four-way rule for the C12 primary outcome."""
    lo, hi = ci
    if hi < C12_TREND and lo <= C12_DIP:
        return "supports"
    if lo > C12_DIP and hi >= C12_TREND:
        return "refutes"
    if hi < C12_TREND and lo > C12_DIP:
        return "partial"
    return "inconclusive"


def c12_failures(data: Dict[str, Any], valid_reps: List[int]) -> Dict[str, Any]:
    """Attacked private runs below 60 %: trimmed (Q11) vs mean (Q10), exact two-sided McNemar on the seeds."""
    acc = {(r["rep"], r["cell"]): 100.0 * float(r["final_accuracy"])
           for r in data["records"] if r.get("attack") not in (None, "")}
    f10 = {rep for rep in valid_reps if acc[(rep, "Q10")] < C12_FAIL_BELOW}
    f11 = {rep for rep in valid_reps if acc[(rep, "Q11")] < C12_FAIL_BELOW}
    b, c = len(f11 - f10), len(f10 - f11)
    n = b + c
    p = 1.0 if n == 0 else min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2.0 ** n)
    return {"threshold_percent": C12_FAIL_BELOW, "trimmed_Q11": len(f11), "mean_Q10": len(f10),
            "only_trimmed": b, "only_mean": c, "mcnemar_exact_p": p}


def analyze_study(study: str) -> Dict[str, Any]:
    spec = STUDIES[study]
    configs: Dict[str, Any] = {}
    not_run: List[Dict[str, str]] = []
    harness_shas: Dict[str, set] = {}
    for folder, pattern in spec["parts"]:
        for cfg_path in sorted(CFG.glob(pattern)):
            name = cfg_path.stem
            rec_path = RES / folder / f"{name}.json"
            if not rec_path.exists():
                not_run.append({"config": name, "reason": "no record (not run)"})
                continue
            data, err = inspect_config_file(rec_path)
            if err is not None:
                not_run.append({"config": name, "reason": err})
                continue
            summary = analyze_single_config(data, name)
            valid = sorted({r["rep"] for r in data["records"]} - {f["rep"] for f in summary["failures"]})
            summary.update(extras(data, valid))
            summary["record_sha256"] = sha256_file(rec_path)
            summary["config_file_sha256"] = sha256_file(cfg_path)
            if summary["provenance"]["config_sha256"] not in (None, summary["config_file_sha256"]):
                summary["provenance_problem"] = "record's config_sha256 differs from the committed config file"
            harness_shas.setdefault(folder, set()).add(summary["provenance"]["harness_sha256"])
            configs[name] = summary

    family = spec["family"]
    if family is not None and configs:
        names = list(configs)
        holm_d = holm_adjust_pvalues([configs[n]["D"]["p_val"] for n in names], family_size=family)
        for n, hp in zip(names, holm_d):
            configs[n]["D"]["holm_p"] = hp
            configs[n]["D"]["holm_label"] = (
                ("trimming pays" if configs[n]["D"]["mean"] > 0 else "trimming costs") if hp < 0.05 else "unresolved")
        if study == "c6":
            holm_b = holm_adjust_pvalues(
                [configs[n]["nonprivate_benefit_attacked"]["p_val"] for n in names], family_size=family)
            for n, hp in zip(names, holm_b):
                b = configs[n]["nonprivate_benefit_attacked"]
                b["holm_p"] = hp
                b["holm_label"] = (("trimming helps" if b["mean"] > 0 else "trimming hurts") if hp < 0.05
                                   else "unresolved")
    else:
        for n in configs:  # C10: separate replications, nominal CI only
            configs[n]["D"]["holm_p"] = None
            configs[n]["D"]["holm_label"] = None

    out: Dict[str, Any] = {
        "study": study,
        "registration": "notes/capstone/2026-11-18-limits-studies-preregistration.md",
        "holm_family_size": family,
        "configs": configs,
        "not_run_or_incomplete": not_run,
        "harness_sha256_by_folder": {k: sorted(v, key=str) for k, v in harness_shas.items()},
        "harness_consistent": all(len(v) == 1 for v in harness_shas.values()),
    }
    if study == "c12":
        for n, c in configs.items():
            data, _ = inspect_config_file(RES / spec["parts"][0][0] / f"{n}.json")
            valid = sorted({r["rep"] for r in data["records"]} - {f["rep"] for f in c["failures"]})
            per = c["D"]["per_seed"]
            c["c12"] = {"verdict": c12_verdict(c["D"]["ci95"]), "dip_prediction": C12_DIP,
                        "trend_prediction": C12_TREND, "D_median": sorted(per)[len(per) // 2] if len(per) % 2
                        else (sorted(per)[len(per) // 2 - 1] + sorted(per)[len(per) // 2]) / 2,
                        "D_negative_seeds": sum(v < 0 for v in per), "failures": c12_failures(data, valid)}
    if study == "c9":
        points = [{"n": c["n"], "eps": c["eps"], "D": d} for c in configs.values() for d in c["D"]["per_seed"]]
        out["trend"] = fit_ols_hc3(points) if len(configs) == 12 else {
            "status": "not fitted", "reason": f"{len(configs)}/12 configurations complete"}
        manifest = json.loads(FIXED_VOLUME_MANIFEST.read_text())
        expected = {f"n{v['path'].split('_n')[-1].split('.')[0]}": v["sha256"] for v in manifest["files"].values()}
        checks = {}
        for n, c in configs.items():
            want = expected.get(f"n{c['n']}")
            checks[n] = {"recorded": c["provenance"]["features_sha256"], "manifest": want,
                         "match": c["provenance"]["features_sha256"] == want}
        out["features_check"] = checks
    return out


def gate() -> bool:
    """Reproduce published C4/C5 numbers from their records with the same code path."""
    macros = {}
    for f in (RESEARCH / "paper" / "latex").glob("macros*.tex"):
        for line in f.read_text().splitlines():
            if line.startswith("\\newcommand{\\"):
                k = line[len("\\newcommand{\\"):].split("}", 1)[0]
                macros[k] = line.split("}{", 1)[1].rstrip("}") if "}{" in line else None
    ok = True

    def one(folder: str, name: str) -> Dict[str, Any]:
        data, err = inspect_config_file(RES / folder / f"{name}.json")
        assert err is None, err
        return analyze_single_config(data, name)

    c4 = one("2026-11-16-c4-price-map", "c4_ipm_n80_eps1")
    c5 = one("2026-11-16-c5-attacks", "c5_alie_n80_eps1")
    rows = [("CFourDMeanNEightyEpsOne", f"{c4['D']['mean']:+.2f}"),
            ("CFourDCINEightyEpsOne", f"[{c4['D']['ci95'][0]:+.2f}, {c4['D']['ci95'][1]:+.2f}]"),
            ("CFiveAlieDMean", f"{c5['D']['mean']:+.2f}"),
            ("CFiveAlieDCI", f"[{c5['D']['ci95'][0]:+.2f}, {c5['D']['ci95'][1]:+.2f}]")]
    pts = []
    for p in sorted((RES / "2026-11-16-c4-price-map").glob("c4_ipm_n*_eps*.json")):
        c = one("2026-11-16-c4-price-map", p.stem)
        pts += [{"n": c["n"], "eps": c["eps"], "D": d} for d in c["D"]["per_seed"]]
    tr = fit_ols_hc3(pts)
    rows += [("CFourBOne", f"{tr['b1']:+.2f}"), ("CFourBTwo", f"{tr['b2']:+.2f}")]
    for k, mine in rows:
        pub = macros.get(k)
        norm = lambda s: (s or "").replace("$", "").replace("\\,", "").replace("{", "").replace("}", "").replace("+", "").replace("−", "-").replace("--", "-").strip()
        same = norm(pub).replace(" ", "") == norm(mine).replace(" ", "")
        ok &= same
        print(f"{k:<26} published={pub!s:<24} recomputed={mine:<20} {'OK' if same else 'DIFFERS'}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--study", choices=[*STUDIES, "all"])
    ap.add_argument("--out")
    ap.add_argument("--gate", action="store_true")
    a = ap.parse_args()
    if a.gate:
        sys.exit(0 if gate() else 1)
    if not a.study or not a.out:
        ap.error("--study and --out are required unless --gate")
    studies = list(STUDIES) if a.study == "all" else [a.study]
    result = {s: analyze_study(s) for s in studies}
    Path(a.out).write_text(json.dumps(result, indent=2, default=str))
    for s, r in result.items():
        print(f"\n== {s}  (Holm family {r['holm_family_size']}; harness consistent: {r['harness_consistent']})")
        for n, c in r["configs"].items():
            d = c["D"]
            hl = d.get("holm_label")
            print(f"  {n:<32} seeds={c['reps_found']:>2} fail={len(c['failures'])}  D={d['mean']:+6.2f} "
                  f"[{d['ci95'][0]:+6.2f}, {d['ci95'][1]:+6.2f}]  {d['nominal_label']:<15}"
                  f"{'' if hl is None else ' Holm: ' + hl}")
            if "c12" in c:
                k = c["c12"]
                f = k["failures"]
                print(f"    C12 verdict: {k['verdict']} (dip {k['dip_prediction']}, trend {k['trend_prediction']}); "
                      f"median D {k['D_median']:+.2f}, {k['D_negative_seeds']}/{len(d['per_seed'])} seeds < 0; "
                      f"attacked < {f['threshold_percent']:.0f}%: trimmed {f['trimmed_Q11']}, mean {f['mean_Q10']} "
                      f"(McNemar exact p = {f['mcnemar_exact_p']:.3g})")
        for m in r["not_run_or_incomplete"]:
            print(f"  {m['config']:<32} -- {m['reason']}")
        if "trend" in r:
            t = r["trend"]
            print("  trend:", {k: t.get(k) for k in ("status", "b1", "b2", "ci", "holm_p")} if "b1" in t else t)


if __name__ == "__main__":
    main()
