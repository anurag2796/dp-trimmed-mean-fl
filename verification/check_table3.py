"""Independently check each Table 3 interval, critical value, MDE and p-value."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/capstone/2026-10-05-final/final_summary.json"
MACROS = ROOT / "paper/latex/macros_capstone.tex"
KEYS = {
    "BenefitNonprivAttacked": "benefit_nonprivate_attacked",
    "InteractAttacked": "interaction_attacked",
    "InteractClean": "interaction_clean",
    "DegradationQZeroZero": "degradation_Q00",
    "DegradationQOneZero": "degradation_Q10",
    "DegradationQZeroOne": "degradation_Q01",
    "DegradationQOneOne": "degradation_Q11",
}
TOLERANCE = 0.01


def parse_numeric(value):
    if value.startswith(r"\ensuremath"):
        base, exponent = re.search(r"\{([\d.]+) \\times 10\^\{(-?\d+)\}", value).groups()
        return float(base) * 10**int(exponent)
    return float(value)


def close(label, actual, published):
    error = float(np.max(np.abs(np.asarray(actual) - np.asarray(published))))
    if error > TOLERANCE:
        raise AssertionError(f"{label}: {actual} vs {published}, error {error:.6f}")


def holm(values):
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(np.asarray(values)[order] * np.arange(len(values), 0, -1)))
    return adjusted


def main():
    macros = {m[0]: m[1] for m in re.findall(r"^\\newcommand\{\\([A-Za-z]+)\}\{([^\n]*)\}$",
                                             MACROS.read_text(), flags=re.MULTILINE)}
    report = json.loads(SOURCE.read_text())
    records = report["configs"]["main_n80_eps1"]
    nominal_alpha = float(macros["CapAlphaNominal"])
    n = records["complete_seeds"]
    assert n == int(macros["CapSeedsCount"])
    tcrit = {m: t.ppf(1 - nominal_alpha / (2 * m), n - 1) for m in (1, 3, 7)}
    for name, m in (("CapBonfTCrit", 3), ("CapBonfTCritSeven", 7)):
        close(name, tcrit[m], float(macros[name]))
    print("Critical values (df=19)", {m: float(x) for m, x in tcrit.items()})
    primary = report["primary_comparison"]["result"]
    contrast_rows = [("CapPrimaryDiff", primary)] + [
        (f"CapSec{suffix}", records["contrasts"][key]) for suffix, key in KEYS.items()
    ]
    p_values = []
    for prefix, record in contrast_rows:
        means = np.asarray(record["per_rep"])
        assert len(means) == n
        mean = float(means.mean())
        sd = float(means.std(ddof=1))
        se = sd / np.sqrt(n)
        p = 2 * t.sf(abs(mean / se), n - 1)
        p_values.append(p)
        ci = np.asarray([mean - tcrit[1] * se, mean + tcrit[1] * se])
        close(prefix + "Mean", mean, float(macros[prefix + "Mean"]))
        close(prefix + "Sd", sd, float(macros[prefix + "Sd"]))
        close(prefix + "CI", ci, json.loads(macros[prefix + "CI"].replace("+", "")))
        print(f"{prefix} n={n} mean={mean:.6f} SD={sd:.6f} nominal CI={ci} nominal p={p:.8g}")

    close("CapPrimaryPVal", p_values[0], parse_numeric(macros["CapPrimaryPVal"]))
    _, r = contrast_rows[0]
    mde = (tcrit[1] + t.ppf(0.8, n - 1)) * r["sd"] / np.sqrt(n)
    close("CapPrimaryMDE", mde, float(macros["CapPrimaryMDE"]))
    print(f"Primary MDE (stated t approximation)={mde:.8f}")
    adjusted3 = holm(p_values[1:4])
    adjusted7 = holm(p_values[1:])
    for index, (prefix, record) in enumerate(contrast_rows[1:]):
        family = 3 if index < 3 else 7
        adjusted_p = adjusted3[index] if family == 3 else adjusted7[index]
        ci = np.asarray([record["mean"] - tcrit[family] * record["sd"] / np.sqrt(n),
                         record["mean"] + tcrit[family] * record["sd"] / np.sqrt(n)])
        close(prefix + "BonfCI", ci, json.loads(macros[prefix + "BonfCI"].replace("+", "")))
        close(prefix + "HolmPVal", adjusted_p, parse_numeric(macros[prefix + "HolmPVal"]))
        print(f"{prefix} m={family} adjusted CI={ci} Holm p={adjusted_p:.8g}")
    print(f"PASS: all Table 3 differences within {TOLERANCE:.2f} of printed values.")


if __name__ == "__main__":
    main()
