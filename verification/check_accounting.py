"""Recompute Gaussian and Poisson bounds at the exact recorded noise scales."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from functools import cache
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import gammaln, logsumexp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
from privacy_accounting import (  # noqa: E402
    classic_rdp_epsilon, gaussian_epsilon, improved_rdp_epsilon,
    poisson_epsilon, read_record_calibration,
)

CAPSTONE = ROOT / "results/capstone"
PRIMARY = CAPSTONE / "2026-10-05-final/main_n80_eps1.json"
C4 = CAPSTONE / "2026-11-16-c4-price-map"
C11 = CAPSTONE / "2026-11-18-c11-rounds"
C12 = CAPSTONE / "2026-11-18-c12-noise-matched/c12_fixedvol_ipm_n320_eps0p5.json"
C22 = CAPSTONE / "2026-11-21-c22-partial-participation"
POP = ROOT / "results/subsampled-dp/cifar10_probe_poisson_rev05_cohort_curve.json"
CANARY = ROOT / "results/audits/gate_g3_poisson_audit_rev04.json"
FEDML = ROOT / "results/practice/fedml_composition_check.json"


@cache
def integer_rdp(z, rounds, delta, q):
    """Sampled-Gaussian bound over integer orders 2 through 128, improved conversion."""
    def epsilon_at_order(alpha):
        i = np.arange(alpha + 1)
        log_binomial = gammaln(alpha + 1) - gammaln(i + 1) - gammaln(alpha - i + 1)
        log_a = logsumexp(log_binomial + i * math.log(q) + (alpha - i) * math.log1p(-q)
                          + (i * i - i) / (2 * z * z))
        conversion = (math.log(1 / delta) + (alpha - 1) * math.log1p(-1 / alpha)
                      - math.log(alpha)) / (alpha - 1)
        return rounds * log_a / (alpha - 1) + conversion

    if q == 1:
        return gaussian_epsilon(z, rounds, delta)
    return min(epsilon_at_order(order) for order in range(2, 129))


def assessed_record(path):
    z, rounds, delta, q, target = read_record_calibration(path)
    if q == 1:
        return target, z, rounds, delta, q, gaussian_epsilon(z, rounds, delta), "Gaussian PLD (analytic)"
    return target, z, rounds, delta, q, poisson_epsilon(z, rounds, delta, q), "Poisson PLD (upward lattice 1e-4)"


def round_upper(value, places):
    scale = 10 ** places
    return math.ceil(value * scale) / scale


def paper_scales():
    core = [assessed_record(C12)]
    for target in (1, 2, 4, 8):
        configs = [assessed_record(C4 / f"c4_ipm_n{n}_eps{target}.json") for n in (80, 160, 320)]
        assert len(set(configs)) == 1, configs
        core.append(configs[0])
    primary = assessed_record(PRIMARY)
    assert primary == core[1], (primary, core[1])
    longer = [assessed_record(C11 / f"c11_ipm_T{t}_n80_eps1.json") for t in (16, 32)]
    sampled = [assessed_record(C22 / f"c22_pgd_frac0.2_n320_q{q}_eps1.json") for q in (0.25, 0.5)]
    assert all(round(row[5], 4) == round(primary[5], 4) for row in longer)
    return core, longer, sampled


def phase_records():
    """Selected records for all evaluated historical suites and both C22 rates."""
    prefixes = (
        "2026-10-05-final", "2026-11-16-signflip", "2026-11-16-cifar",
        "2026-11-16-c4-price-map", "2026-11-16-c5-attacks", "2026-11-17-alie-neurips-z",
        "2026-11-18-c", "2026-11-19-c1", "2026-11-20-c1", "2026-11-21-c21",
    )
    for directory in sorted(CAPSTONE.iterdir()):
        if not directory.is_dir() or not directory.name.startswith(prefixes):
            continue
        for path in sorted(directory.glob("*.json")):
            data = json.loads(path.read_text())
            meta = data.get("meta", {})
            if not {"rounds", "delta", "sampling_rate_q"} <= meta.keys():
                continue
            if meta["sampling_rate_q"] != 1:
                raise ValueError(f"unexpected sampled configuration: {path}")
            groups = {(r["noise_multiplier"], r.get("target_epsilon", meta.get("target_epsilon")))
                      for r in data.get("records", []) if r.get("noise_applied", False)}
            for z, target in sorted(groups):
                yield (target, z, meta["rounds"], meta["delta"], 1.0,
                       gaussian_epsilon(z, meta["rounds"], meta["delta"]), "Gaussian PLD (analytic)", path)


def table_rows():
    yield from phase_records()
    for q in (0.25, 0.5):
        path = C22 / f"c22_pgd_frac0.2_n320_q{q}_eps1.json"
        yield (*assessed_record(path), path)
    pop = json.loads(POP.read_text())
    delta = pop["meta"]["delta"]
    for row in pop["matrix"]["cells"]:
        z, rounds, q = row["noise_multiplier"], row["rounds"], row["q"]
        if z != 0:
            yield (row["target_epsilon"], z, rounds, delta, q,
                   integer_rdp(z, rounds, delta, q), "Integer-order RDP (improved conversion)", POP)
    audit = json.loads(CANARY.read_text())
    cfg = audit["meta"]["config"]
    for row in audit["regimes"] + audit["negative_controls"]:
        z = row.get("noise_multiplier", row.get("applied_noise_multiplier"))
        if z != 0:
            target = row.get("target_epsilon", row.get("claimed_epsilon"))
            yield (target, z, cfg["rounds"], cfg["delta"], cfg["q"],
                   integer_rdp(z, cfg["rounds"], cfg["delta"], cfg["q"]),
                   "Integer-order RDP (improved conversion)", CANARY)


def verify_benchmarks(core, longer, sampled):
    z_classic = brentq(lambda z: classic_rdp_epsilon(z, 8, 1e-5) - 1, 1, 100)
    z_exact = brentq(lambda z: gaussian_epsilon(z, 8, 1e-5) - 1, 1, 100)
    assert round(z_classic, 2) == 13.86
    assert round(z_exact, 4) == 10.5518
    assert round(core[1][5], 4) == 0.7415
    print(f"Gaussian calibration T=8, delta=1e-5: z classic (continuous orders)={z_classic:.9f}; "
          f"z classic (recorded)={core[1][1]:.9f}; z exact to epsilon 1={z_exact:.9f}; "
          f"epsilon at recorded z={core[1][5]:.9f}")
    for target, z, rounds, delta, q, epsilon, method in core + longer + sampled:
        print(f"target={target:g} z={z:.10f} T={rounds} delta={delta:g} q={q:g} "
              f"epsilon={epsilon:.8f} ({method})")
        if q < 1:
            finer = poisson_epsilon(z, rounds, delta, q, step=5e-5)
            assert 0 <= epsilon - finer <= rounds * 1e-4
            print(f"  finer Poisson PLD upper bound (lattice 5e-5)={finer:.8f}")

    fedml = json.loads(FEDML.read_text())["accountant_evaluation"]
    for field, expected_classic, expected_improved in (
        ("normalized_multiplier_assumed", 0.5007, 0.3651),
        ("effective_multiplier_actual", 0.8418, 0.6435),
    ):
        z = fedml["noise_scales"][field]
        delta = fedml["parameters"]["delta"]
        classic = classic_rdp_epsilon(z, 1, delta)
        improved = minimize_scalar(
            lambda order: improved_rdp_epsilon(z, 1, delta, (order,)),
            bounds=(1.001, 80), method="bounded"
        ).fun
        assert round(classic, 4) == expected_classic
        assert round(improved, 4) == expected_improved
        print(f"FedML {field}: z={z:.10f}; classic={classic:.8f}; improved={improved:.8f}; "
              f"analytic Gaussian={gaussian_epsilon(z, 1, delta):.8f}")


def write_macros(path, core, sampled):
    _, z, rounds, delta, *_ = core[1]
    matched_z = brentq(lambda multiplier: gaussian_epsilon(multiplier, rounds, delta) - 1, 1, z)
    content = (
        "% Gaussian and PLD budgets from verification/check_accounting.py\n"
        r"\newcommand{\AuditGaussianBudgetList}{" + ",".join(f"{r[5]:.2f}" for r in core) + "}\n"
        r"\newcommand{\AuditGaussianPrimaryEpsilon}{" + f"{core[1][5]:.4f}" + "}\n"
        r"\newcommand{\CalibrationClassicZ}{" + f"{z:.4f}" + "}\n"
        r"\newcommand{\CalibrationGaussianZ}{" + f"{matched_z:.4f}" + "}\n"
        r"\newcommand{\AuditPoissonCxxiiQuarter}{" + f"{round_upper(sampled[0][5], 3):.3f}" + "}\n"
        r"\newcommand{\AuditPoissonCxxiiHalf}{" + f"{round_upper(sampled[1][5], 3):.3f}" + "}\n"
    )
    path.write_text(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--macros", type=Path)
    args = parser.parse_args()
    core, longer, sampled = paper_scales()
    verify_benchmarks(core, longer, sampled)
    if args.macros:
        write_macros(args.macros, core, sampled)
    if args.csv:
        rows = {(*row[:-1], str(row[-1].relative_to(ROOT))) for row in table_rows()}
        with args.csv.open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("target", "z", "T", "delta", "q", "epsilon", "accountant", "record"))
            writer.writerows(sorted(rows, key=lambda row: (row[-1], row[:5])))
        print(f"Recorded {len(rows)} distinct source/calibration tuples in {args.csv}")


if __name__ == "__main__":
    main()
