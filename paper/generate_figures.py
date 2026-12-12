#!/usr/bin/env python3
"""Generate the four paper figures from research JSON records.

Style requirements:
- Matplotlib, vector PDF
- Single-column width: 3.33 in
- Light only
- CVD-safe categorical colours in fixed order:
  #2E5A87 (blue), #D1495B (red/coral), #EDAE49 (yellow/amber), #66A182 (green), #8D6A9F (purple)
- No titles inside the plot (captions carry them)
- No numbers typed in; read ONLY from named JSON records or analytic formulas.

Figures:
- fig_capstone.pdf: per-cell accuracy (Q00, Q10, Q01, Q11; clean vs attacked) for main_n80_eps1 with 95% CIs
  Record: results/capstone/2026-10-05-final/main_n80_eps1.json
- fig_atlas.pdf: sensitivity vs N for mean (2C/N), trimmed mean (2C/(N-2k), beta=0.2), median (2C odd/lower, C interpolated even)
  Record: analytic curves from the sensitivity formulas
- fig_moving.pdf: measured anchor gap by round vs the per-round bound
  Record: results/audits/dp_adfedadam_counterexamples_rev01.json
- fig_planted.pdf: breach factor per defect, structured vs random mode
  Record: results/audits/planted_defect_suite_rev04_{structured,random}.json
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# CVD-safe categorical colours in fixed order
COLORS = ["#2E5A87", "#D1495B", "#EDAE49", "#66A182", "#8D6A9F"]

BASE_DIR = Path(__file__).resolve().parent.parent
FIGURES_DIR = BASE_DIR / "paper" / "latex" / "figures"


def setup_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.titlesize": 8,
        "text.usetex": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "grid.color": "#CCCCCC",
        "grid.linewidth": 0.5,
    })


def parse_naive_pdf_date(data: bytes) -> datetime | None:
    m = re.search(rb'/CreationDate \(D:(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})[^\)]*\)', data)
    if not m:
        return None
    y, mo, d, h, mi, s = m.groups()
    return datetime(int(y), int(mo), int(d), int(h), int(mi), int(s))


def save_fig(fig: plt.Figure, out_path: Path) -> Path:
    metadata = {}
    if out_path.exists():
        dt = parse_naive_pdf_date(out_path.read_bytes())
        if dt is not None:
            metadata["CreationDate"] = dt
    if metadata:
        fig.savefig(out_path, metadata=metadata)
    else:
        fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_fig_capstone(output_dir: Path = FIGURES_DIR) -> Path:
    """F1 capstone: per-cell accuracy (Q00, Q10, Q01, Q11; clean vs attacked) with 95% CIs for IPM and Sign-Flip."""
    ipm_path = BASE_DIR / "results" / "capstone" / "2026-10-05-final" / "main_n80_eps1.json"
    sf_path = BASE_DIR / "results" / "capstone" / "2026-11-16-signflip" / "signflip_main_n80_eps1.json"

    ipm_raw = json.loads(ipm_path.read_text(encoding="utf-8"))
    sf_raw = json.loads(sf_path.read_text(encoding="utf-8"))

    cells = ["Q00", "Q10", "Q01", "Q11"]
    # Student-t critical value for df = 19 (20 seeds) at 95% two-sided is 2.093
    t_crit = 2.093

    def get_stats(records):
        c_means, c_errs, a_means, a_errs = [], [], [], []
        for c in cells:
            acc_c = [100.0 * r["final_accuracy"] for r in records if r["cell"] == c and r["attack"] is None]
            mean_c = sum(acc_c) / len(acc_c)
            sd_c = math.sqrt(sum((x - mean_c) ** 2 for x in acc_c) / (len(acc_c) - 1))
            hw_c = t_crit * sd_c / math.sqrt(len(acc_c))
            c_means.append(mean_c)
            c_errs.append(hw_c)

            acc_a = [100.0 * r["final_accuracy"] for r in records if r["cell"] == c and r["attack"] is not None]
            mean_a = sum(acc_a) / len(acc_a)
            sd_a = math.sqrt(sum((x - mean_a) ** 2 for x in acc_a) / (len(acc_a) - 1))
            hw_a = t_crit * sd_a / math.sqrt(len(acc_a))
            a_means.append(mean_a)
            a_errs.append(hw_a)
        return c_means, c_errs, a_means, a_errs

    ipm_c_means, ipm_c_errs, ipm_a_means, ipm_a_errs = get_stats(ipm_raw["records"])
    sf_c_means, sf_c_errs, sf_a_means, sf_a_errs = get_stats(sf_raw["records"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.33, 2.2), sharey=True, dpi=300)
    x = np.arange(len(cells))

    # Left panel: IPM
    ax1.errorbar(x - 0.12, ipm_c_means, yerr=ipm_c_errs, fmt="o", ms=3.5, capsize=2.0, lw=1.0,
                 label="Clean", color=COLORS[0])
    ax1.errorbar(x + 0.12, ipm_a_means, yerr=ipm_a_errs, fmt="s", ms=3.5, capsize=2.0, lw=1.0,
                 label="Attacked", color=COLORS[1])
    ax1.set_xticks(x)
    ax1.set_xticklabels([r"$Q_{00}$", r"$Q_{10}$", r"$Q_{01}$", r"$Q_{11}$"])
    ax1.set_xlim(-0.5, len(cells) - 0.5)
    ax1.set_ylabel("Test accuracy (%)")
    ax1.set_xlabel("(a) IPM")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)

    # Right panel: Sign-Flip
    ax2.errorbar(x - 0.12, sf_c_means, yerr=sf_c_errs, fmt="o", ms=3.5, capsize=2.0, lw=1.0,
                 label="Clean", color=COLORS[0])
    ax2.errorbar(x + 0.12, sf_a_means, yerr=sf_a_errs, fmt="s", ms=3.5, capsize=2.0, lw=1.0,
                 label="Attacked", color=COLORS[1])
    ax2.set_xticks(x)
    ax2.set_xticklabels([r"$Q_{00}$", r"$Q_{10}$", r"$Q_{01}$", r"$Q_{11}$"])
    ax2.set_xlim(-0.5, len(cells) - 0.5)
    ax2.set_xlabel("(b) Sign-Flip")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)

    # Shared y-limits with headroom for legend
    lo = min(min(ipm_a_means), min(sf_a_means), min(ipm_c_means), min(sf_c_means)) - 5.0
    hi = max(max(ipm_a_means), max(sf_a_means), max(ipm_c_means), max(sf_c_means)) + 7.5
    ax1.set_ylim(lo, hi)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.99))

    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out_path = output_dir / "fig_capstone.pdf"
    return save_fig(fig, out_path)


def generate_fig_atlas(output_dir: Path = FIGURES_DIR) -> Path:
    """F2 atlas: sensitivity vs N for mean, trimmed mean (beta=0.2), and median."""
    fig, ax = plt.subplots(figsize=(3.33, 2.3), dpi=300)
    C = 1.0
    N = np.arange(10, 101)

    # Analytic curve: Mean (2C / N)
    s_mean = 2 * C / N

    # Analytic curve: Trimmed mean (2C / (N - 2k)), beta = 0.2, k = floor(beta * N)
    k = np.floor(0.2 * N)
    s_trim = 2 * C / (N - 2 * k)

    # Analytic curves: Coordinate median (2C odd/lower, C interpolated even)
    s_med_odd = np.full_like(N, 2 * C, dtype=float)
    s_med_even = np.full_like(N, C, dtype=float)

    ax.plot(N, s_mean, label=r"Mean", color=COLORS[0], lw=1.5)
    ax.plot(N, s_trim, label=r"Trimmed ($\beta=0.2$)", color=COLORS[1], lw=1.5)
    ax.plot(N, s_med_odd, label=r"Median (odd/lower)", color=COLORS[2], lw=1.5, linestyle="--")
    ax.plot(N, s_med_even, label=r"Median (even, interpolated)", color=COLORS[2], lw=1.5, linestyle=":")

    ax.set_xlabel("Cohort size $N$")
    ax.set_ylabel(r"$\ell_2$ sensitivity ($C=1$)")
    ax.grid(axis="both", linestyle=":", alpha=0.6)
    fig.subplots_adjust(left=0.21, right=0.98, bottom=0.40, top=0.94)
    fig.legend(loc="lower center", bbox_to_anchor=(0.54, 0.02), ncol=2, fontsize=6.5, frameon=False)
    out_path = output_dir / "fig_atlas.pdf"
    return save_fig(fig, out_path)


def generate_fig_moving_centre(output_dir: Path = FIGURES_DIR) -> Path:
    """F3 moving centre: measured anchor gap by round vs the per-round bound."""
    record_path = BASE_DIR / "results" / "audits" / "dp_adfedadam_counterexamples_rev01.json"
    d = json.loads(record_path.read_text(encoding="utf-8"))
    chk = d["checks"]["v1_anchor_sensitivity"]
    rounds = np.arange(1, chk["rounds"] + 1)
    unbounded = chk["anchor_gap_by_round_unbounded_deltas"]
    s_clipped = chk["anchor_gap_by_round_S_clipped_rotating"]
    fixed = chk["fixed_centre_gap_by_round"]
    nominal = chk["claimed_per_round_sensitivity"]

    fig, ax = plt.subplots(figsize=(3.33, 2.3), dpi=300)
    ax.plot(rounds, unbounded, label="Moving centre (unbounded)", color=COLORS[0], lw=1.5)
    ax.plot(rounds, s_clipped, label="Moving centre (pre-clipped)", color=COLORS[1], lw=1.5, linestyle="--")
    ax.plot(rounds, fixed, label="Fixed centre (measured)", color=COLORS[2], lw=1.5, linestyle=":")
    ax.axhline(nominal, color="#666666", linestyle="--", lw=1.0, label=f"Per-round bound ({nominal})")

    ax.set_xlabel("Round $t$")
    ax.set_ylabel(r"Anchor gap $\|c_t - c'_t\|_2$")
    ax.grid(axis="both", linestyle=":", alpha=0.6)
    ax.legend(frameon=True, loc="upper left")

    fig.tight_layout()
    out_path = output_dir / "fig_moving.pdf"
    return save_fig(fig, out_path)


def generate_fig_planted_defects(output_dir: Path = FIGURES_DIR) -> Path:
    """F4 planted defects: breach factor per defect, structured vs random mode."""
    path_s = BASE_DIR / "results" / "audits" / "planted_defect_suite_rev04_structured.json"
    path_r = BASE_DIR / "results" / "audits" / "planted_defect_suite_rev04_random.json"

    d_s = json.loads(path_s.read_text(encoding="utf-8"))
    d_r = json.loads(path_r.read_text(encoding="utf-8"))

    defect_keys = [k for k, v in d_s["results"].items() if v.get("kind") == "defect"]
    labels = [
        "Nominal trim sens.",
        "Un-noised anchor",
        "Un-noised quantile",
        "Cohort noise sizing",
        "Reported weight mean"
    ]
    struct_breach = [d_s["results"][k]["breach_factor"] for k in defect_keys]
    rand_breach = [d_r["results"][k]["breach_factor"] for k in defect_keys]

    fig, ax = plt.subplots(figsize=(3.33, 2.5), dpi=300)
    y = np.arange(len(defect_keys))
    height = 0.35

    ax.barh(y - height / 2, struct_breach, height, label="Structured mode", color=COLORS[0], edgecolor="none")
    ax.barh(y + height / 2, rand_breach, height, label="Random mode", color=COLORS[1], edgecolor="none")
    ax.axvline(1.0, color="#666666", linestyle="--", lw=1.0, label="Nominal claim ($1.0\\times$)")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel(r"Breach factor ($\times$ claimed sensitivity)")
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    ax.legend(frameon=False, loc="upper right", fontsize="small")

    fig.tight_layout()
    out_path = output_dir / "fig_planted.pdf"
    return save_fig(fig, out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="Verify generated figures against files on disk without writing")
    args = parser.parse_args()

    setup_matplotlib()

    if args.check:
        print("[CHECK MODE] Verifying figures against files on disk (ignoring CreationDate)...")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_dir = Path(tmpdir)
            generate_fig_capstone(tmp_dir)
            generate_fig_atlas(tmp_dir)
            generate_fig_moving_centre(tmp_dir)
            generate_fig_planted_defects(tmp_dir)

            creation_date_re = re.compile(rb'/CreationDate \([^)]+\)')
            fig_names = ["fig_capstone.pdf", "fig_atlas.pdf", "fig_moving.pdf", "fig_planted.pdf"]
            mismatches = []
            for name in fig_names:
                disk_file = FIGURES_DIR / name
                if not disk_file.exists():
                    print(f"[FAIL] Figure file does not exist on disk: {disk_file}")
                    return 1
                disk_bytes = creation_date_re.sub(b'', disk_file.read_bytes())
                gen_bytes = creation_date_re.sub(b'', (tmp_dir / name).read_bytes())
                if disk_bytes != gen_bytes:
                    mismatches.append(name)
                    print(f"[FAIL] Figure on disk differs from generated figure (ignoring CreationDate): {disk_file}")

            if mismatches:
                print(f"[FAIL] {len(mismatches)} figure(s) mismatched on disk.")
                return 1

        print("[OK] --check passed: all 4 figures on disk match generated figures (ignoring CreationDate).")
        return 0

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    p1 = generate_fig_capstone(FIGURES_DIR)
    print(f"[OK] generated {p1.relative_to(BASE_DIR)}")
    p2 = generate_fig_atlas(FIGURES_DIR)
    print(f"[OK] generated {p2.relative_to(BASE_DIR)}")
    p3 = generate_fig_moving_centre(FIGURES_DIR)
    print(f"[OK] generated {p3.relative_to(BASE_DIR)}")
    p4 = generate_fig_planted_defects(FIGURES_DIR)
    print(f"[OK] generated {p4.relative_to(BASE_DIR)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
