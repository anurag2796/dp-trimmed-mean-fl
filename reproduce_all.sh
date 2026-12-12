#!/usr/bin/env bash
# FedLearn Research Artifact Reproduction Pipeline
# One-command verification and regeneration pipeline for the current paper.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

# Ensure working directory is research root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

echo "================================================================================"
echo "    FedLearn Artifact Evaluation: Full Verification & Reproduction Pipeline"
echo "================================================================================"
echo "Working directory: $(pwd)"
echo ""

echo "--------------------------------------------------------------------------------"
echo "[Step 1/11] Checking General Paper LaTeX Macros (macros.tex)..."
echo "--------------------------------------------------------------------------------"
python3 paper/generate_latex_macros.py --check

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Step 2/11] Checking Capstone Evaluation LaTeX Macros (macros_capstone.tex)..."
echo "--------------------------------------------------------------------------------"
python3 paper/generate_capstone_macros.py --check

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Step 3/11] Checking Price-Map Study Macros & Figure (macros_c4.tex)..."
echo "--------------------------------------------------------------------------------"
python3 paper/generate_c4_macros.py --check

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Step 4/11] Checking Evasion Attack Study Macros (macros_c5.tex)..."
echo "--------------------------------------------------------------------------------"
python3 paper/generate_c5_macros.py --check

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Step 5/11] Checking Robustness Analysis Macros (macros_robust.tex)..."
echo "--------------------------------------------------------------------------------"
python3 paper/generate_robustness_macros.py --check

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Step 6/11] Checking Limits Studies LaTeX Macros & Figure (macros_limits.tex)..."
echo "--------------------------------------------------------------------------------"
python3 paper/generate_limits_macros.py --check
python3 paper/generate_family_tables.py --check
python3 verification/check_table3.py
python3 verification/check_beta_sweep.py --check
audit_repro_dir=$(mktemp -d)
trap 'rm -rf "$audit_repro_dir"' EXIT
python3 verification/check_accounting.py --macros "$audit_repro_dir/macros_accounting.tex"
cmp paper/latex/macros_accounting.tex "$audit_repro_dir/macros_accounting.tex"
python3 verification/reanalyze_outcomes.py --output-root "$audit_repro_dir"
for name in audit_c22_table.tex audit_attack_table.tex audit_robust_table.tex; do
    cmp "paper/latex/sections/$name" "$audit_repro_dir/paper/latex/sections/$name"
done
cmp paper/latex/macros_c22.tex "$audit_repro_dir/paper/latex/macros_c22.tex"

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Step 7/11] Checking Exploratory Appendix Macros (macros_exploratory.tex)..."
echo "--------------------------------------------------------------------------------"
python3 paper/generate_exploratory_macros.py --check

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Step 8/11] Checking Paper Figures Consistency (vector PDFs)..."
echo "--------------------------------------------------------------------------------"
python3 paper/generate_figures.py --check

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Step 9/11] Checking Bibliography & Citation Consistency (offline)..."
echo "--------------------------------------------------------------------------------"
python3 paper/check_bibliography.py --offline

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Step 10/11] Verifying Artifact Claim Map (ARTIFACT.md)..."
echo "--------------------------------------------------------------------------------"
python3 scripts/build_artifact_map.py --check

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Step 11/11] Compiling Manuscript & Verifying Checksums..."
echo "--------------------------------------------------------------------------------"
if command -v latexmk >/dev/null && command -v pdflatex >/dev/null; then
    (cd paper/latex && latexmk -pdf -interaction=nonstopmode -halt-on-error \
        -outdir="$audit_repro_dir" main.tex)
elif command -v tectonic >/dev/null; then
    (cd paper/latex && tectonic --outdir "$audit_repro_dir" main.tex)
else
    echo "[FAIL] Install TeX Live with latexmk and pdflatex, or Tectonic, to compile the manuscript." >&2
    exit 1
fi
test -s "$audit_repro_dir/main.pdf"

echo ""
echo "Verifying SHA-256 Checksums of canonical results, figures, and macros..."
shasum -a 256 -c paper/CHECKSUMS.sha256

echo ""
echo "================================================================================"
echo " SUCCESS: All research macros, figures, bibliography, and checksums verified!"
echo "================================================================================"
