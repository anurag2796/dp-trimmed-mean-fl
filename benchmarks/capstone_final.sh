import sys
from pathlib import Path
_BUNDLE_FW = Path(__file__).resolve().parent.parent / 'framework' / 'src'
if _BUNDLE_FW.exists() and str(_BUNDLE_FW) not in sys.path:
    sys.path.insert(0, str(_BUNDLE_FW))

#!/usr/bin/env bash
# Capstone step 6: the pre-registered final study (signed off 2026-10-05 19:02 EDT).
# Harness: framework/benchmarks/capstone_matched_study.py at commit rev39. Seeded; re-runnable.
# Shared: full balanced Kermany, 8 rounds, 5 local epochs, lr 0.5, clip 0.4, beta 0.2, delta 1e-5,
# IPM scale 4 applied before clipping, 20 seeds from base 5000 (disjoint from the pilot's 1234-1238).
# Usage: capstone_final.sh <framework_dir> <data_dir> <out_dir>
set -euo pipefail
FW="$1"; DATA="$2"; OUT="$3"
mkdir -p "$OUT"
cd "$FW"

run() {  # name clients eps partition fraction
  local NAME="$1" N="$2" EPS="$3" PART="$4" FRAC="$5"
  echo "[$(date '+%H:%M:%S')] $NAME"
  PYTHONPATH=src python3 benchmarks/capstone_matched_study.py --data-dir "$DATA" \
    --clients "$N" --rounds 8 --local-epochs 5 --lr 0.5 --clip 0.4 --trim-ratio 0.2 \
    --target-epsilon "$EPS" --delta 1e-5 --attack-fraction "$FRAC" --ipm-epsilon 4 \
    --partition "$PART" --alpha 0.5 --reps 20 --seed-base 5000 \
    --out "$OUT/$NAME.json" > "$OUT/$NAME.log" 2>&1 || echo "FAILED: $NAME (see $NAME.log)"
  tail -1 "$OUT/$NAME.log"
}

# Confirmatory grid (the primary comparison is main_n80_eps1). IID, 20% attackers.
for N in 80 40; do
  for EPS in 1 4 8; do
    run "main_n${N}_eps${EPS}" "$N" "$EPS" iid 0.2
  done
done

# Exploratory arms (labelled as such in every report).
run "explore_dirichlet_n80_eps4" 80 4 dirichlet 0.2
run "explore_dirichlet_n80_eps8" 80 8 dirichlet 0.2
run "explore_frac0.15_n80_eps1" 80 1 iid 0.15
run "explore_frac0.3_n80_eps1" 80 1 iid 0.3
