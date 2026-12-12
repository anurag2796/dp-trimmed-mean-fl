# Trim-fraction sensitivity study

Protocol recorded on 2026-11-24 before execution. This study is a follow-up to the manuscript audit (EVA-3).

Use the existing full-participation factorial harness with a linear head on the balanced Kermany ResNet-18 features. Use IID shards, 8 rounds, 5 local epochs, learning rate 0.5, clip radius 0.4, classic RDP target 1 and delta 1e-5. Feature file SHA-256 is 31ff0447c90a68e59e1c1f5de8ef9d7d25bf7729320cc4f5fb4a9d4071d46dcd. The platform revision is `rev38`.

The grid crosses cohorts 80 and 320, tail fractions 0.05 and 0.10, and IPM (scale 4) and Fang (b=2) at a 10% attacker share. Exact trim counts are respectively 4 and 8 at N=80 and 16 and 32 at N=320. The smaller fraction deliberately has more attackers than trims. Each setting uses 40 pairs with seed streams shared across comparisons at the same cohort size and disjoint across the two sizes. Each seed evaluates the clean and attacked forms of the four historical cells.

The endpoint is final test accuracy in percentage points. Form D as Q11-attacked minus Q10-attacked per seed. For each contrast report the paired mean, SD, nominal two-sided 95% Student-t interval, and a two-sided Holm-adjusted p-value in the eight-test family at 0.05. A sign resolved after Holm is called a gain or cost. A comparison with zero inside its nominal interval or a Holm p-value above 0.05 is unresolved. If any estimate is nonnegative or any cost remains unresolved, the study does not justify extending the historical claim about costs beyond beta=0.2. This is a poisoning stress test at calibrated noise. Runtime, feature preprocessing and the software revision differ from some of the old runs.

## Commands

Run from a clean checkout of the platform revision above with the checked-out research repository at `research/`. Use the compatible Python environment described in the artifact.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for config in research/benchmarks/configs/audit-beta/*.json; do
  python research/benchmarks/run_v2.py --config "$config" \
    --results-dir research/results/capstone/2026-11-24-audit-beta-sweep
done
```

Each configuration independently emits a JSON record. Keep the historical 43,200 run count separate from this follow-up. A completed grid has 2,560 runs. Before reporting results, verify eight output files, 40 matched pairs in each configuration, no incomplete runs, and consistent feature and source revisions.
