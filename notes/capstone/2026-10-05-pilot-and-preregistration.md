# Capstone step-5 pilot, and the draft pre-registration for the final study

**Date:** 2026-10-05
**Harness:** `framework/benchmarks/capstone_matched_study.py` at commit `rev39`
**Driver / analysis / checks:** `research/benchmarks/capstone_pilot.sh`,
`research/benchmarks/analyze_capstone_pilot.py`, `research/benchmarks/capstone_pilot_checks.py`
**Raw records:** `research/results/capstone/2026-10-05-pilot/pilot_n80_eps1_{iid,dirichlet}_ipm{4,8}.json`
**Summaries:** `research/results/capstone/2026-10-05-pilot/pilot_summary.json`, `pilot_checks.json`

## Setup

Full Kaggle Kermany train/test (`paultimothymooney/chest-xray-pneumonia`; 1,341/3,875 train,
234/390 test; the 16-image val split, the nested duplicate copy and `__MACOSX` excluded), balanced
by the harness (seed 1234 train, 1235 test) to 2,682 train / 468 test. Frozen ImageNet ResNet-18
features, 1,026-parameter head. 80 clients with disjoint shards, IID or Dirichlet alpha 0.5;
8 rounds, 5 local epochs, lr 0.5, clip C 0.4, beta 0.2; target epsilon 1, delta 1e-5, q = 1,
replace-one adjacency, z = 13.86. IPM at 20% (16 attackers), scale 4 (primary) or 8, applied before
clipping. 5 repetitions (seed base 1234; partition and init vary together per rep).

## Results (percentage points of test accuracy; mean ± sample SD over 5 reps)

| cell | IID clean | IID attacked (4) | Dirichlet clean | Dirichlet attacked (4) |
|---|---|---|---|---|
| Q00 clipped mean | 79.06 ± 1.70 | 78.16 ± 1.35 | 77.35 ± 5.57 | 63.59 ± 11.19 |
| Q10 + noise | 70.17 ± 3.66 | 58.25 ± 3.03 | 61.37 ± 2.08 | 50.17 ± 5.38 |
| Q01 trimmed mean | 79.19 ± 1.47 | 78.93 ± 1.43 | 79.02 ± 2.54 | 70.34 ± 11.94 |
| Q11 + noise | 61.58 ± 3.50 | 56.92 ± 4.66 | 55.81 ± 3.00 | 49.44 ± 4.41 |

Paired contrasts (points; mean, SD, 95% half-width at 5 reps):

| contrast | IID scale 4 | Dirichlet scale 4 |
|---|---|---|
| Q11 − Q10, attacked (robust benefit, privacy on) | −1.32, 1.69, ±2.09 | −0.73, 1.25, ±1.55 |
| Q01 − Q00, attacked (robust benefit, privacy off) | +0.77, 0.86, ±1.07 | +6.75, 7.19, ±8.93 |
| interaction, attacked | −2.09, 1.73, ±2.15 | −7.48, 7.96, ±9.88 |
| interaction, clean | −8.72, 4.97, ±6.17 | −7.22, 5.17, ±6.42 |

Scale 8 is in the records and differs from scale 4 by at most 0.4 points in any cell (identical in
the private cells); see finding 2.

## Checks

1. **Ceiling.** A centralised linear probe on the same balanced features reaches 81.0% test
   accuracy (100% train). The federated clean mean (79.1%, IID) is within 2 points of it, so the
   ~79% level is the features' limit on the official test split, not a federation loss. (The older
   1,400/300 subset reached 93%; the official Kaggle test split is harder.)
2. **Clipping caps the attack.** On the clean IID trajectory, honest client deltas have median L2
   norm 8.0–10.1 and the honest mean 5.2–7.2, against C = 0.4: every upload, honest or poisoned, is
   clipped by roughly 20–25×. The IPM uploads (norm 21–57) are clipped to the same vector at
   scale 4 and scale 8, which is why the two scales give near-identical results. Under this clip the
   attack's only lever is the number of attackers; its scale is irrelevant.

## Findings (pilot; 5 reps — directional only)

- **The robust rule does not help once privacy noise is on.** Q11 − Q10 under attack is −1.3
  (IID) and −0.7 (Dirichlet): the trimmed mean's 1.67× sensitivity costs more than it saves.
- **The defences interact negatively** even without an attack (clean interaction −8.7 IID).
- **With common clipping, the plain clipped mean already resists 20% IPM under IID** (78.2% vs
  79.1% clean); clipping makes every client an equal-magnitude vote.
- **Dirichlet alpha 0.5 pushes the private cells to chance** (attacked Q10/Q11 at 50.2/49.4%,
  chance 50%) and multiplies the spread (SD up to 12 points). Contrasts at the floor are not
  interpretable — the floor effect the paper warns about.

## Recommended decisions (for sign-off)

1. **Primary partition: IID.** Dirichlet alpha 0.5 sits on the chance floor at epsilon 1; run it
   as an exploratory arm at epsilon 4 and 8 only.
2. **Drop attack scale 8.** Under C = 0.4 it is indistinguishable from scale 4. Use the attack
   fraction as the sensitivity axis instead (15% and 30% besides the primary 20%), since that is
   the attack's only lever under clipping.
3. **Keep C = 0.4** (the pilots' value; clipping below the median honest norm is standard DP
   practice), and state in the paper that it equalises client magnitudes and caps IPM.
4. **20 seeds per configuration, on seeds disjoint from the pilot** (seed base 5000). From the
   pilot SDs, 20 seeds give 95% half-widths of about ±0.8 points on the primary contrast and about
   ±2.3 on the clean interaction (IID). Each 20-seed configuration takes roughly 2 minutes.

## PRE-REGISTRATION — SIGNED OFF by the author 2026-10-05 19:02 EDT, before any final run

All four recommended decisions above were approved as written. Harness frozen at commit `rev39`
(no uncommitted changes under `framework/` at sign-off). Final runs start after this timestamp.

- **Primary comparison:** Q11 − Q10 under attack (does robust aggregation still improve accuracy
  under attack when privacy noise is on?), at 80 clients, target epsilon 1, delta 1e-5, IID
  disjoint partition, IPM scale 4 at 20% attackers applied before common clipping C = 0.4,
  trimmed-mean beta 0.2, 8 rounds, 5 local epochs, lr 0.5, full balanced Kermany, 20 seeds
  (base 5000). A direction is claimed only if the two-sided 95% Student-t interval of the paired
  per-seed differences excludes zero; an interval containing zero is reported as unresolved, not
  as equivalence.
- **Secondary (confirmatory, same runs):** clean and attacked interaction contrasts; per-cell
  attack-related degradation.
- **Exploratory (labelled as such):** epsilon 4 and 8; 40 clients; Dirichlet alpha 0.5 at
  epsilon 4 and 8; attack fractions 15% and 30%.
- **Not changed after seeing final results:** the primary comparison, its configuration, the seed
  set, and the claim rule above.

## Caveats

Five repetitions, so the SDs that set the seed count are themselves uncertain (the 20-seed
recommendation is deliberately generous). Partition and initialisation vary together per rep.
Local training is full-batch and deterministic. The pilot seeds (1234–1238) must not be reused in
the final runs.
