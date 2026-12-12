# Matched mean-surrogate comparator for C21

Protocol recorded on 2026-11-24 before execution (EVA-4). The original C21 experiment ran both attack objectives on the same seeds at N=80 and classic target epsilon 4. For the remaining two settings (N=80 and 320, target 1), run the same mean-surrogate PGD comparator on all 80 original seed tuples. Use the exact feature and platform revisions recorded by the original C21, with the sharding amendment below. The configuration files copy the original trim-aware settings, substitute the registered C21 mean-surrogate objective, and split the independent seeds into disjoint shards. Report the two attacked private arm means for each objective and take the minimum by arm. Check matching seed tuples, attacker assignments, matched clean accuracies and run completeness before interpreting the observed worst-case contrast. This follow-up addresses already observed outcomes and leaves the original three-test inference intact.

The existing sampled C22 harness admits only its owned-data mean-surrogate attack. A cross-surrogate sampled evaluation requires separate implementation and validation of the sampled threat model.

## Reproduce

From the clean platform checkout at revision `rev38`, with the registration checkout at `research/` and the C21 feature file available, run the following using the original PyTorch 2.9.1 environment. Use separate result directories when parallelizing. Execution requires the sharding amendment committed with these configurations.

## Sharding amendment

The first sharded execution shifted the common workload seed together with the replicated seed streams. The tuples matched but clean initial uploads differed in nonzero-offset shards. Those runs fail the comparison gate and are excluded. The revised harness takes a first replicate index and leaves all common and stream base seeds fixed. Each shard now selects its original replicate indices. The acceptance checks, settings and estimands above remain in force.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for config in research/benchmarks/configs/audit-c21/*.json; do
  name=$(basename "$config" .json)
  python research/benchmarks/run_v2.py --config "$config" \
    --results-dir "research/results/capstone/audit-c21/$name"
done
```
