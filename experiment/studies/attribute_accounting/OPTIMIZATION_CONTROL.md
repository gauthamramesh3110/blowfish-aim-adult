# Additional optimization control - 2026-12-01

This diagnostic was specified after the first scalar pilot outcome but before
inspecting the attribute pilot outcome. It changes neither primary mechanism, budget,
confirmation seeds, primary endpoint nor success threshold. The initial source
fingerprint remains valid; this standalone diagnostic records its own source
and input hashes.

## Why it is necessary

Treatment performs more measurement/refit rounds. An accuracy change might
come partly from additional optimizer iterations. To distinguish this from
new information, refit the scalar model using only its existing noisy
measurements for (attribute_rounds - scalar_rounds) x 1,000 extra iterations.
This matches total mirror-descent iteration count, not wall time: the
treatment may also fit a larger model.

The benchmark script replays scalar with the original seed solely to recover
its earlier pooled measurement state, verifies every noisy-release hash and
selected pair against the saved case, then performs postprocessing. It must
not generate a fresh measurement transcript. Deployment would retain these
measurements rather than reconstruct them from original data. The replay
is computational overhead of the diagnostic; it is not another independent
control replicate or extra private information.

Run the diagnostic for the pilot and every confirmation pair. The original
primary comparison answers whether the accounting-enabled algorithm improves
accuracy. An interpretation that extra private information is responsible
also requires the attribute arm to beat this postprocessing control; otherwise
report that improved fitting is an alternative explanation. Do not select
only favorable seeds. Any confirmation claim about both controls must be
supported against both; a pilot remains descriptive.

```bash
BLOWFISH_JAX_CACHE=/tmp/aim-accounting-refit OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  tmp/graph-query-runtime/venv/bin/python -B -m experiment.diagnostics.accounting_refit --phase pilot

# Repeat for both datasets after the confirmation fits:
BLOWFISH_JAX_CACHE=/tmp/aim-accounting-refit-adult \
  tmp/graph-query-runtime/venv/bin/python -B -m experiment.diagnostics.accounting_refit --phase confirmation --dataset adult --all
```

This adds one scalar refit control per pair. Recovery replay duplicates
baseline computation and is reported separately from actual mechanism time.
Diagnostic outputs are scalar_refit-*.json beside their input case files.

After collecting the controls, run:

```bash
tmp/graph-query-runtime/venv/bin/python -B -m experiment.diagnostics.accounting_refit_analysis --phase pilot
# Use --phase confirmation for the completed grid.
```

For the primary confirmation comparison, the new-information interpretation
requires both the original primary success criterion and a 95% paired log-ratio
interval below 1 against scalar_refit. Both comparisons must pass; these
intervals are not asserted to have simultaneous 95% coverage. Missing control
pairs prevent that interpretation. All pilot flags remain unset.

## Diagnostic implementation correction

The first diagnostic attempt failed its strict scalar replay-error assertion.
The comparison had been evaluated after passing scalar warm-start state to
another fit, so state sharing was one possible explanation. The revised
diagnostic validates scalar error before refitting and deep copies its
potentials; any remaining numerical discrepancy must be investigated separately. It also checks that the scalar one-way predictions
remain unchanged afterward. The failed diagnostic source is preserved beside
the pilot cases. Primary mechanism sources, protocol, pilot cases and their
fingerprint are unchanged; this correction makes no change to either arm.
