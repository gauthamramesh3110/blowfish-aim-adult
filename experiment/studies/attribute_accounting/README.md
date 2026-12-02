# AIM attribute-accounting experiment

> Status, Dec 1, 2026: preserved supporting study. Its confirmation is on hold;
> the primary follow-up is [adaptive accounting](../adaptive_accounting/README.md).

Starting point: unchanged main commit `48f304e`. Read [PROTOCOL.md](PROTOCOL.md)
and [config.json](config.json) before fitting. Nothing is imported from the
archived research branch.

## What changes

The control is the original ten-round bounded Blowfish mechanism. Treatment
uses the same policy, queries, selector and Gaussian noise per round, but a
per-attribute ledger can authorize additional rounds. SELECT is charged to
every attribute. No one gets an uncharged choice of the next marginal.

Both arms protect one-field substitutions under the baseline Cartesian product
policy. They do not provide the same guarantee as whole-record bounded DP.
Adult uses all six existing threshold policies; this is not an age-only study.

## Commands

Run from the repository root. Pure accounting/planning works without JAX:

```powershell
python -B -m experiment.checks.exposure_accounting_checks
python -B -m experiment.studies.attribute_accounting.plan
```

Use the preserved WSL environment for fitting; give each process its own cache:

```bash
BLOWFISH_JAX_CACHE=/tmp/aim-accounting-checks OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  tmp/graph-query-runtime/venv/bin/python -B -m experiment.checks.accounting_aim_checks

BLOWFISH_JAX_CACHE=/tmp/aim-accounting-pilot OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.attribute_accounting.run --phase pilot

tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.attribute_accounting.analyze --phase pilot
```

The pilot additionally reruns unmodified aim.run to verify full-data parity.
The baseline-equivalence check is additional benchmark work, not an uncharged
private operation in a deployed mechanism. Each experimental run has its own
stated budget; releasing multiple runs on confidential data would compose.

After reviewing the pilot, the frozen confirmation commands are:

```bash
BLOWFISH_JAX_CACHE=/tmp/aim-accounting-confirm-adult \
  tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.attribute_accounting.run --phase confirmation --dataset adult
BLOWFISH_JAX_CACHE=/tmp/aim-accounting-confirm-diabetes \
  tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.attribute_accounting.run --phase confirmation --dataset diabetes

tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.attribute_accounting.analyze --phase confirmation
```

The confirmation grid is 240 new fits, not launched automatically by setup.
Results live under `results/<phase>/<source-fingerprint>/<dataset>/`. The runner
resumes identical existing cases and refuses incompatible manifests. Changes
to the frozen sources create a new directory, preserving previous outputs.

Case records contain per-table errors, selected pairs, noisy-release hashes,
every accounting event, source/data hashes and versions. They score fitted
models rather than sampled synthetic rows. Reported process peak RSS is a
process-wide cumulative diagnostic; it is not a per-case memory peak.

The first ten selections and noisy releases must match across arms. Exact
integer-unit audits enforce the cap before every private operation. The old
main mechanisms and existing sweep files remain unchanged.

## Optimization control

Before attributing gains to new measurements, run the [postprocessing control](OPTIMIZATION_CONTROL.md). It reuses the scalar noisy transcript and matches
treatment's extra optimizer iterations without new privacy spending.
