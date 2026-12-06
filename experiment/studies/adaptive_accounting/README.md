# Adaptive accounting: primary follow-up

Question: does charging each attribute for its own exposure improve fully
adaptive Blowfish AIM, beyond what its existing precision adaptation achieves?
See the completed [Adult pilot](PILOT.md): 21.1% lower error on one paired seed,
21.0% against the matched extra-fitting control; confirmation is pending.
Read [PROTOCOL.md](PROTOCOL.md) and [REFERENCE_AUDIT.md](REFERENCE_AUDIT.md).
The old [fixed-schedule pilot](../attribute_accounting/PILOT.md) remains a
supporting ablation. Its confirmation sweep is on hold.

## Reproduce

Run from the repository root. No-fit checks work on Windows:

```powershell
.venv/Scripts/python.exe -B -m experiment.studies.adaptive_accounting.checks
.venv/Scripts/python.exe -B -m experiment.studies.adaptive_accounting.plan
```

JAX fits use WSL Ubuntu, PYTHONHASHSEED=0, two BLAS/OpenMP threads and CPUs0-3.
Give each process its own cache. Example inside WSL:

```bash
PYTHONHASHSEED=0 BLOWFISH_JAX_CACHE=/tmp/adaptive-accounting-checks \
 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 taskset -c 0-3 \
 tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.adaptive_accounting.checks --integration

PYTHONHASHSEED=0 BLOWFISH_JAX_CACHE=/tmp/adaptive-accounting-pilot \
 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 taskset -c 0-3 \
 tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.adaptive_accounting.run --phase pilot

BLOWFISH_JAX_CACHE=/tmp/adaptive-accounting-analysis \
 tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.adaptive_accounting.analyze --phase pilot
```

The pilot also runs the pinned scalar reference for parity. These benchmark
runs each have their own budget; jointly releasing repeated private runs
would compose. Ground-truth evaluation is for the public benchmark only.
NPZ checkpoints contain noisy measurements and fitted factors, no raw rows.
Keep them with their result JSON and source ZIP.

The 240-fit confirmation grid is prepared but has not been launched. Use the
same run command with --phase confirmation --dataset adult (then diabetes)
only after reviewing the pilot. Existing results are resumed only when all
source, data, config, environment and checkpoint hashes agree.

## Pilot graphs

See [line graphs and final accuracy](figures/pilot_484021b8cb10/README.md).
PNG, SVG, PDF, and underlying CSV data are included. To reproduce:

```powershell
.venv/Scripts/python.exe -B -m experiment.diagnostics.adaptive_accounting_figures
```

Figure generation is outside the frozen study source globs. It uses only the
saved results and leaves the experimental fingerprint unchanged.
