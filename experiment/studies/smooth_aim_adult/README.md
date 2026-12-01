# Full Adult synthesis with smooth AIM measurements

All 14 encoded attributes and all 32,561 Adult rows. Four methods, three privacy
budgets and five matched seeds: 60 full AIM fits.

- [Full report](RESULT.md) (created after all 60 fits finish)
- [Complete main-budget report](PRIMARY_RESULT.md)
- [Advance protocol](PROTOCOL.md)
- [Measurement and fitting details](IMPLEMENTATION.md)
- [All numerical results](results/)
- [Encoded synthetic tables and their schema](synthetic/)
- [Saved model potentials](models/)
- [Opt-in mechanism](../../mechanism/smooth_aim.py)
- [Query, fitting and accounting checks](../../checks/smooth_aim_checks.py)

JAX fits run in WSL Ubuntu from the repository root. Each concurrent worker owns
its JAX cache and CPU allocation. Each case checkpoints atomically and resumes
only when source/configuration/data hashes match. The optional baseline_queue
scheduler lets freed CPU slots share the remaining control cases under exclusive
case locks; it does not change a fit or its random seed.

```
BLOWFISH_JAX_CACHE=tmp/smooth-aim-runtime/check-cache tmp/graph-query-runtime/venv/bin/python -B -m experiment.checks.smooth_aim_checks
tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.smooth_aim_adult.run --predict
tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.smooth_aim_adult.run --pilot
tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.smooth_aim_adult.run --sweep --workers 4
```

Postprocessing-only convergence check (four pilot models, 5,000 extra iterations;
no new measurements):

```
tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.smooth_aim_adult.convergence_all
```

After all 60 cases complete, verify and analyze on Windows:

```
.venv/Scripts/python.exe -B -m experiment.studies.smooth_aim_adult.audit_artifacts
.venv/Scripts/python.exe -B -m experiment.studies.smooth_aim_adult.analyze
.venv/Scripts/python.exe -B -m experiment.studies.smooth_aim_adult.analyze_primary
```

Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 for analysis when fits are still
using the machine. The final analyzer requires the complete artifact and
convergence audits. diagnose.py is an exploratory prior-mismatch check; it never
changes a mechanism parameter.

Primary errors evaluate the fitted distributions. Full-size sampled-table errors
are saved separately. Synthetic CSVs contain integer bin/category codes; use
synthetic/encoding.json to interpret them.
