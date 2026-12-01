# Initial Adult pilot - 2026-12-01

One paired seed (9000), all 32,561 Adult records, all 14 encoded attributes,
the unchanged baseline product policy, rho=.01, 1,000 iterations per round
and 5,000 final iterations. This pilot checks implementation and runtime.
It is not confirmation of the research hypothesis.

| Arm | Rounds | Three-way L1 / N | Scalar charge | Largest attribute charge |
|---|---:|---:|---:|---:|
| Baseline scalar | 10 | 0.176804 | 0.010000 | 0.006371 |
| Attribute accounting | 16 | 0.152114 | 0.015400 | 0.009971 |

Treatment's scalar sum exceeds .01, while every attribute remains below .01.
Only the latter is its accountant under the fixed product policy. No privacy
claim is made for whole-record replacements. The observed error ratio is
0.8604 (14.0% lower for this seed), with no confidence interval or success flag.

## Correctness checks

- Scalar exactly reproduces unmodified baseline selections and fitted marginals
  on the full Adult pilot (maximum absolute difference 0).
- Both arms have identical first-ten selected pairs and noisy-release hashes.
- Independent event-ledger audits pass for both arms at every operation.
- Tiny integration cases and exhaustive small accountant histories pass.
- All original baseline mechanism and evaluation sources remain unchanged.

## Optimization control

Verified. Replaying the scalar transcript reproduced its original error
exactly. Refitting those same measurements for 6,000 extra iterations gave
three-way error **0.176979**, compared with treatment's **0.152114** (ratio
**0.8595**). No new selection or measurement was acquired. The scalar
comparison state remained unchanged.

The measurement-fit objective decreased from 5864.2842 to 5863.3661, while
three-way error increased slightly. Thus extra optimization alone did not
explain this seed's accounting-arm advantage. This remains one pilot pair;
the diagnostic supplies no confidence interval or confirmed utility claim.
See OPTIMIZATION_CONTROL.md for the prospectively added control and the
implementation correction; both failed and verified diagnostic sources are
preserved with the pilot artifacts.

## Reproduction

Primary source fingerprint:
`8207e1de4002587b1b01f81dfbc45e0da4c4263d600c2c359d7ff24f94bf0a46`.
Case files, source ZIP and versions are in
`results/pilot/8207e1de4002/adult/`; the paired summary is in its parent's
`analysis.json`. Public benchmark execution used WSL CPU, taskset 0-3,
OPENBLAS_NUM_THREADS=2, OMP_NUM_THREADS=2, and distinct JAX caches.

The frozen 240-fit confirmation grid has not been started.
