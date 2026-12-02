# Which adaptive AIM is the baseline?

Reference bytes: archive commit 78ab1460509d6ab7549bdeb784b0735b8a5bce48,
recorded in reference_sources.json. The four modules in the mechanism's
reference subpackage are exact archived bytes. A temporary import shim loads
them without replacing baseline root modules. The range helper is needed only
by the exact reference import; both study arms run alpha=0.

The archived implementation has AIM's adaptive 16*d horizon, 90/10 cost split,
private worst-approximation selection, inverse-variance pooling, precision
adaptation and final remaining-budget round. It uses bounded policy-transform
measurements, a 32 MiB model cap, and up to three-way candidates with <=256
cells for triples. It fits 1000 iterations each round and 5000 at the end.
These choices differ from the official implementation's default direct-count,
unbounded mechanism, 80 MiB cap, unrestricted workload downward closure and
final max_iters fit. Exact NumPy projection and deterministic Python model
size estimation are archived execution helpers. They must agree with the PGM
reference projections; they are not a new estimator.

Scalar equality to this PINNED implementation is the required control. It does
not establish equality to every upstream release or optimality of AIM.
Official code consulted Dec 1, 2026:
https://raw.githubusercontent.com/ryan112358/private-pgm/master/mechanisms/aim.py
