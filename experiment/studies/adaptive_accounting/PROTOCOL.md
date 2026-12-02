# Adaptive AIM: accounting for attribute exposure

## Problem and question

A scalar accountant charges every measurement against one pot. Under our
Cartesian Blowfish policy, one protected replacement changes one attribute of
one record. A measurement involving age and income reveals nothing about a
protected change to education. Its full cost can therefore be charged to age
and income, without charging education. This is not whole-record bounded DP.
Complete graphs on categorical attributes still protect one attribute at a time.

Can accounting for this fact improve an already adaptive Blowfish AIM model,
at the same per-edge rho guarantee, over its scalar-accounting version?
Success means at least 5% lower geometric-mean three-way marginal error on the
primary context, with the paired 95% interval entirely below 1. This is a
hypothesis, not an established improvement or a claim of novelty.

## Controls and implementation

Both arms use the SAME policy, Haney measurements, candidate order, score,
precision-weighted pooling, annealing, optimizer and model cap. There is no
range reranking, smoothing or additional query bank. Adult retains all six
ordered threshold attributes from policy_comparison; other attributes have
complete graphs. The public total is used. Encoding/category supports are
frozen benchmark metadata, not a private preprocessing release.

Each private SELECT charges all attributes. Each Gaussian measurement charges
its full sensitivity-normalized rho to every attribute in its clique. Warm
starts follow the same rule. Attribute budgets are not divided among fields.
Every ledger prefix must pass exact rational cap checks, independently of the
floating-point arithmetic used to calibrate noise. Scalar mode must reproduce
the byte-pinned archived adaptive implementation on toy and real Adult data.
The code implements a conditional per-edge zCDP bound; a paper still needs a
formal argument for adaptive, transcript-dependent stopping under this filter.

AIM starts with horizon 16*d, 90% measurement and 10% private selection, and one
one-way warm measurement per attribute. When the fitted model changes no more
than expected measurement noise, both round costs quadruple. Measurements pool
by inverse variance. Each round fits 1000 iterations; the final fit uses 5000.
Candidates are all one-/two-way tables and three-way tables with at most 256
cells. Hard model cap: 32 MiB. The growth schedule follows cumulative scalar
acquisition cost, capped at the same 32 MiB in both arms; it is not allowed to
grow beyond the cap just because the attribute arm acquires more measurements.

## Final round and affordability

Scalar mode uses the archived 90/10 split of its last remaining budget.
For attribute mode let r_a be attribute a's remaining normalized budget.
Because all one-way candidates are available, the largest affordable total
round cost at a 10/90 split is B=min(10*min_a r_a, max_a r_a).
If B exceeds twice the nominal round cost, use a nominal round and filter out
unaffordable cliques. Otherwise SELECT costs B/10, and measuring clique C costs
min(9B/10, min_{a in C}(r_a-B/10)). This cost and the corresponding noise penalty
are computed before SELECT for every candidate, using only its public clique
and the previous private transcript. Drop cliques with no positive capacity.
For model filtering use the largest proposed candidate measurement cost; the
hard cap remains unchanged. After the terminal outcome at least one attribute
is exhausted, so another all-attribute SELECT cannot be funded. In scalar mode
this rule reduces to the archived final split. Fraction arithmetic audits the
ideal costs; actual float calibration must agree within 1e-12*rho.

## Pilot, confirmation, estimands

Pilot: real Adult, rho=.01, seed 9000. It is validation and exploration only.
Confirmation (prepared, not automatically launched): Adult and BRFSS Diabetes,
rho in {.0025,.01,.04}, seeds 100..119, paired arms = 240 model fits.
Primary: Adult, rho=.01, mean normalized L1 over all 364 three-way tables.
Analyze log(attribute_error/scalar_error) within each seed; report geometric
mean ratio and a two-sided t interval with 19 degrees of freedom. Require all
20 pairs before primary inference. Other contexts, one-way errors, interval
width strata, resource use, query scopes, annealing, and round counts are
secondary/descriptive. No choosing seeds or budget after seeing outcomes.
Alternate arm order by seed and budget index. Pairs share pseudorandom seeds;
they can diverge when affordability changes, so an identical full prefix is
not assumed. Report the actual common noisy prefix instead.

Save all pooled noisy measurements AND the final fitted model (no raw rows) in
hashed NPZ checkpoints. The optimization control reloads scalar's checkpoint
and adds max(0, treatment_rounds-scalar_rounds)*1000 iterations, with isolated
initial potentials. It uses no fresh selection or measurement. Require the
primary gain also against this control to attribute it to acquired information
rather than additional optimizer iterations. This matches iteration count,
not time or every optimization trajectory. Report both comparisons. Fits need
not produce the same number of rounds; higher precision can terminate sooner.

AIM quality is evaluated on its fitted distribution, without an extra synthetic
sampling layer. Thus this tests expected synthetic table answers; finite
synthetic samples introduce additional sampling error, not measured here.

The completed fixed-schedule study remains intact as an implementation check
and supporting ablation. Its 240-fit confirmation is on hold. Do not silently
pool fixed and adaptive results or claim a formal interaction from one seed.

## Provenance and failure rules

Freeze source/config/policy/data hashes; reject mixed resume metadata. Record
library versions, CPU/thread settings and source ZIP. Checkpoints must hash
and roundtrip exactly. Independent audits link each Gaussian stddev and each
SELECT epsilon to its charged rho. Keep failures and source snapshots. A cap,
parity, checkpoint or data-provenance failure invalidates the affected run;
correct it and use a new source fingerprint. No post-hoc recalibration of past
adaptive outputs. No raw private scores are recorded.

Published AIM reference: https://arxiv.org/abs/2201.12677 and
https://github.com/ryan112358/private-pgm/blob/master/mechanisms/aim.py .
Our pinned archived version is a bounded-policy adaptation, not an exact
reproduction of all published defaults. See REFERENCE_AUDIT.md.
Planning used the experimental-design, scientific-critical-thinking and
statistical-analysis skills (Kassis et al., Scientific Agent Skills, 2026,
https://doi.org/10.48550/arXiv.2609.00065); their use does not validate results.
