# Adaptive Adult pilot, Dec 1, 2026

**Exploratory result: attribute accounting lowered error by 21.1%
against an already adaptive AIM baseline.** It still lowered error by
21.0% after giving scalar AIM matching extra fitting iterations.
This is one paired seed, not a confirmed research finding.

## What we tested

Same full Adult data: 32,561 rows, 14 attributes, all 364 three-way frequency
tables. Same bounded Cartesian Blowfish policy, including the six ordered
threshold attributes. Same transformed marginal queries, adaptive precision,
query scores, model guard and optimizer. Rho=.01, seed=9000.

Scalar accounting sums every release against one cap. Attribute accounting
charges a measurement to its own attributes, and charges private selection to
all attributes. It may therefore continue while every attribute remains below
its .01 cap. Both arms protect one-field substitutions under this same policy;
this is not a comparison to whole-record DP.

| Arm | Acquisition rounds | Three-way error (lower is better) |
|---|---:|---:|
| Adaptive scalar AIM | 25 | 0.14744743 |
| Scalar, plus 7,000 fitting iterations | 25 | 0.14732482 |
| Adaptive attribute-accounted AIM | 32 | 0.11639422 |

Error is average normalized L1 over three-column frequency tables in the
fitted distribution. No synthetic rows were sampled for this metric.
The extra-fitting control adds no queries, selection or privacy expenditure.
It loads the saved noisy scalar measurements and isolated fitted potentials;
the original scalar state remains exactly unchanged.

## What explains the opportunity

Scalar stops at summed rho=.01, but its busiest attribute has used only
0.00562054: about 56% of the attribute cap.
The treatment continues to 32 rounds, with diagnostic summed cost
0.02812054 and maximum attribute cost exactly .01.
It is the maximum attribute cost that matters under this product policy.

The first 38 noisy releases match byte for byte: 14 warm measurements plus
24 adaptive rounds. The arms diverge when scalar makes its final round and
attribute AIM can continue. Additional rounds can change queries, precision
and model structure; this experiment evaluates the resulting adaptive
algorithm, not a retrospective rescaling of a fixed transcript.

The scalar optimizer objective falls from 10956.1052 to
10945.9129 with extra fitting, but its accuracy changes only
slightly. Thus extra iterations alone do not explain this seed's gain. This
control matches total iterations, not optimization trajectory or runtime.

## Validation

- Pinned archived scalar run: exact noisy releases and round events; maximum
  fitted marginal difference 0.0 on all one-, two- and three-way queries.
- Independent PGM projection check on real-data sentinels: maximum absolute
  count difference 2.56e-10.
- Exact rational privacy ledger: every event prefix below its required cap;
  actual Gaussian standard deviations and SELECT epsilon match charged rho.
- Saved pooled measurements and model checkpoints reload exactly, without
  pickle or raw rows. SHA256 hashes are recorded in each result.
- Two toy seeds reproduce the reference; exhaustive small-state accounting
  explores 7,553 states and 1,512 terminal outcomes.
- Main and archived branches and the fixed study's source identity are intact.

Fit timing was 211.1s scalar and 175.6s treatment,
with a shared process and warmed caches. These timings do not demonstrate a
speed advantage. The reference rerun is additional validation work.

## Next step

Run the prespecified 20 new paired Adult seeds at rho=.01, including the
postprocessing controls, before making an accuracy claim. Practical success
requires at least 5% lower geometric-mean error with a 95% paired interval
below 1, against both scalar controls. The full secondary grid totals 240
fits across two datasets and three budgets; none has been launched. Twenty
seeds are a compute allocation, not a pilot-based power calculation.

Keep the fixed-schedule pilot as a supporting ablation. Its older 240-fit
confirmation is on hold. A formal privacy argument and related-work novelty
check remain paper work; passing a ledger audit does not replace either.

## Reproducible artifacts

Frozen study fingerprint: `484021b8cb10a53dd319d7930ec9596639dd0884c5eba36f973d2525fcd7fc65`.
See [protocol](PROTOCOL.md), [reference audit](REFERENCE_AUDIT.md),
[interpretation limits](INTERPRETATION.md), [validation](results/validation.json),
and [paired analysis](results/pilot/484021b8cb10/analysis.json).
Per-arm JSON, NPZ checkpoints, manifest and source ZIP are in
`results/pilot/484021b8cb10/adult/`.
