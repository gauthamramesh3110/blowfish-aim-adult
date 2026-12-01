# Adult adaptive AIM comparison

This study compares bounded standard DP with ordinary Blowfish under the age
theta = 1 policy on Adult. Both arms use the public row count, the existing
17 age bins, all 14 one-way and 91 two-way candidates, and three-way
candidates of at most 256 cells. The weighted target workload is all 364
three-way marginals. Other coordinate graphs are complete. The privacy
guarantees follow their respective neighbor relations.

The schedule follows AIM Algorithms 2–4. Initialization uses T = 16d and a
90% measurement share. Each round privately selects a marginal, measures
it, and refits Private-PGM. If the selected marginal changes by no more
than its expected L1 measurement noise, the next SELECT epsilon doubles
and the Gaussian noise scale halves. When the balance cannot fund two
nominal rounds, it is spent in one final round. The model-size limit grows
with the spent fraction up to 32 MiB. Already supported marginals remain
selectable. Repeated measurements are pooled by inverse variance.

Standard DP uses direct counts and replace-one sensitivity sqrt(2).
Blowfish uses the original graph transform and its exact L2 sensitivity.
SELECT and annealing use changes in original count space. The noise
penalty is expected L1 error from direct counts or graph reconstruction
before public-total and nonnegativity fitting, respectively. Both arms use
the bounded weighted SELECT sensitivity bound and the same fit settings.

The grid is rho = 0.0025, 0.01, and 0.04, with five paired algorithm seeds
(10–14). All fits are new. Metrics describe the fitted models. The range
metric equally weights all 153 contiguous age intervals. Fitted histograms
use fine encoded bins and three-way errors are mean normalized L1. The
plots show all five runs and their means. Paired differences and unadjusted
95% t intervals are available in analysis/paired_contrasts.csv.

Run from the repository root.

```powershell
.venv/Scripts/python.exe -B -m experiment.studies.archive.age_adaptive_aim.run
.venv/Scripts/python.exe -B -m experiment.studies.archive.age_adaptive_aim.analyze
```

The runner checks budget transitions, runs a matched pilot, resumes saved
cases when provenance matches, and uses separate JAX caches for workers.
The analyzer verifies all 30 privacy ledgers before making PNG and PDF
plots. Cases include annealing decisions, round spend, and the selected
marginals. Reported peak working sets are per worker process.

Implementation reference: [McKenna et al., AIM](https://www.vldb.org/pvldb/vol15/p2599-mckenna.pdf)
and [upstream code](https://github.com/ryan112358/mbi/blob/master/mechanisms/aim.py).
Procedural guidance: Kassis, T., Agarwal, V., He, Y., Patel, D., and Brueckner,
A. M. (2026). [Scientific Agent Skills: A Library of Procedural Knowledge for
Research Agents](https://arxiv.org/abs/2609.00065).
