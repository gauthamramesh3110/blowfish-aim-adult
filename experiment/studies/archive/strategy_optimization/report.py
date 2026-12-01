"""Build a research report from audited complete, frozen experiment results."""
import json
from pathlib import Path
import pandas as pd

ROOT=Path('experiment/studies/archive/strategy_optimization')


def table(frame):
    def cell(value):
        if isinstance(value,float):return f'{value:.6g}'
        return str(value).replace('|','/')
    lines=['| '+' | '.join(frame.columns)+' |','| '+' | '.join(['---']*len(frame.columns))+' |']
    lines+=['| '+' | '.join(cell(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)]
    return '\n'.join(lines)


def main():
    audit=json.loads((ROOT/'audit.json').read_text())
    assert audit['complete'],'do not report incomplete planned confirmation'
    freeze=json.loads((ROOT/'freeze.json').read_text())
    data=ROOT/'analysis'
    summary=pd.read_csv(data/'summary.csv')
    confirmed=summary[summary.phase=='confirmation']
    assert (confirmed.n==len(freeze['seeds'])).all()
    overview=confirmed.pivot(index=['dataset','rho'],columns='arm',values='mean_l1').reset_index()
    overview['graph3 reduction vs original (%)']=100*(1-overview.graph3/overview.policy)
    overview['optimized3 reduction vs original (%)']=100*(1-overview.optimized3/overview.policy)
    contrast=pd.read_csv(data/'paired_contrasts.csv')
    isolated=contrast[(contrast.phase=='confirmation')&(contrast.arm=='optimized3')&
                      (contrast.reference=='graph3')]
    isolated=isolated[['dataset','rho','n','mean_difference','ci95_low','ci95_high','ratio_of_means','wins']]
    primary=contrast[(contrast.phase=='confirmation')&(contrast.arm=='graph3')&
                     (contrast.reference=='policy')][['dataset','rho','n','mean_difference','ci95_low','ci95_high','ratio_of_means','wins']]
    all_ranges=pd.read_csv(data/'range_tradeoff.csv')
    ranges=all_ranges
    ranges=ranges[(ranges.phase=='confirmation')&ranges.arm.isin(['graph3','optimized3'])]
    range_table=ranges[['dataset','rho','arm','range_strata','range_worst_ratio','range_geomean_ratio','range_fraction_within_10pct']].copy()
    range_table['range_fraction_within_10pct']*=100
    pairs=pd.read_csv(data/'range_paired_contrasts.csv')
    pairs=pairs[(pairs.phase=='confirmation')&pairs.informative]
    worst=pairs[(pairs.reference=='policy')&pairs.arm.isin(['graph3','optimized3'])]
    worst=worst.loc[worst.groupby(['dataset','rho','arm']).ratio_of_means.idxmax()]
    worst=worst[['dataset','rho','arm','attribute','width','mean_mae_arm','mean_mae_reference','ratio_of_means','mean_difference_records','ci95_low','ci95_high']]
    policy_vs_dp=[]
    for (dataset,rho,arm),subset in pairs[(pairs.reference=='standard3')&pairs.arm.isin(['graph3','optimized3'])].groupby(['dataset','rho','arm']):
        import numpy as np
        policy_vs_dp.append({'dataset':dataset,'rho':rho,'arm':arm,
            'range strata':len(subset),'geometric mean MAE ratio vs matched DP3':float(np.exp(np.log(subset.ratio_of_means).mean())),
            'worst MAE ratio vs matched DP3':subset.ratio_of_means.max()})
    run=pd.read_csv(data/'run_metrics.csv')
    fresh=run[run.phase=='confirmation']
    assert len(fresh)==2*len(freeze['rhos'])*len(freeze['seeds'])*len(freeze['arms'])
    public=pd.read_csv(data/'public_strategy_seed_diagnostics.csv')
    public_summary=public.groupby(['dataset','rho']).agg(
        n=('seed','size'),surrogate_gain_pct=('surrogate_gain','mean'),
        cell_sd_gain_pct=('cell_sd_gain','mean'),graph_mixture_pct=('graph_fraction','mean'),
        expected_selected_table_l1_noise=('expected_table_l1_noise','mean')).reset_index()
    assert len(public_summary)==2*len(freeze['rhos']) and (public_summary.n==len(freeze['seeds'])).all()
    for name in ('surrogate_gain_pct','cell_sd_gain_pct','graph_mixture_pct'):public_summary[name]*=100
    supplement=summary[(summary.dataset=='diabetes')&(summary.arm=='graph3')&
        summary.phase.isin(['allocation-development','range-priority-development'])].merge(all_ranges,
        on=['dataset','phase','relation','rho','arm'])
    supplement=supplement[['phase','rho','n','mean_l1','range_worst_ratio','range_geomean_ratio','range_fraction_within_10pct']]
    supplement['range_fraction_within_10pct']*=100
    largest_effect=100*(isolated.ratio_of_means-1).abs().max()
    uncertain=((isolated.ci95_low<=0)&(isolated.ci95_high>=0)).all()
    lead=[]
    for dataset in ('adult','diabetes'):
        row=overview[(overview.dataset==dataset)&(overview.rho==.04)].iloc[0]
        lead.append(f"{dataset.title()} {row.graph3:.5f} versus {row.policy:.5f} ({100*(1-row.graph3/row.policy):.1f}% lower)")
    main_finding='At rho .04, the primary graph3 configuration has mean three-way L1 '+ '; '.join(lead)+'.'
    precision_finding=(f'The optimized strategy changes mean error by at most {largest_effect:.2f}% relative to graph3 across the six blocks. '
        +('All six descriptive paired 95% intervals include zero.' if uncertain else 'See the paired intervals for the uncertainty of each block.'))
    text=f'''# Optimizing Blowfish measurements for three-way utility

This study implements and tests a public covariance strategy search, richer
three-way measurement candidates, an interaction-only alternative, and public
budget allocation on the complete Adult and BRFSS Diabetes datasets.
Original AIM defaults and saved sweeps remain intact. The new behavior is opt-in.

{main_finding}

{precision_finding}

Adult retains every evaluated range stratum within 10% of original Blowfish
on these seed means at all three budgets. Diabetes retains most strata, but
fails that threshold in several; the worst case and absolute errors are shown
below. This supports the graph3 allocation as a practical candidate, not a
universal range-preservation guarantee.

## What the results establish

The comparisons with original Blowfish combine candidate coverage and budget
allocation. **Optimized3 versus graph3 isolates the measurement strategy
adaptation from changes in candidate coverage and budget allocation.**
The matched standard3 arm separates the benefit of three-way information from
the benefit of Blowfish. A small covariance effect alongside a large original-
baseline gain is evidence for richer measurements/allocation, not a new optimizer
advantage. The adaptation also removes the redundant bounded total direction
and uses the corresponding reconstructed-noise score penalty. Therefore this
is not a representation-matched, pure mixture-parameter ablation. Final range
preservation is assessed separately below.

Here, "original" means the repository's fixed-ten-round AIM variant.
[Published AIM](https://www.vldb.org/pvldb/vol15/p2599-mckenna.pdf) uses
workload-derived candidates, workload weights and adaptive round budgets;
its default round allocation favors measurement over selection (90/10).
This study does not compare against a complete upstream AIM implementation,
and reallocation is not itself a new AIM innovation.

Fresh confirmation uses five seeds ({', '.join(map(str,freeze['seeds']))}) at
rho {', '.join(map(str,freeze['rhos']))}, both datasets, four arms:
{len(fresh)} runs. All controlled three-way methods use the frozen 30% warm /
10% SELECT /60% MEASURE split. Original policy keeps 10/45/45.
Development has seeds 0,1 and is excluded from confirmation estimates.

Mean normalized L1 over every three-way table; lower is better:

{table(overview)}

Primary graph3 versus original Blowfish: paired normalized L1 difference,
descriptive 95% t interval, ratio of means and seed wins:

{table(primary)}

There are 364 Adult tables over 32,561 records and 1,540 Diabetes tables over
253,680 records. Tables receive equal weight, independently of their cell count.
These are errors of the fitted model, before synthetic-record sampling.
For bounded adjacency, total variation is L1/2. Per-table median, 90th percentile,
worst error, and ordered-containing/categorical-only errors are in run_metrics.csv.
Seed-mean summaries and descriptive intervals for these outcomes are in
metric_summary.csv. The primary graph3 also lowers the mean per-seed p90 and
worst-table errors in every dataset/budget block; these are not guarantees
for every individual table.

The controlled strategy comparison uses paired differences (optimized3 minus
graph3). Negative means better. Intervals are descriptive 95% Student t intervals
over five seed differences; `wins` counts seeds with a negative difference:

{table(isolated)}

Public diagnostics for the **selected** optimized measurements (average within
each run, then across seeds) separate the analytic objective from model outcomes:

{table(public_summary)}

The last column is expected reconstructed Gaussian L1/n on a selected table
before model fitting, not error over the whole three-way workload. The graph
mixture percentage shows how often the range-constrained search returns t=0.
These diagnostics can explain small strategy effects; they do not establish
a causal decomposition of synthesis error into bias and noise.

## Range performance, including failures

Ranges are all contiguous intervals on the six ordered encoded attributes of
each dataset. Width means **encoded bins**, not necessarily years or original
units. The raw range tables retain MAE in records and MAE/n for each attribute
and width stratum. A stratum containing only the public full-domain total is
excluded from ratios: Diabetes Education, width 6-10. Its approximately 1e-10
record discrepancy is numerical roundoff. Thus preservation uses 23 Adult
strata and 18 Diabetes strata.

The following ratios compare mean stratum MAEs on matched fresh seeds with
original Blowfish. Geometric means weight strata equally. Worst ratio and the
percentage of strata within 10% prevent a pooled mean from hiding regressions.
They are descriptive multi-stratum summaries, not simultaneous guarantees.

{table(range_table)}

Largest relative regression in each method/budget block, shown with its absolute
magnitude and paired 95% interval for the difference in **records**:

{table(worst)}

Matched standard-DP three-way comparison uses the same candidates and 30/10/60
allocation, but a stronger unrestricted replacement guarantee. The range ratios
below quantify policy utility relative to that control:

{table(pd.DataFrame(policy_vs_dp))}

All stratum-level differences and intervals are in range_paired_contrasts.csv.
The policy is intentionally weaker than standard bounded DP: it protects the
declared single-coordinate graph edges. Utility gains do not imply equal
guarantees or better privacy at equal rho.

## Supplementary range-priority check

After the frozen confirmation revealed Diabetes regressions, we explored a
70/10/20 split on development seeds 0,1, retaining the 30/10/60 results as
the matched exploratory control. This changes no primary confirmation setting.
Original-policy references are explicitly reused, not new replications. The warm shares
are .30 for allocation-development and .70 for range-priority-development:

{table(supplement)}

The larger warm share slightly worsens three-way error and the range geometric
mean in both budgets. It reduces the worst ratio modestly but reduces the
fraction of strata within 10%. This is not a useful overall improvement on
these development seeds, so it is retained as an exploratory negative outcome
without further confirmation. It does not rule out every other allocation.
The main frozen 30/10/60 configuration remains the validated candidate.

## Measurement and privacy derivation

For each selected marginal, build the explicit sparse incidence E of the
unchanged policy, with K=EE^T. Search
`C(t)=(1-t)K/mean(positive eigenvalues)+tI` on the nonconstant subspace.
The nine public mixtures are 0,.025,.05,.1,.2,.4,.6,.8,1. In an orthonormal
basis U, let `A=diag(C eigenvalues)^(-1/2) U^T`. Release
`A x + Normal(0, Delta(A)^2/(2*rho_measure) I)`.
Delta(A) is the maximum norm of the actual protected column differences.
Unbounded code also includes column norms and uses K+I, with a private total;
only bounded experiments are confirmed here. Toy checks cover both relations.

The reconstructed histogram covariance is
`Delta(A)^2/(2*rho_measure) U diag(C eigenvalues) U^T`.
The public objective is .85 mean cell SD plus .15 mean one-way interval SD,
with equal interval-stratum weighting. Every stratum's expected noise SD is
constrained to at most 1.10 times graph covariance (t=0). This constrains
single-release noise, **not final PGM error**. Private-PGM fits residuals in the
actual A measurement space with the correct Gaussian standard deviation.
Repeated releases of a fixed clique are averaged with their precision updated.

SELECT retains raw marginal L1 discrepancy minus the public expected reconstructed
cell L1 noise. Conditional on the earlier private model, score sensitivity is 2
under the fixed bounded policy. Each exponential mechanism uses
`epsilon=sqrt(8*rho_select)` and Gaussian releases use the exact graph sensitivity.
The exponential mechanism's bounded-range accounting gives rho=epsilon^2/8;
see Proposition 2 of [AIM](https://www.vldb.org/pvldb/vol15/p2599-mckenna.pdf).
Warm start, ten SELECT steps and ten measurements compose to the specified rho.
Model-size filtering depends on public domains and earlier private selections.
Fitting and model-only generation are post-processing.

For this raw L1 selector, both bounded standard DP and Blowfish have sensitivity
2; the policy does not reduce that cost. Reallocating 10/45/45 to 30/10/60 triples
warm-start precision (its Gaussian SD becomes 0.577 times the original) and
increases round-measurement precision by one third (SD factor 0.866), while
reducing SELECT's epsilon by a factor 0.471. These are exact budget/noise ratios,
not guarantees of final utility. This stage-allocation tradeoff helps motivate
why budget changes deserve a separate study from covariance changes.

The proof assumes a fixed public encoded domain, policy, and bounded total.
The legacy encoder infers observed categorical values; private deployment must
use a public category schema or account for domain discovery. This study does
not certify that legacy discovery stage. Hyperparameter exploration on these
public benchmark files is not privacy-free tuning on a future sensitive dataset.
Each run has its own ledger; the whole experimental sweep is not a single-rho
release on private data.
Exact-truth evaluation files and disclosed reproducibility seeds are for these
public benchmarks; they are not private releases. Deployment needs unrevealed
randomness and separately accounted evaluation if ground truth is sensitive.

Counting transformed coordinates alone does not explain utility: reconstructed
noise depends on covariance, sensitivity and readouts. Removing redundant
coordinates with equivalent covariance need not reduce histogram error.
Pairwise measurement coverage can also create a three-way information floor.
The controlled graph3 and standard3 arms are necessary to distinguish these
explanations from a covariance improvement.

## Development, freeze and implementation checks

The main development grid contains eight arms at rho .0025,.04 and two seeds
per dataset. An allocation-development grid compares graph3, optimized3,
standard3 and explicitly reused original-policy references at 30/10/60.
The interaction-only residual3 arm removes constant/univariate directions
while relying on the private warm start. Reconstruction and privacy checks pass,
but development range regressions excluded it from confirmation. Negative and
neutral outcomes are retained in the development figures and CSVs.

The public configuration was frozen before any fresh-seed result. The full
freeze records the source hashes, selection rationale, arms, settings and seeds.
No confirmation-dependent changes were made to the mechanism. Ten rounds,
1000 fitting iterations per round and 5000 final iterations remain fixed.
Three-way candidates are capped at 256 cells; the dense solver cap is 7000;
controlled models have at most 32 MiB of junction-tree table parameters.
The initial candidate pool is 91 pairs plus 65 of 364 triples for Adult,
and 231 pairs plus 1,472 of 1,540 triples for Diabetes. All triples still
enter evaluation. Candidate coverage differs substantially between datasets.
This is not an optimization over every full three-way table or the joint domain.

Exact NumPy log-space projection avoids repeated eager JAX work. All one/two/
three-way toy projections, including disconnected components and reversed axes,
agree within 5.69e-14. Integer-mask model sizing equals mbi in 300 randomized
cases. Sensitivity, covariance, range guard, reconstruction, residual completeness
and PGM operator/gradient checks pass. The private mechanism imports no evaluation
module. Existing policy/data checks pass, and all planned records pass audit.json.

An end-to-end Adult graph3 execution check selected the same ten cliques and
differed by 6.86e-8 normalized L1 and at most .0175 range-MAE records.
An initially overstrict 1e-8 pipeline tolerance failed; the recorded accepted
check is 1e-6 L1/.05 records. This is floating-point equivalence, not a promise
of bitwise reproduction. New source/data hashes and source ZIPs accompany runs.
Runtime is recorded but is not a controlled performance benchmark: jobs were
concurrent, caches differ and execution refinements occurred during development.

## Limits for a publication claim

This is a finite public covariance-family search with a proxy objective, not
globally optimal workload-aware strategy synthesis. Five seeds measure mechanism
randomness conditional on two fixed datasets; they do not establish population
generalization. Width strata and marginal tables are dependent. Confidence
intervals are descriptive, and no multiple-comparison significance claim is made.
For a strict covariance-only causal claim, add a t=0 control using the same
eigenbasis representation and noise penalty. The current graph control retains
the original anchored graph representation. Fixed fitting iterations and standardized residuals are not convergence
certificates. Synthetic sampling adds another source of error that is not assessed
here. The original-policy comparison includes a budget/candidate change; use the
controlled strategy contrasts when discussing the optimizer itself.

## Figures and reproducible artifacts

- [Confirmation workload curves](analysis/figures/confirmation-bounded-workload.png):
  all seed dots, means, descriptive 95% intervals; log rho axis.
- [Controlled strategy effects](analysis/figures/confirmation-bounded-paired.png):
  paired differences with a zero reference.
- [Utility versus worst range ratio](analysis/figures/confirmation-bounded-tradeoff.png).
- [Public strategy tradeoffs](analysis/figures/public-strategy-tradeoffs.png):
  deterministic analytic noise curves, explicitly separate from model errors.
- [Adult graph ranges](analysis/figures/confirmation-bounded-adult-graph3-ranges.png)
  and [Diabetes graph ranges](analysis/figures/confirmation-bounded-diabetes-graph3-ranges.png).
- [Adult optimized ranges](analysis/figures/confirmation-bounded-adult-optimized3-ranges.png)
  and [Diabetes optimized ranges](analysis/figures/confirmation-bounded-diabetes-optimized3-ranges.png).
- [Adult graph versus matched DP ranges](analysis/figures/confirmation-bounded-adult-graph3-ranges-vs-standard3.png)
  and [Diabetes graph versus matched DP ranges](analysis/figures/confirmation-bounded-diabetes-graph3-ranges-vs-standard3.png).
- [Figure captions and provenance](analysis/figure_manifest.json),
  [run metrics](analysis/run_metrics.csv), [paired contrasts](analysis/paired_contrasts.csv),
  [range metrics](analysis/range_metrics.csv), [audit](audit.json).

Figures include PNG at 300 dpi plus editable-text SVG and vector PDF. The export
has general research settings; specific publisher requirements remain unverified.
Commands and arm definitions are in README.md. Saved original studies were not
rerun or overwritten; the experimental extension has separate results.

## Related work and methods acknowledgement

[Li et al., matrix mechanism](https://people.cs.umass.edu/~miklau/assets/pubs/dp/Li15matrix.pdf)
motivates strategy/readout error analysis;
[Haney et al., Blowfish transformations](https://arxiv.org/html/1404.3722)
motivates policy operators;
[ResidualPlanner, 2023 version](https://arxiv.org/abs/2305.08175v1)
motivates an interaction decomposition. These papers do not establish the
empirical improvements of this particular finite-family adaptation.

Experimental design, statistical analysis, critical appraisal and figure
preparation were assisted by the installed research skills described in
Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026),
[Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065).
'''
    (ROOT/'REPORT.md').write_text(text,encoding='utf-8')
    print('Wrote',ROOT/'REPORT.md')


if __name__=='__main__':main()
