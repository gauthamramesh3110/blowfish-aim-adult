"""Analyze only complete, freshly fitted graph-only partition results."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

ROOT = Path('experiment/studies/archive/age_partition_graph_only')
ARMS = ('standard_dp','partition_graph')
LABELS = dict(standard_dp='Standard DP',partition_graph='Partition graph')
COLORS = dict(standard_dp='#0072B2',partition_graph='#D55E00')
MARKERS = dict(standard_dp='o',partition_graph='s')
METRICS = ('partition_mae_records','age_histogram_mae_records','three_way_age_l1','three_way_all_l1')


def interval(values):
    values=np.asarray(values,dtype=float)
    mean=float(values.mean())
    half=float(t.ppf(.975,len(values)-1)*values.std(ddof=1)/np.sqrt(len(values)))
    return mean,mean-half,mean+half


def main():
    rows, groups, bins, documents, fingerprints = [],[],[],{},{}
    for dataset in ('adult','diabetes'):
        path=ROOT/'results'/(dataset+'.json')
        doc=json.loads(path.read_text(encoding='utf-8'))
        documents[dataset]=doc
        fingerprints[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        expected={(rho,seed,arm) for rho in doc['rhos'] for seed in doc['seeds'] for arm in ARMS}
        actual={(r['rho'],r['seed'],r['arm']) for r in doc['runs']}
        assert expected==actual and len(expected)==len(doc['runs']), 'incomplete/duplicated run grid'
        assert doc['rhos']==[.0025,.01,.04] and doc['seeds']==[10,11,12,13,14]
        for source,digest in doc['source_sha256'].items():
            assert hashlib.sha256(Path(source).read_bytes()).hexdigest()==digest, source+' changed'
        assert hashlib.sha256((Path('dataset')/(dataset+'.csv')).read_bytes()).hexdigest()==doc['dataset_sha256']
        assert doc['settings']==documents['adult']['settings']
        for r in doc['runs']:
            assert len(r['selected'])==10
            np.testing.assert_allclose(r['diagnostics']['privacy_ledger']['total'],r['rho'])
            counts=r['partition_counts']
            np.testing.assert_allclose(sum(x['estimated'] for x in counts),doc['rows'],atol=1e-5)
            assert np.isfinite([r[m] for m in METRICS]).all()
            # Check evaluation aggregations independently of runner scalar fields.
            occupied=[x for x in counts if x['domain_present']]
            np.testing.assert_allclose(np.mean([x['absolute_error'] for x in occupied]),r['partition_mae_records'])
            np.testing.assert_allclose(np.mean(np.abs(np.array(r['age_histogram_true'])-
                                                      np.array(r['age_histogram_estimated']))),r['age_histogram_mae_records'])
            tables=r['three_way_tables']
            np.testing.assert_allclose(np.mean([x['l1'] for x in tables]),r['three_way_all_l1'])
            np.testing.assert_allclose(np.mean([x['l1'] for x in tables if x['age_included']]),r['three_way_age_l1'])
            rows.append(dict(dataset=dataset,rho=r['rho'],seed=r['seed'],arm=r['arm'],seconds=r['seconds'],
                             **{m:r[m] for m in METRICS}))
            groups.extend(dict(dataset=dataset,rho=r['rho'],seed=r['seed'],arm=r['arm'],**item) for item in counts)
            bins.extend(dict(dataset=dataset,rho=r['rho'],seed=r['seed'],arm=r['arm'],**bounds,
                             true=x,estimated=y,absolute_error=abs(x-y))
                        for bounds,x,y in zip(doc['age_bins'],r['age_histogram_true'],r['age_histogram_estimated']))
    out=ROOT/'analysis'; out.mkdir(exist_ok=True)
    frame=pd.DataFrame(rows).sort_values(['dataset','rho','seed','arm'])
    frame.to_csv(out/'run_metrics.csv',index=False)
    group_frame=pd.DataFrame(groups)
    group_frame.to_csv(out/'partition_counts.csv',index=False)
    pd.DataFrame(bins).to_csv(out/'age_bin_errors.csv',index=False)
    group_summary=group_frame.groupby(['dataset','rho','group','arm','true','domain_present'],as_index=False).absolute_error.mean()
    group_summary.to_csv(out/'partition_summary.csv',index=False)
    summary=[]
    for (dataset,rho,arm),g in frame.groupby(['dataset','rho','arm']):
        for metric in METRICS:
            mean,lo,hi=interval(g[metric])
            summary.append(dict(dataset=dataset,rho=rho,arm=arm,metric=metric,n=len(g),
                                mean=mean,sd=g[metric].std(ddof=1),ci95_low=lo,ci95_high=hi))
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
    paired=[]
    for (dataset,rho),g in frame.groupby(['dataset','rho']):
        bf=g[g.arm=='partition_graph'].set_index('seed').sort_index()
        dp=g[g.arm=='standard_dp'].set_index('seed').sort_index()
        assert bf.index.equals(dp.index)
        for metric in METRICS:
            mean,lo,hi=interval(bf[metric]-dp[metric])
            pct,plo,phi=interval(100*(bf[metric]-dp[metric])/dp[metric])
            paired.append(dict(dataset=dataset,rho=rho,metric=metric,n=len(bf),
                dp_mean=dp[metric].mean(),partition_mean=bf[metric].mean(),
                ratio_of_means=bf[metric].mean()/dp[metric].mean(),
                mean_paired_difference=mean,ci95_low=lo,ci95_high=hi,
                mean_paired_percent_change=pct,percent_ci95_low=plo,percent_ci95_high=phi,
                partition_better_seeds=int((bf[metric]<dp[metric]).sum())))
    paired=pd.DataFrame(paired)
    paired.to_csv(out/'paired_contrasts.csv',index=False)

    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,3,figsize=(13.5,7.5),layout='constrained')
    titles=('Partition-count MAE','Fine age-histogram MAE','Age-containing three-way error')
    figure_metrics=METRICS[:3]
    for row,dataset in enumerate(('adult','diabetes')):
        for col,(metric,title) in enumerate(zip(figure_metrics,titles)):
            ax=axes[row,col]
            for arm in ARMS:
                data=frame[(frame.dataset==dataset)&(frame.arm==arm)]
                means=data.groupby('rho')[metric].mean().sort_index()
                ax.scatter(data.rho,data[metric],s=19,alpha=.45,color=COLORS[arm],marker=MARKERS[arm])
                ax.plot(means.index,means.values,color=COLORS[arm],marker=MARKERS[arm],label=LABELS[arm],linewidth=1.6)
            ax.set(xscale='log',xlabel='zCDP budget rho',ylabel='Records' if col<2 else 'Mean normalized L1',
                   title=dataset.title()+' / '+title)
            ax.set_xticks([.0025,.01,.04],['0.0025','0.01','0.04'])
            ax.xaxis.set_minor_formatter(NullFormatter())
            maximum=float(frame[frame.dataset==dataset][metric].max())
            ax.set_ylim(-.025*maximum if col==0 else 0, maximum*1.14)
            ax.grid(alpha=.2)
            if row==0 and col==0:
                ax.legend(fontsize=9)
    fig.suptitle('Age partition policy\nProtection within age groups: 0–1, 2–12, 13–17, 18–39, 40–64, 65+',fontsize=13)
    figures=[]
    for extension in ('png','svg','pdf'):
        path=out/('graph-only-partition-errors.'+extension)
        fig.savefig(path,dpi=300,facecolor='white'); figures.append(path)
    plt.close(fig)
    from PIL import Image
    with Image.open(figures[0]) as raster:
        assert raster.size==(4050,2250)
    report='''# Age partition graph only: original pipeline results

This is the corrected experiment requested by the user. It supplies only a public partition policy graph to the existing graph3 pipeline. It does not use the previous constrained age_partition fitter or supply exact group totals. Every transformed coordinate, including component anchor coordinates, receives Gaussian noise. The ordinary Private-PGM fitter receives only these noisy observations and the bounded-public dataset size.

All 60 new fits completed: Adult and Diabetes; rho .0025, .01, .04; paired seeds 10-14; standard DP and partition graph. Original experiment.mechanism.optimized_aim.run is used with optimized=False and three_way=True, unchanged selection, Gaussian measurements and pgm.fit. Settings match the earlier graph3/standard3 comparison: 30/10/60 budget split, ten rounds, 1000 iterations per fit, 5000 final, 32 MiB cap, all two-ways plus three-ways <=256 cells. No covariance optimization. Exact executed sources and source hashes accompany the raw results.

The only numerical extension to the original graph solver is one anchor per connected component instead of one global anchor. This is necessary to invert P_G P_G.T for a disconnected policy and preserves all marginal directions. It does not supply actual totals: the component anchor queries are noised like all other query coordinates. The mathematical check confirmed connected-case parity, full reconstruction, exact edge sensitivity, noisy anchors, and ordinary unconstrained fitting. In a toy example true group totals [21,99] fitted as [21.68936114,98.31063886], showing that totals are not enforced.

Approved age groups: infant 0-1, child 2-12, teenage 13-17, young adult 18-39, middle age 40-64, senior 65+. Complete age edges within group; none across. Other attributes retain full coordinate graphs. Adult splits its original 15-19 bin at 18 in both arms; all other encoding is unchanged. Diabetes retains its 13 CDC age codes. Absent groups are displayed but excluded from mean group errors. The partition coordinate policy is not relabeled as arbitrary-record standard DP.

## Mean fitted-model errors

Lower is better. Count metrics are mean absolute error in records. Three-way metrics are mean normalized L1. Values are means across five algorithm seeds, not measurement-only calculations or sampled CSV errors.

| Dataset | rho | Arm | Partition-count MAE | Fine-age MAE | Age-three-way L1 | All-three-way L1 |
|---|---:|---|---:|---:|---:|---:|
'''
    for (dataset,rho,arm),g in frame.groupby(['dataset','rho','arm'],sort=True):
        values=g[list(METRICS)].mean()
        report+=f'| {dataset.title()} | {rho:g} | {LABELS[arm]} | {values.iloc[0]:.4f} | {values.iloc[1]:.4f} | {values.iloc[2]:.6f} | {values.iloc[3]:.6f} |\n'
    report+='\n## Paired contrasts\n\nChanges are partition minus DP; negative favors partition. Intervals are descriptive 95% Student t intervals over five paired algorithm seeds, without multiplicity adjustment. They characterize algorithm randomness on these fixed datasets, not population uncertainty.\n\n| Dataset | rho | Metric | Ratio of means | Mean difference | 95% interval | Seeds favoring partition |\n|---|---:|---|---:|---:|---|---:|\n'
    for p in paired.itertuples():
        report+=f'| {p.dataset.title()} | {p.rho:g} | {p.metric} | {p.ratio_of_means:.4f} | {p.mean_paired_difference:+.6f} | [{p.ci95_low:+.6f}, {p.ci95_high:+.6f}] | {p.partition_better_seeds}/5 |\n'
    report+='\n## Each occupied partition\n\nMean absolute count error in records. Infant/child groups are absent on Adult; infant/child/teenage groups are absent on Diabetes.\n\n| Dataset | rho | Group | True count | DP MAE | Partition MAE |\n|---|---:|---|---:|---:|---:|\n'
    pivot=group_summary[group_summary.domain_present].pivot(index=['dataset','rho','group','true'],columns='arm',values='absolute_error')
    for (dataset,rho,group,truth),row in pivot.iterrows():
        report+=f"| {dataset.title()} | {rho:g} | {group.replace('_',' ')} | {truth:.0f} | {row['standard_dp']:.4f} | {row['partition_graph']:.4f} |\n"
    report+='''
## Why the graph alone can improve partition totals

For a single marginal reconstructed from its noisy transformed measurements, x_hat = P_G (Q_G x + z) = x + P_G z. Summing over a whole connected age group cancels every internal edge column of P_G and retains only that group's anchor noise. Thus the group count is noisy, but its error does not accumulate noise from every fine age bin independently. Individual age-bin counts still contain internal-edge noise. This explains why coarse partition totals can improve much more than fine bins under this representation, without any exact-total constraint. The fitted model combines multiple noisy measurements and positivity/public-N information, so its realized errors also depend on selection and fitting.

## Interpretation boundaries

These are measurements of the actual fitted models, with evaluation after the mechanism returns. Group-count errors are not forced to zero. Similar average three-way errors are not a formal equivalence or universal preservation guarantee. No new mechanism tuning was based on these runs. This exploratory correction uses settings/seeds chosen to match earlier threshold experiments. Because Adult's boundary-aligned encoding differs from the old threshold figure, old numerical results should not be treated as a matched threshold arm here. Standard DP was freshly rerun on the same encoding as partition Blowfish.

## Artifacts and reproduction

- [Figure](analysis/graph-only-partition-errors.png), [PDF](analysis/graph-only-partition-errors.pdf), [SVG](analysis/graph-only-partition-errors.svg).
- [Run metrics](analysis/run_metrics.csv), [summary](analysis/summary.csv), [paired contrasts](analysis/paired_contrasts.csv), [all partition counts](analysis/partition_counts.csv), [partition summary](analysis/partition_summary.csv), [age-bin errors](analysis/age_bin_errors.csv).
- Raw runs: results/adult.json and results/diabetes.json. Original mechanism sources and protocol are archived alongside each raw document; fingerprints are verified by analysis.
- [Protocol](PROTOCOL.md), [runner](run.py), [analysis code](analyze.py).

From the repository root, use .venv/Scripts/python.exe -m experiment.studies.archive.age_partition_graph_only.run --check; run the same module with --dataset adult and --dataset diabetes, each with its own BLOWFISH_JAX_CACHE; then run .venv/Scripts/python.exe -m experiment.studies.archive.age_partition_graph_only.analyze. All original mechanism files and previous study results remain intact.

Procedural guidance: experimental-design, statistical-analysis, scientific-visualization. Kassis et al. (2026), Scientific Agent Skills, arXiv:2609.00065. This acknowledges workflow guidance, not mechanism authorship or validation.
'''
    (ROOT/'RESULT.md').write_text(report,encoding='utf-8')
    manifest=dict(complete_runs=len(frame),run_sha256=fingerprints,source_and_data_verified=True,
        analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        figures={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in figures},
        uncertainty='descriptive paired 95% t intervals across five algorithm seeds',
        figure_caption='Age partition policy: protection within age groups 0-1, 2-12, 13-17, 18-39, 40-64, 65+. Adult and Diabetes; three metrics across three budgets. Dots are five seeds and lines are means.',
        dpi=300,png_size=[4050,2250])
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(frame.groupby(['dataset','rho','arm'])[list(METRICS)].mean().to_string())
    print(paired.to_string(index=False))


if __name__=='__main__':
    main()
