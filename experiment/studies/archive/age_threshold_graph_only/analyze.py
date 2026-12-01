"""Matched range/histogram/age-three-way figures for the age-only theta=1 policy."""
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

ROOT=Path('experiment/studies/archive/age_threshold_graph_only')
ARMS=('standard_dp','threshold_graph')
LABELS=dict(standard_dp='Standard DP',threshold_graph='Threshold graph (theta=1)')
COLORS=dict(standard_dp='#0072B2',threshold_graph='#D55E00')
MARKERS=dict(standard_dp='o',threshold_graph='s')
METRICS=('age_range_mae_records','age_histogram_mae_records','three_way_age_l1',
         'three_way_all_l1','age_range_multi_bin_mae_records')


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def interval(values):
    values=np.asarray(values,dtype=float)
    mean=float(values.mean())
    half=float(t.ppf(.975,len(values)-1)*values.std(ddof=1)/np.sqrt(len(values)))
    return mean,mean-half,mean+half


def main():
    rows,queries,bins,widths=[],[],[],[]
    documents,hashes,comparison_maxima={},{},{}
    for dataset in ('adult','diabetes'):
        path=ROOT/'results'/(dataset+'.json')
        doc=json.loads(path.read_text())
        documents[dataset]=doc
        hashes[str(path)]=digest(path)
        expected={(rho,seed,arm) for rho in [.0025,.01,.04] for seed in range(10,15) for arm in ARMS}
        actual={(r['rho'],r['seed'],r['arm']) for r in doc['runs']}
        assert expected==actual and len(doc['runs'])==30,'incomplete/duplicated run grid'
        assert doc['theta']==1 and doc['settings']==documents['adult']['settings']
        for source,expected_hash in doc['source_sha256'].items():assert digest(source)==expected_hash,source
        assert digest(Path('dataset')/(dataset+'.csv'))==doc['dataset_sha256']
        assert digest(doc['baseline']['path'])==doc['baseline']['sha256']
        baseline=json.loads(Path(doc['baseline']['path']).read_text())
        for shared_metric in ('age_histogram_mae_records','three_way_age_l1'):
            comparison_maxima[(dataset,shared_metric)]=max(r[shared_metric] for r in baseline['runs'])
        lookup={(r['rho'],r['seed'],r['arm']):r for r in baseline['runs']}
        k=len(doc['age_bins'])
        for r in doc['runs']:
            assert np.isfinite([r[m] for m in METRICS]).all()
            assert len(r['selected'])==10
            if r['arm']=='standard_dp':
                original=lookup[(r['rho'],r['seed'],'standard_dp')]
                # Prove the plotted DP data are the exact previously fitted controls.
                for key in ('age_histogram_true','age_histogram_estimated','three_way_tables',
                            'selected','diagnostics','age_histogram_mae_records','three_way_age_l1'):
                    assert r[key]==original[key],key+' DP reuse mismatch'
                assert r['reused_from']['sha256']==doc['baseline']['sha256']
            else:assert 'reused_from' not in r
            np.testing.assert_allclose(r['diagnostics']['privacy_ledger']['total'],r['rho'])
            np.testing.assert_allclose(sum(r['age_histogram_true']),doc['rows'])
            np.testing.assert_allclose(sum(r['age_histogram_estimated']),doc['rows'],atol=1e-5)
            q=r['age_range_queries']
            assert len(q)==k*(k+1)//2
            np.testing.assert_allclose(np.mean([x['absolute_error'] for x in q]),r['age_range_mae_records'])
            np.testing.assert_allclose(np.mean([x['absolute_error'] for x in q if x['width_bins']==1]),r['age_histogram_mae_records'])
            full=[x for x in q if x['width_bins']==k]
            assert len(full)==1 and full[0]['absolute_error']<1e-5
            tables=r['three_way_tables']
            np.testing.assert_allclose(np.mean([x['l1'] for x in tables if x['age_included']]),r['three_way_age_l1'])
            rows.append(dict(dataset=dataset,rho=r['rho'],seed=r['seed'],arm=r['arm'],
                             reused_dp=r['arm']=='standard_dp',**{m:r[m] for m in METRICS}))
            queries.extend(dict(dataset=dataset,rho=r['rho'],seed=r['seed'],arm=r['arm'],**x) for x in q)
            widths.extend(dict(dataset=dataset,rho=r['rho'],seed=r['seed'],arm=r['arm'],
                               stratum=key,mae_records=value) for key,value in r['age_range_by_width'].items())
            bins.extend(dict(dataset=dataset,rho=r['rho'],seed=r['seed'],arm=r['arm'],**bounds,
                             true=x,estimated=y,absolute_error=abs(x-y))
                        for bounds,x,y in zip(doc['age_bins'],r['age_histogram_true'],r['age_histogram_estimated']))
    out=ROOT/'analysis';out.mkdir(exist_ok=True)
    frame=pd.DataFrame(rows).sort_values(['dataset','rho','seed','arm'])
    frame.to_csv(out/'run_metrics.csv',index=False)
    pd.DataFrame(queries).to_csv(out/'range_query_errors.csv',index=False)
    pd.DataFrame(bins).to_csv(out/'age_bin_errors.csv',index=False)
    width_frame=pd.DataFrame(widths)
    width_frame.to_csv(out/'range_width_errors.csv',index=False)
    width_summary=width_frame.groupby(['dataset','rho','arm','stratum'],as_index=False).mae_records.mean()
    width_summary.to_csv(out/'range_width_summary.csv',index=False)
    summary=[]
    for (dataset,rho,arm),g in frame.groupby(['dataset','rho','arm']):
        for metric in METRICS:
            mean,lo,hi=interval(g[metric])
            summary.append(dict(dataset=dataset,rho=rho,arm=arm,metric=metric,n=len(g),
                                mean=mean,sd=g[metric].std(ddof=1),ci95_low=lo,ci95_high=hi))
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
    paired=[]
    for (dataset,rho),g in frame.groupby(['dataset','rho']):
        bf=g[g.arm=='threshold_graph'].set_index('seed').sort_index()
        dp=g[g.arm=='standard_dp'].set_index('seed').sort_index()
        assert bf.index.equals(dp.index)
        for metric in METRICS:
            mean,lo,hi=interval(bf[metric]-dp[metric])
            pct,plo,phi=interval(100*(bf[metric]-dp[metric])/dp[metric])
            paired.append(dict(dataset=dataset,rho=rho,metric=metric,n=len(bf),dp_mean=dp[metric].mean(),
                threshold_mean=bf[metric].mean(),ratio_of_means=bf[metric].mean()/dp[metric].mean(),
                mean_paired_difference=mean,ci95_low=lo,ci95_high=hi,
                mean_paired_percent_change=pct,percent_ci95_low=plo,percent_ci95_high=phi,
                threshold_better_seeds=int((bf[metric]<dp[metric]).sum())))
    paired=pd.DataFrame(paired)
    paired.to_csv(out/'paired_contrasts.csv',index=False)

    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,3,figsize=(13.5,7.5),layout='constrained')
    titles=('Age-range MAE','Fine age-histogram MAE','Age-containing three-way error')
    for row,dataset in enumerate(('adult','diabetes')):
        for col,(metric,title) in enumerate(zip(METRICS[:3],titles)):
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
            if col>0:maximum=max(maximum,comparison_maxima[(dataset,metric)])
            ax.set_ylim(0,maximum*1.14)
            ax.grid(alpha=.2)
            if row==0 and col==0:ax.legend(fontsize=8)
    fig.suptitle('Age distance-threshold policy\nProtection between adjacent age bins (θ = 1)',fontsize=13)
    figures=[]
    for extension in ('png','svg','pdf'):
        path=out/('theta1-age-errors.'+extension)
        fig.savefig(path,dpi=300,facecolor='white');figures.append(path)
    plt.close(fig)
    from PIL import Image
    with Image.open(figures[0]) as raster:assert raster.size==(4050,2250)

    report='''# Age-only theta=1 distance-threshold results

User-selected policy: theta=1 encoded age bin on both Adult and Diabetes; all other attributes have complete coordinate graphs. Adjacent encoded bins are protected substitutions. Theta is not measured in years.

This figure uses the same six-panel layout and graph3/standard3 settings as the preceding graph-only partition experiment. It replaces partition-count MAE with age-range MAE. All 30 new threshold-policy fits completed, and the 30 existing matched standard-DP fits were reused after verifying source/data hashes, settings, age-bin encodings, true histograms and seed/budget grid. DP results are the exact same fitted observations as in the partition comparison, not independent new fits.

The original optimized_aim.run(optimized=False,three_way=True), policy.graph and pgm.fit are unchanged. No custom marginal oracle, covariance optimization, exact range totals or group constraints are used. Fitting receives noisy observations and bounded-public N. Settings: ten rounds, 1000 iterations per fit, 5000 final, two-way plus three-way candidates <=256 cells, 32 MiB model cap, 30/10/60 budget split. Full datasets; rho .0025,.01,.04 and five paired seeds10-14.

Adult keeps the same 17 age cells as the partition experiment: 15-17,18-19,20-24,...,90-94. Diabetes keeps its 13 bands18-24,25-29,...,75-79,80+. Therefore theta=1 denotes neighboring bin indices, not a fixed number of chronological years. The Adult split at18 is retained to keep comparisons matched across the two policy experiments.

## Metric definitions

- Age-range MAE: uniform average absolute count error across every contiguous age-bin interval (153 Adult queries and91 Diabetes queries), including single-bin queries and the full-domain query. N is public, so the full-domain error is roundoff. Queries, rather than range-width strata, receive equal weight.
- Fine age-histogram MAE: mean absolute count error across individual encoded age bins; this equals the width-one range-query mean.
- Age-containing three-way error: mean of sum(abs(fitted-truth))/N over all three-way tables containing age (78 Adult tables,210 Diabetes tables).
- All-three-way normalized L1 and multi-bin-only range MAE are supplementary. No sampled synthetic records are evaluated.

## Mean fitted-model errors

Means over five algorithm seeds; lower is better. Count errors are in records.

| Dataset | rho | Arm | Age-range MAE | Fine-age MAE | Age-three-way L1 | All-three-way L1 |
|---|---:|---|---:|---:|---:|---:|
'''
    for (dataset,rho,arm),g in frame.groupby(['dataset','rho','arm'],sort=True):
        values=g[list(METRICS)].mean()
        report+=f'| {dataset.title()} | {rho:g} | {LABELS[arm]} | {values.iloc[0]:.4f} | {values.iloc[1]:.4f} | {values.iloc[2]:.6f} | {values.iloc[3]:.6f} |\n'
    report+='\n## Paired contrasts\n\nThreshold minus DP; negative favors threshold. Descriptive 95% Student t intervals use the five paired algorithm seeds, without multiplicity adjustment. Intervals and marginal cells are correlated readouts and are not additional independent replicates. Similar means or intervals including zero do not prove equivalence.\n\n| Dataset | rho | Metric | Ratio of means | Mean difference | 95% interval | Seeds favoring threshold |\n|---|---:|---|---:|---:|---|---:|\n'
    for p in paired.itertuples():
        report+=f'| {p.dataset.title()} | {p.rho:g} | {p.metric} | {p.ratio_of_means:.4f} | {p.mean_paired_difference:+.6f} | [{p.ci95_low:+.6f}, {p.ci95_high:+.6f}] | {p.threshold_better_seeds}/5 |\n'
    report+='\n## Range-width breakdown\n\nMean absolute errors in records; widths are encoded bins, not years. These use the original width strata.\n\n| Dataset | rho | Width | DP MAE | Threshold MAE |\n|---|---:|---|---:|---:|\n'
    pivot=width_summary.pivot(index=['dataset','rho','stratum'],columns='arm',values='mae_records')
    for (dataset,rho,stratum),row in pivot.iterrows():
        report+=f"| {dataset.title()} | {rho:g} | {stratum} | {row['standard_dp']:.4f} | {row['threshold_graph']:.4f} |\n"
    report+='''
## Scope and provenance

These results are for an age-only policy, unlike older threshold sweeps that relaxed multiple attributes. The threshold policy protects only single-coordinate substitutions on the declared graph, whereas the standard-DP comparator protects arbitrary bounded row substitutions. Do not describe the guarantees as identical. This is the repository's fixed-round AIM-style pipeline, not a new full upstream AIM benchmark. The settings/seeds were selected to match previous experiments; this is exploratory evidence, not independent confirmation of a tuned method or universal utility guarantees.

For the fine-age and age-three-way panels, the y-axis extends to at least the corresponding partition figure limit; it expands only if necessary to show all new observations. This keeps the shared metrics visually comparable without clipping results.

Every raw result records the original mechanism source hashes and baseline-result provenance. Each plotted DP row is checked against the original saved DP fit. The new theta1 policy uses the original connected transform without changing graph algebra. All original mechanism files, partition results and figures are preserved.

## Artifacts and reproduction

- [Six-panel figure](analysis/theta1-age-errors.png), [PDF](analysis/theta1-age-errors.pdf), [SVG](analysis/theta1-age-errors.svg).
- [Run metrics](analysis/run_metrics.csv), [summary](analysis/summary.csv), [paired contrasts](analysis/paired_contrasts.csv).
- [Individual range queries](analysis/range_query_errors.csv), [width summary](analysis/range_width_summary.csv), [age-bin errors](analysis/age_bin_errors.csv).
- Raw results: results/adult.json and results/diabetes.json; executed sources are archived beside them. Baseline paths and SHA-256 hashes identify the reused controls.
- [Protocol](PROTOCOL.md), [runner](run.py), [evaluation](evaluation.py), [analysis](analyze.py), [checks](validation.json).

Run from the repository root: .venv/Scripts/python.exe -m experiment.studies.archive.age_threshold_graph_only.run --check; then run that module with --dataset adult and --dataset diabetes, using separate BLOWFISH_JAX_CACHE paths; finally run .venv/Scripts/python.exe -m experiment.studies.archive.age_threshold_graph_only.analyze. Existing result documents resume only with unchanged metadata.

Procedural guidance: experimental-design, statistical-analysis and scientific-visualization skills. Kassis et al. (2026), Scientific Agent Skills, arXiv:2609.00065. This credits procedural guidance, not mechanism authorship or validation of these findings.
'''
    (ROOT/'RESULT.md').write_text(report,encoding='utf-8')
    manifest=dict(plot_observations=len(frame),new_threshold_fits=30,reused_dp_fits=30,
        result_sha256=hashes,sources_data_and_baselines_verified=True,
        analysis_sha256=digest(__file__),figure_sha256={str(p):digest(p) for p in figures},
        figure_caption='Adult and Diabetes; age-range, fine age-histogram and age-containing three-way error. Theta1 age-only policy. Dots are five paired seeds and lines are means. DP fits reused from the partition study.',
        shared_metric_axes='at least the preceding partition figure y-limits; expanded only for additional observations',
        range_definition='mean absolute error over all contiguous encoded-age intervals',
        uncertainty='descriptive paired 95% Student t intervals across five algorithm seeds',
        dpi=300,png_size=[4050,2250])
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(frame.groupby(['dataset','rho','arm'])[list(METRICS)].mean().to_string())
    print(paired[paired.metric.isin(METRICS[:3])].to_string(index=False))


if __name__=='__main__':main()
