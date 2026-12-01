"""Analyze the isolated addition of transformed SELECT, preserving old controls."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from experiment.studies.archive.age_threshold_graph_only.evaluation import range_metrics
from experiment.studies.archive.age_threshold_select_transform.run import ROOT,RHOS,SEEDS,ARMS,digest

LABELS=dict(standard_dp='Standard DP',threshold_graph='Blowfish: MEASURE only',select_measure_graph='Blowfish: SELECT + MEASURE')
COLORS=dict(standard_dp='#0072B2',threshold_graph='#D55E00',select_measure_graph='#009E73')
MARKERS=dict(standard_dp='o',threshold_graph='s',select_measure_graph='^')
METRICS=('age_range_mae_records','age_histogram_mae_records','three_way_age_l1','three_way_all_l1','age_range_multi_bin_mae_records')


def interval(values):
    values=np.asarray(values,dtype=float)
    mean=float(values.mean());half=float(t.ppf(.975,len(values)-1)*values.std(ddof=1)/np.sqrt(len(values)))
    return mean,mean-half,mean+half


def main():
    rows,queries,bins,widths,histories=[],[],[],[],[]
    hashes,axis_maxima={},{}
    for dataset in ('adult','diabetes'):
        path=ROOT/'results'/(dataset+'.json');doc=json.loads(path.read_text())
        hashes[str(path)]=digest(path)
        assert len(doc['runs'])==45
        assert {(r['rho'],r['seed'],r['arm']) for r in doc['runs']}=={(rho,seed,arm) for rho in RHOS for seed in SEEDS for arm in ARMS}
        for source,sha in doc['source_sha256'].items():assert digest(source)==sha,source
        assert digest(Path('dataset')/(dataset+'.csv'))==doc['dataset_sha256']
        assert digest(doc['baseline']['path'])==doc['baseline']['sha256']
        old=json.loads(Path(doc['baseline']['path']).read_text())
        control={(r['rho'],r['seed'],r['arm']):r for r in old['runs']}
        partition=json.loads(Path(old['baseline']['path']).read_text())
        for metric in METRICS[:3]:
            source=old['runs'] if metric==METRICS[0] else old['runs']+partition['runs']
            axis_maxima[dataset,metric]=max(r[metric] for r in source)
        for r in doc['runs']:
            assert np.isfinite([r[m] for m in METRICS]).all()
            assert len(r['selected'])==10
            assert abs(sum(r['diagnostics']['privacy_ledger'][key] for key in ('warm','select','measure'))-r['rho'])<1e-12
            np.testing.assert_allclose(sum(r['age_histogram_estimated']),doc['rows'],atol=1e-5)
            recalculated=range_metrics(r['age_histogram_true'],r['age_histogram_estimated'],doc['age_bins'])
            for metric in ('age_range_mae_records','age_range_multi_bin_mae_records'):
                np.testing.assert_allclose(recalculated[metric],r[metric])
            np.testing.assert_allclose(np.mean([q['absolute_error'] for q in r['age_range_queries'] if q['width_bins']==1]),r['age_histogram_mae_records'])
            np.testing.assert_allclose(np.mean([x['l1'] for x in r['three_way_tables'] if x['age_included']]),r['three_way_age_l1'])
            if r['arm'] in ARMS[:2]:
                original=control[r['rho'],r['seed'],r['arm']]
                assert {k:v for k,v in r.items() if k!='reused_from'}=={k:v for k,v in original.items() if k!='reused_from'}
                assert r['reused_from']['sha256']==doc['baseline']['sha256']
            else:
                for h in r['diagnostics']['rounds']:
                    assert h['select_common_l1_sensitivity']>=h['selected_query_l1_sensitivity']>0
                    assert h['transformed_dimensions']>0
            meta=dict(dataset=dataset,rho=r['rho'],seed=r['seed'],arm=r['arm'])
            rows.append(dict(**meta,**{m:r[m] for m in METRICS}))
            queries.extend(dict(**meta,**q) for q in r['age_range_queries'])
            bins.extend(dict(**meta,**bound,true=x,estimated=y,absolute_error=abs(x-y)) for bound,x,y in zip(doc['age_bins'],r['age_histogram_true'],r['age_histogram_estimated']))
            widths.extend(dict(**meta,stratum=k,mae_records=v) for k,v in r['age_range_by_width'].items())
            age='age' if dataset=='adult' else 'Age'
            histories.extend(dict(**meta,**h,age_included=age in h['clique']) for h in r['diagnostics']['rounds'])
    out=ROOT/'analysis';out.mkdir(exist_ok=True)
    frame=pd.DataFrame(rows).sort_values(['dataset','rho','seed','arm'])
    frame.to_csv(out/'run_metrics.csv',index=False)
    pd.DataFrame(queries).to_csv(out/'range_query_errors.csv',index=False)
    pd.DataFrame(bins).to_csv(out/'age_bin_errors.csv',index=False)
    pd.DataFrame(widths).to_csv(out/'range_width_errors.csv',index=False)
    history=pd.DataFrame(histories);history.to_csv(out/'selection_history.csv',index=False)
    selection=history.groupby(['dataset','rho','arm']).agg(age_rounds=('age_included','sum'),total_rounds=('age_included','size')).reset_index()
    selection['age_fraction']=selection.age_rounds/selection.total_rounds
    selection.to_csv(out/'selection_summary.csv',index=False)
    summary=[]
    for (dataset,rho,arm),g in frame.groupby(['dataset','rho','arm']):
        for metric in METRICS:
            mean,lo,hi=interval(g[metric])
            summary.append(dict(dataset=dataset,rho=rho,arm=arm,metric=metric,n=len(g),mean=mean,sd=g[metric].std(ddof=1),ci95_low=lo,ci95_high=hi))
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
    paired=[]
    for (dataset,rho),g in frame.groupby(['dataset','rho']):
        new=g[g.arm==ARMS[2]].set_index('seed').sort_index()
        for comparator in ARMS[:2]:
            control=g[g.arm==comparator].set_index('seed').sort_index()
            assert control.index.equals(new.index)
            for metric in METRICS:
                mean,lo,hi=interval(new[metric]-control[metric])
                paired.append(dict(dataset=dataset,rho=rho,comparator=comparator,metric=metric,n=len(new),
                    control_mean=control[metric].mean(),new_mean=new[metric].mean(),
                    ratio_of_means=new[metric].mean()/control[metric].mean(),
                    mean_paired_difference=mean,ci95_low=lo,ci95_high=hi,
                    new_better_seeds=int((new[metric]<control[metric]).sum())))
    paired=pd.DataFrame(paired);paired.to_csv(out/'paired_contrasts.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,3,figsize=(13.5,7.5),layout='constrained')
    titles=('Age-range MAE','Fine age-histogram MAE','Age-containing three-way error')
    for i,dataset in enumerate(('adult','diabetes')):
        for j,(metric,title) in enumerate(zip(METRICS[:3],titles)):
            ax=axes[i,j]
            for arm in ARMS:
                data=frame[(frame.dataset==dataset)&(frame.arm==arm)]
                means=data.groupby('rho')[metric].mean().sort_index()
                ax.scatter(data.rho,data[metric],s=19,alpha=.42,color=COLORS[arm],marker=MARKERS[arm])
                ax.plot(means.index,means.values,color=COLORS[arm],marker=MARKERS[arm],label=LABELS[arm],
                    linewidth=1.6,linestyle='--' if arm==ARMS[1] else '-')
            ax.set(xscale='log',xlabel='zCDP budget rho',ylabel='Records' if j<2 else 'Mean normalized L1',title=dataset.title()+' / '+title)
            ax.set_xticks(RHOS,['0.0025','0.01','0.04']);ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_ylim(0,max(axis_maxima[dataset,metric],frame[frame.dataset==dataset][metric].max())*1.14)
            ax.grid(alpha=.2)
            if i==0 and j==0:ax.legend(fontsize=7.5)
    fig.suptitle('Age distance-threshold policy: Transformation in SELECT and MEASURE\nProtection between adjacent age bins (\u03b8 = 1)',fontsize=13)
    figures=[]
    for extension in ('png','svg','pdf'):
        path=out/('theta1-select-measure-errors.'+extension);fig.savefig(path,dpi=300,facecolor='white');figures.append(path)
    plt.close(fig)
    from PIL import Image
    with Image.open(figures[0]) as im:assert im.size==(4050,2250)
    report="# Age theta=1: transformation in SELECT and MEASURE\n\nCompleted 30 new fits (15 per dataset); reused 60 matched fits from the previous experiment, with source/data/settings/result hashes verified. The new arm transforms the true-versus-fitted residual with the same Q used for measurement, subtracts expected transformed Gaussian L1 noise, and calibrates the exponential mechanism to the common maximum transformed L1 edge sensitivity. Original measurement, fitting, candidate set, encodings and privacy allocation are unchanged. The preceding two arms and figures remain intact.\n\nAge-only protection between adjacent encoded bins (theta1) on both datasets, other coordinate graphs complete. Adult 17 age bins15-17,18-19,20-24,...,90-94; Diabetes 13 bands18-24,...,80+. Full data. Budgets .0025/.01/.04, seeds10-14, ten rounds, 1000 fitting iterations/5000 final, 32 MiB cap, eligible three-way candidates <=256 cells, warm/selection/measurement shares 30/10/60. No new exact constraints or workload weights. This is the repository's fixed-round AIM-style pipeline.\n\nThe primary range metric averages all 153 Adult or 91 Diabetes contiguous bin intervals, including width-one and the public full-domain total. Fine-age MAE averages individual age-bin count errors. Age-three-way L1 is the mean normalized L1 across every age-containing three-way table. Evaluate fitted models; no synthetic sampling. Dots are all five seed outcomes; lines are means. Axes preserve the previous figure limits unless additional observations require expansion.\n\n## Mean errors\n\nLower is better; range/fine errors in records. Means over five algorithm seeds.\n\n| Dataset | rho | Arm | Range MAE | Fine-age MAE | Age-three-way L1 | All-three-way L1 |\n|---|---:|---|---:|---:|---:|---:|\n"
    for (dataset,rho,arm),g in frame.groupby(['dataset','rho','arm']):
        v=g[list(METRICS)].mean()
        report+=f'| {dataset.title()} | {rho:g} | {LABELS[arm]} | {v.iloc[0]:.4f} | {v.iloc[1]:.4f} | {v.iloc[2]:.6f} | {v.iloc[3]:.6f} |\n'
    report+='\n## Observed outcome\n\nThe new arm has lower mean range and fine-age errors than Standard DP in all six dataset/budget settings. Adding the SELECT transformation to the previous Blowfish arm gives mixed incremental results: range error improves in three settings, fine-age error improves in two (one only negligibly), and age-containing three-way error improves only for Diabetes at rho0.01. All-three-way error is higher than MEASURE only in all six settings. These counts describe observed means, not statistically established effects or general utility guarantees.\n\nPercent change relative to MEASURE only; negative favors SELECT+MEASURE.\n\n| Dataset | rho | Range MAE change | Fine-age MAE change | Age-three-way change |\n|---|---:|---:|---:|---:|\n'
    comparison=paired[paired.comparator=='threshold_graph']
    for (dataset,rho),g in comparison.groupby(['dataset','rho']):
        values=g.set_index('metric').ratio_of_means
        changes=[100*(values[m]-1) for m in METRICS[:3]]
        report+=f'| {dataset.title()} | {rho:g} | {changes[0]:+.2f}% | {changes[1]:+.2f}% | {changes[2]:+.2f}% |\n'
    report+='\n## Paired comparisons\n\nSELECT+MEASURE minus comparator; negative favors the new arm. Descriptive95% Student t intervals use the five matched algorithm seeds, without multiplicity adjustment. They describe algorithm randomness on these fixed datasets. Similarity or intervals including zero do not establish equivalence. These are exploratory comparisons, with no tuning based on these results.\n\n| Dataset | rho | Comparator | Metric | Ratio of means | Mean difference | 95% interval | New better seeds |\n|---|---:|---|---|---:|---:|---|---:|\n'
    for p in paired.itertuples():
        report+=f'| {p.dataset.title()} | {p.rho:g} | {LABELS[p.comparator]} | {p.metric} | {p.ratio_of_means:.4f} | {p.mean_paired_difference:+.6f} | [{p.ci95_low:+.6f}, {p.ci95_high:+.6f}] | {p.new_better_seeds}/5 |\n'
    report+='\n## Selection diagnostics\n\nAge-containing selections across all 50 adaptive rounds in each dataset/budget/arm. These are descriptive mechanism traces, not additional independent replicates or evidence of a causal bottleneck. Public conditional score-sensitivity bounds are in selection_history.csv; private score values are not returned by the mechanism.\n\n'+'| Dataset | rho | Arm | Age rounds | Total rounds | Age fraction |\n|---|---:|---|---:|---:|---:|\n'
    for x in selection.itertuples():
        report+=f'| {x.dataset} | {x.rho:g} | {LABELS[x.arm]} | {x.age_rounds} | {x.total_rounds} | {x.age_fraction:.3f} |\n'
    report+='\n\n## Interpretation and scope\n\nA transformed SELECT score is not guaranteed to improve utility: it changes the error geometry, its expected-noise subtraction and the sensitivity used in randomized selection. The graph transformation supplies a valid score representation, while utility depends on how that representation ranks feasible measurements. This ablation tests that direct choice; it does not establish optimal selection or novelty. Standard DP protects arbitrary bounded row substitutions; the age-only Blowfish arms protect edges in the specified coordinate graph. The guarantees differ. Read numerical comparisons before making utility claims.\n\n## Artifacts\n\n[Figure](analysis/theta1-select-measure-errors.png), [PDF](analysis/theta1-select-measure-errors.pdf), [SVG](analysis/theta1-select-measure-errors.svg). [Run metrics](analysis/run_metrics.csv), [paired contrasts](analysis/paired_contrasts.csv), [summary](analysis/summary.csv), [selection summary](analysis/selection_summary.csv), [protocol](PROTOCOL.md), [checks](validation.json). Raw results and executed source archives are under results/.\n\nReproduce from repository root: run the study module with --check, then --dataset adult and --dataset diabetes using distinct BLOWFISH_JAX_CACHE paths, then run the analyze module. Existing result documents resume only with identical metadata.\n'
    (ROOT/'RESULT.md').write_text(report,encoding='utf-8')
    manifest=dict(new_fits=30,reused_fits=60,observations=90,result_sha256=hashes,
        sources_data_controls_and_recomputed_metrics_verified=True,analysis_sha256=digest(__file__),
        figure_sha256={str(p):digest(p) for p in figures},png_size=[4050,2250],dpi=300,
        caption='Age theta1: SELECT and MEASURE transformed, versus MEASURE only and Standard DP. Five paired seeds; dots individual fits, lines means.',
        uncertainty='paired descriptive 95% Student t intervals; five algorithm seeds; no multiplicity adjustment')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(frame.groupby(['dataset','rho','arm'])[list(METRICS[:4])].mean().to_string())
    print(selection.to_string(index=False))


if __name__=='__main__':main()
