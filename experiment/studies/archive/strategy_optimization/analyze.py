"""Seed-level summaries and honest figures from saved strategy experiments."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd
from scipy.stats import t


ROOT = Path('experiment/studies/archive/strategy_optimization')
COLORS = {'standard': '#666666', 'standard3': '#E69F00', 'residual3':'#882255', 'policy': '#0072B2', 'graph2': '#56B4E9',
          'optimized2': '#D55E00', 'graph3': '#009E73', 'optimized3': '#CC79A7'}
MARKERS = {'standard': 'x', 'standard3':'P', 'residual3':'*', 'policy': 'o', 'graph2': 's',
           'optimized2': 'D', 'graph3': '^', 'optimized3': 'v'}
LABELS = {'standard':'DP: two-way', 'standard3':'DP: two + three-way',
          'policy':'Original Blowfish: two-way', 'graph2':'Blowfish graph: two-way control',
          'graph3':'Blowfish graph: two + three-way', 'optimized2':'Blowfish optimized: two-way',
          'optimized3':'Blowfish optimized: two + three-way',
          'residual3':'Blowfish residual: two + three-way'}
WIDTHS = {'1-2':(1,2), '3-5':(3,5), '6-10':(6,10),
          '11-20':(11,20), '>20':(21,np.inf)}


def interval(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    if len(values) < 2:
        return mean, np.nan, np.nan
    half = float(t.ppf(.975, len(values)-1) * values.std(ddof=1) / np.sqrt(len(values)))
    return mean, mean-half, mean+half


def save(fig, directory, name, caption, manifests):
    for extension in ('png', 'svg', 'pdf'):
        fig.savefig(directory / f'{name}.{extension}', dpi=300, facecolor='white')
    plt.close(fig)
    manifests[name] = {'caption': caption, 'formats': ['png','svg','pdf'],
                       'dpi': 300, 'missing': 'missing observations are not connected',
                       'uncertainty': '95% t intervals across seeds; descriptive; small n'}


def main(args):
    files = [path for dataset in ('adult','diabetes')
             for path in (ROOT/dataset/'results').glob('*.json')]
    rows, range_rows, strategy_rows = [], [], []
    for path in files:
        document = json.loads(path.read_text())
        if document['phase'] not in args.phases:continue
        for row in document['runs']:
            key = {'dataset': document['dataset'], 'phase': document['phase'],
                   'rho': row['rho'], 'seed': row['seed'], 'arm': row['arm'],
                   'relation': row['relation']}
            rows.append({**key, **{k: row[k] for k in ['workload_error','workload_tv',
                'three_way_median','three_way_p90','three_way_worst','three_way_ordered',
                'three_way_categorical','mechanism_seconds','total_seconds',
                'unique_cliques','three_way_selections']}})
            ledger=row['diagnostics']['privacy_ledger']
            rows[-1].update({'warm_share':ledger['warm']/row['rho'],
                            'selection_share':ledger['select']/row['rho'],
                            'measurement_share':ledger['measure']/row['rho'],
                            'source_document':str(path)})
            diagnostic=row['diagnostics']
            rows[-1].update({name:diagnostic.get(name,np.nan) for name in
                ('fit_standardized_residual_mean_square','measurement_dimensions')})
            rows[-1]['max_model_mb_observed']=max((r['model_mb'] for r in diagnostic.get('rounds',[])),default=np.nan)
            for name, strata in row['range_error'].items():
                for width, error in strata.items():
                    size=document['domain'][name]
                    lo,hi=WIDTHS[width]
                    count=sum(size-w+1 for w in range(1,size+1) if lo<=w<=hi)
                    nontrivial=sum(size-w+1 for w in range(1,size) if lo<=w<=hi)
                    range_rows.append({**key, 'attribute': name, 'width': width,
                                       'mae': error, 'normalized_mae': error/document['rows'],
                                       'interval_count':count,
                                       'nontrivial_interval_count':nontrivial,
                                       'informative':row['relation']!='bounded' or nontrivial>0})
            for selection in row['diagnostics'].get('rounds', []):
                strategy_rows.append({**key, **{k:v for k,v in selection.items() if k!='clique'},
                                      'clique': ' x '.join(selection['clique'])})
    if not rows:
        raise ValueError('no completed runs for requested phases')
    frame, ranges = pd.DataFrame(rows), pd.DataFrame(range_rows)
    if frame.duplicated(['dataset','phase','relation','rho','seed','arm']).any():
        raise ValueError('duplicate seed runs: do not count repeated records as replicates')
    out = ROOT/'analysis'
    out.mkdir(parents=True, exist_ok=True)
    figure_dir = out/'figures'
    figure_dir.mkdir(exist_ok=True)
    frame.to_csv(out/'run_metrics.csv', index=False)
    ranges.to_csv(out/'range_metrics.csv', index=False)
    pd.DataFrame(strategy_rows).to_csv(out/'strategy_metrics.csv', index=False)
    summary, metric_summary = [], []
    group = ['dataset','phase','relation','rho','arm']
    for key, subset in frame.groupby(group):
        mean, lo, hi = interval(subset.workload_error)
        summary.append({**dict(zip(group,key)), 'n':len(subset),
                        'mean_l1':mean,'ci95_low':lo,'ci95_high':hi,
                        'sd_l1':subset.workload_error.std(ddof=1),
                        'mean_runtime_seconds':subset.total_seconds.mean()})
        for metric in ('workload_error','workload_tv','three_way_median','three_way_p90',
                       'three_way_worst','three_way_ordered','three_way_categorical'):
            observed=subset[metric].dropna()
            if observed.empty:continue
            value,lower,upper=interval(observed)
            metric_summary.append({**dict(zip(group,key)), 'metric':metric,'n':len(observed),
                'mean':value,'sd':observed.std(ddof=1),'ci95_low':lower,'ci95_high':upper})
    pd.DataFrame(summary).to_csv(out/'summary.csv', index=False)
    pd.DataFrame(metric_summary).to_csv(out/'metric_summary.csv',index=False)
    contrasts = []
    pairing = ['dataset','phase','relation','rho','seed']
    for arm, reference in [('optimized2','graph2'),('optimized3','graph3'),
                           ('optimized2','policy'),('optimized3','policy'),
                           ('graph3','policy'),
                           ('graph3','graph2'),('optimized3','optimized2'),
                           ('optimized2','standard'),('optimized3','standard'),
                           ('optimized3','standard3'),('graph3','standard3'),
                           ('residual3','graph3'),('residual3','policy'),
                           ('residual3','standard3')]:
        a = frame[frame.arm==arm]
        b = frame[frame.arm==reference]
        merged = a.merge(b, on=pairing, suffixes=('_arm','_reference'))
        for key, subset in merged.groupby(pairing[:-1]):
            difference = subset.workload_error_arm-subset.workload_error_reference
            mean, lo, hi = interval(difference)
            contrasts.append({**dict(zip(pairing[:-1],key)), 'arm':arm,'reference':reference,
                              'n':len(subset), 'mean_difference':mean,
                              'ci95_low':lo,'ci95_high':hi,
                              'ratio_of_means':subset.workload_error_arm.mean()/subset.workload_error_reference.mean(),
                              'wins':int((difference<0).sum())})
    pd.DataFrame(contrasts).to_csv(out/'paired_contrasts.csv',index=False)
    range_summary = ranges.groupby(group+['attribute','width']).agg(
        mae=('mae','mean'), n=('seed','size'), mae_sd=('mae','std')).reset_index()
    range_summary.to_csv(out/'range_summary.csv',index=False)
    range_pairs=[]
    for arm in ('graph3','optimized3','residual3','standard3'):
        for reference in ('policy','standard3'):
            if arm==reference:continue
            paired=ranges[ranges.arm==arm].merge(ranges[ranges.arm==reference],
                on=group[:-1]+['seed','attribute','width'],suffixes=('_a','_b'))
            for key,subset in paired.groupby(group[:-1]+['attribute','width']):
                mean,lo,hi=interval(subset.mae_a-subset.mae_b)
                informative=bool(subset.informative_a.iloc[0])
                range_pairs.append({**dict(zip(group[:-1]+['attribute','width'],key)),
                    'arm':arm,'reference':reference,'n':len(subset),
                    'mean_mae_arm':subset.mae_a.mean(),
                    'mean_mae_reference':subset.mae_b.mean(),
                    'mean_difference_records':mean,'ci95_low':lo,'ci95_high':hi,
                    'informative':informative,
                    'ratio_of_means':subset.mae_a.mean()/subset.mae_b.mean() if informative else np.nan})
    pd.DataFrame(range_pairs).to_csv(out/'range_paired_contrasts.csv',index=False)
    tradeoff = []
    for arm in ('graph2','graph3','optimized2','optimized3','residual3'):
        a=ranges[(ranges.arm==arm)&ranges.informative]
        b=ranges[(ranges.arm=='policy')&ranges.informative]
        matched=a.merge(b,on=group[:-1]+['seed','attribute','width'],suffixes=('_a','_b'))
        merged=matched.groupby(group[:-1]+['attribute','width']).agg(
            mae_a=('mae_a','mean'),mae_b=('mae_b','mean')).reset_index()
        for key, subset in merged.groupby(group[:-1]):
            ratios=subset.mae_a/subset.mae_b
            tradeoff.append({**dict(zip(group[:-1],key)), 'arm':arm,'reference':'policy',
                             'range_strata':len(ratios),
                             'range_worst_ratio':float(ratios.max()),
                             'range_median_ratio':float(ratios.median()),
                             'range_geomean_ratio':float(np.exp(np.log(ratios).mean())),
                             'range_fraction_within_10pct':float((ratios<=1.1).mean()),
                             'range_fraction_improved':float((ratios<1).mean())})
    pd.DataFrame(tradeoff).to_csv(out/'range_tradeoff.csv',index=False)
    manifests = {}
    plt.rcParams.update({'font.size':9, 'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42, 'svg.fonttype':'none'})
    for phase in sorted(frame.phase.unique()):
        data = frame[frame.phase==phase]
        for relation in sorted(data.relation.unique()):
            selected = data[data.relation==relation]
            datasets=[d for d in ('adult','diabetes') if d in selected.dataset.values]
            fig,axes=plt.subplots(1,len(datasets),figsize=(5.5*len(datasets),4.5),squeeze=False,layout='constrained')
            pair_count=0
            for ax,dataset in zip(axes[0],datasets):
                ax.axhline(0,color='black',linewidth=.8)
                offset=0
                labels=[]
                for arm,reference in [('optimized2','graph2'),('optimized3','graph3')]:
                    a=selected[(selected.dataset==dataset)&(selected.arm==arm)]
                    b=selected[(selected.dataset==dataset)&(selected.arm==reference)]
                    pairs=a.merge(b,on=pairing,suffixes=('_a','_b'))
                    for budget,subset in pairs.groupby('rho'):
                        difference=subset.workload_error_a-subset.workload_error_b
                        mean,lo,hi=interval(difference)
                        jitter=np.linspace(-.08,.08,len(difference))
                        ax.scatter(offset+jitter,difference,color=COLORS[arm],marker=MARKERS[arm],s=25)
                        ax.scatter([offset],[mean],color='black',marker='_',s=180)
                        if np.isfinite(lo):ax.vlines(offset,lo,hi,color='black')
                        labels.append(f'{arm}\nvs {reference}\n{budget:g}')
                        offset+=1
                        pair_count+=len(difference)
                ax.set(xticks=range(len(labels)),xticklabels=labels,
                       ylabel='Paired L1 difference (optimized - graph)',title=dataset.title())
                ax.tick_params(axis='x',labelsize=7)
                ax.grid(axis='y',alpha=.2)
            fig.suptitle(f'Measurement strategy comparison / {phase} / {relation}')
            if pair_count:save(fig,figure_dir,f'{phase}-{relation}-paired',
                 'Seed-level paired differences against the same candidate pipeline. '
                 'Negative means better. Black marks are means with descriptive 95% t '
                 'intervals when at least two seeds are available. Candidate coverage and '
                 'budgets match; the optimized representation and its noise-score penalty '
                 'also change, so this is not a pure mixture-parameter ablation.',manifests)
            else:plt.close(fig)
            fig,axes=plt.subplots(1,len(datasets),figsize=(5.5*len(datasets),4.7),squeeze=False,layout='constrained')
            trade=pd.DataFrame(tradeoff)
            point_count=0
            for ax,dataset in zip(axes[0],datasets):
                if not trade.empty:
                    td=trade[(trade.dataset==dataset)&(trade.phase==phase)&(trade.relation==relation)]
                    for _,row in td.iterrows():
                        point_count+=1
                        workload=selected[(selected.dataset==dataset)&(selected.arm==row.arm)&
                                          (selected.rho==row.rho)].workload_error.mean()
                        ax.scatter(row.range_worst_ratio,workload,color=COLORS[row.arm],
                                   marker=MARKERS[row.arm],s=55)
                        offset,align=(4,4),'left'
                        if row.arm.startswith('optimized'):
                            offset,align=((-8,20),'right') if row.rho==.01 else ((8,-22),'left')
                        elif row.arm=='residual3':
                            offset,align=(-8,-22),'right'
                        ax.annotate(f'{row.arm}\n{row.rho:g}',(row.range_worst_ratio,workload),
                                    xytext=offset,textcoords='offset points',fontsize=6,
                                    ha=align,arrowprops=dict(arrowstyle='-',lw=.4,color=COLORS[row.arm]))
                ax.axvline(1.1,color='black',linestyle='--',linewidth=.8)
                ax.set(xlabel='Worst final range-stratum MAE ratio vs original policy',
                       ylabel='Mean three-way normalized L1',title=dataset.title())
                ax.grid(alpha=.2)
                ax.margins(x=.12,y=.14)
            fig.suptitle(f'Utility and range preservation / {phase} / {relation}')
            if point_count:save(fig,figure_dir,f'{phase}-{relation}-tradeoff',
                 'Each point is one method/budget using seed means. Lower and left is '
                 'better. Dashed line is 1.10, the final-range evaluation threshold; '
                 'this need not satisfy the surrogate per-measurement guard.',manifests)
            else:plt.close(fig)
            fig, axes = plt.subplots(1,len(datasets),figsize=(6*len(datasets),4.8),squeeze=False,layout='constrained')
            for ax, dataset in zip(axes[0],datasets):
                subset = selected[selected.dataset==dataset]
                for arm in COLORS:
                    arm_rows = subset[subset.arm==arm]
                    if arm_rows.empty: continue
                    budgets=sorted(arm_rows.rho.unique())
                    means,los,his=[],[],[]
                    for budget in budgets:
                        values=arm_rows[arm_rows.rho==budget].workload_error
                        mean,lo,hi=interval(values)
                        means.append(mean);los.append(lo);his.append(hi)
                        ax.scatter(np.repeat(budget,len(values)),values,
                                   color=COLORS[arm],marker=MARKERS[arm],s=12,alpha=.4)
                    ax.plot(budgets,means,color=COLORS[arm],marker=MARKERS[arm],
                            linestyle='--' if arm in ('standard','graph2','graph3') else '-',label=LABELS[arm])
                    if len(arm_rows.seed.unique())>1:
                        ax.fill_between(budgets,los,his,color=COLORS[arm],alpha=.10)
                ax.set(xscale='log',xlabel='zCDP budget rho',ylabel='Mean three-way normalized L1',
                       title=f'{dataset.title()} / {relation} / {phase}\n'
                       f"n={','.join(map(str,sorted(subset.groupby(['rho','arm']).size().unique())))} seeds per arm/budget")
                visible=sorted(selected.rho.unique())
                ax.set_xticks(visible,[f'{v:g}' for v in visible])
                ax.xaxis.set_minor_formatter(NullFormatter())
                ax.grid(alpha=.2)
                ax.legend(fontsize=6.5,ncol=1)
            save(fig,figure_dir,f'{phase}-{relation}-workload',
                 'All three-way tables, equal weighting; dots are seed runs. Lines are means; '
                 'bands are descriptive 95% t intervals, absent for one seed. Log budget axis.',manifests)
            for dataset in datasets:
                rdata=ranges[(ranges.dataset==dataset)&
                      (ranges.phase==phase)&(ranges.relation==relation)]
                comparisons=[(arm,'policy') for arm in ('graph3','optimized2','optimized3','residual3')]
                if phase.endswith('confirmation'):comparisons += [(arm,'standard3') for arm in ('graph3','optimized3')]
                for arm,preferred_reference in comparisons:
                    if preferred_reference=='standard3' and 'standard3' not in rdata.arm.values:continue
                    reference=preferred_reference if preferred_reference in rdata.arm.values else ('graph3' if arm.endswith('3') else 'graph2')
                    budgets=sorted(rdata[rdata.arm==arm].rho.unique())
                    if not budgets:continue
                    fig,axes=plt.subplots(1,len(budgets),figsize=(max(5,4*len(budgets)),6),
                                          squeeze=False,layout='constrained')
                    all_pairs=rdata[rdata.arm==arm].merge(rdata[rdata.arm==reference],
                        on=['rho','seed','attribute','width'],suffixes=('_a','_b'))
                    all_pairs=all_pairs[all_pairs.informative_a]
                    all_means=all_pairs.groupby(['rho','attribute','width']).agg(
                        mae_a=('mae_a','mean'),mae_b=('mae_b','mean'))
                    all_ratios=(all_means.mae_a/all_means.mae_b).to_numpy()
                    finite=all_ratios[np.isfinite(all_ratios)&(all_ratios>0)]
                    shared_limit=max(1.0,float(np.abs(np.log2(finite)).max())) if len(finite) else 1.0
                    for ax,budget in zip(axes[0],budgets):
                        values=rdata[(rdata.arm==arm)&(rdata.rho==budget)].merge(
                            rdata[(rdata.arm==reference)&(rdata.rho==budget)],
                            on=['seed','attribute','width'],suffixes=('_a','_b'))
                        if values.empty:
                            ax.text(.5,.5,'No matched reference',ha='center');continue
                        values=values.groupby(['attribute','width']).agg(
                            mae_a=('mae_a','mean'),mae_b=('mae_b','mean'),
                            informative=('informative_a','all')).reset_index()
                        values['ratio']=np.where(values.informative,values.mae_a/values.mae_b,np.nan)
                        matrix=values.pivot(index='attribute',columns='width',values='ratio')
                        widths=[w for w in ('1-2','3-5','6-10','11-20','>20') if w in matrix.columns]
                        matrix=matrix[widths]
                        logged=np.log2(matrix.to_numpy())
                        limit=shared_limit
                        image=ax.pcolormesh(np.arange(matrix.shape[1]+1)-.5,
                            np.arange(matrix.shape[0]+1)-.5,np.ma.masked_invalid(logged),
                            cmap='RdBu_r',vmin=-limit,vmax=limit,shading='flat',rasterized=False)
                        ax.invert_yaxis()
                        for i,j in np.ndindex(matrix.shape):
                            value=matrix.iloc[i,j]
                            exact=((values.attribute==matrix.index[i])&(values.width==widths[j])&~values.informative).any()
                            text_color='black'
                            if np.isfinite(value):
                                rgb=np.asarray(image.cmap(image.norm(logged[i,j]))[:3])
                                linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
                                luminance=float(linear@np.array([.2126,.7152,.0722]))
                                text_color='black' if (luminance+.05)/.05>=1.05/(luminance+.05) else 'white'
                            ax.text(j,i,'total' if exact else 'NA' if not np.isfinite(value) else f'{value:.2f}',
                                    ha='center',va='center',fontsize=8,
                                    color=text_color)
                        ax.set(xticks=range(len(widths)),xticklabels=widths,
                               yticks=range(len(matrix.index)),yticklabels=matrix.index,
                               xlabel='Interval width (encoded bins)',title=f'rho={budget:g}')
                        fig.colorbar(image,ax=ax,label=f'log2({arm} / {reference})')
                    fig.suptitle(f'{dataset.title()} range MAE ratios / {relation} / {phase}')
                    suffix='-vs-standard3' if reference=='standard3' else ''
                    save(fig,figure_dir,f'{phase}-{relation}-{dataset}-{arm}-ranges{suffix}',
                         'Ratio of mean interval MAE across seeds, by attribute and width; '
                         'lower than 1 is better. Values are annotated; NA means unavailable. '
                         'Total means a stratum containing only the exact public row count, omitted from ratios. '
                         'No pooling across width or attribute. Shared symmetric log2 color scale across budgets.',manifests)
    strategies=pd.DataFrame(strategy_rows)
    if not strategies.empty:
        histogram=strategies[strategies['mix'].notna()]
        diagnostic_phase='confirmation' if 'confirmation' in histogram.phase.values else 'development phases'
        if diagnostic_phase=='confirmation':histogram=histogram[histogram.phase=='confirmation']
        diagnostic_arms=sorted(histogram.arm.unique())
        fig,axes=plt.subplots(len(diagnostic_arms),2,figsize=(10,3.5*len(diagnostic_arms)),
                              squeeze=False,layout='constrained')
        for row_index,arm in enumerate(diagnostic_arms):
            for ax,dataset in zip(axes[row_index],('adult','diabetes')):
                sd=histogram[(histogram.dataset==dataset)&(histogram.arm==arm)]
                counts=sd['mix'].value_counts().sort_index()
                ax.bar(range(len(counts)),counts.to_numpy(),color=COLORS[arm])
                ax.set(xticks=range(len(counts)),xticklabels=[f'{v:g}' for v in counts.index],
                       xlabel='Chosen graph-to-isotropic covariance mixture',
                       ylabel='Number of selected measurements',title=f'{dataset.title()} / {arm}')
        fig.suptitle(f'Measurement strategy diagnostics / {diagnostic_phase}')
        save(fig,figure_dir,'strategy-mixtures',
             f'Counts of selected optimized measurements in {diagnostic_phase}, separately by method; '
             'zero is graph covariance and one isotropic. Counts are diagnostic, not '
             'independent replicates or evidence of statistical significance.',manifests)
    for item in manifests.values():
        item['source_documents']=[str(path) for path in files
            if json.loads(path.read_text())['phase'] in args.phases]
        item['data_tables']=['run_metrics.csv','range_metrics.csv','paired_contrasts.csv',
                             'range_tradeoff.csv','strategy_metrics.csv']
        item['publisher_requirements']='General research export; journal-specific requirements not verified.'
        item['analysis_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out/'figure_manifest.json').write_text(json.dumps(manifests,indent=2)+'\n')
    print(pd.DataFrame(summary).to_string(index=False))
    print('Wrote analysis and figures to',out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phases',nargs='+',default=['smoke','development','confirmation'])
    main(parser.parse_args())
