"""Analyze public strategy noise, separately from empirical synthesis error."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment.mechanism.data import Domain
from experiment.mechanism import strategy

ROOT=Path('experiment/studies/archive/strategy_optimization')


def public_domain(document):
    names=tuple(document['domain'])
    bins=tuple(tuple(document['encoding'][n][k] for k in ('lower','upper','width'))
               if n in document['encoding'] else None for n in names)
    return Domain(document['dataset'],names,tuple(document['domain'].values()),bins)


def main():
    rows,alternatives=[],[]
    documents={}
    for path in ROOT.glob('*/results/confirmation-*.json'):
        doc=json.loads(path.read_text())
        documents[doc['dataset']]=doc
        domain=public_domain(doc)
        for run in doc['runs']:
            if run['arm']!='optimized3':continue
            rho_measure=run['diagnostics']['privacy_ledger']['measure']/doc['settings']['rounds']
            for step in run['diagnostics']['rounds']:
                graph=strategy.optimize(tuple(step['clique']),domain,doc['thresholds'],
                    run['relation'],doc['settings']['range_guard'],doc['settings']['range_weight'])
                assert graph.mix==step['mix']
                baseline=graph.search[0]
                selected=next(a for a in graph.search if a['mix']==graph.mix)
                key={'dataset':doc['dataset'],'rho':run['rho'],'seed':run['seed'],
                     'round':step['round'],'clique':' x '.join(step['clique'])}
                rows.append({**key,'cells':graph.cells,'mix':graph.mix,
                    'surrogate_relative_gain':1-selected['loss']/baseline['loss'],
                    'cell_sd_relative_gain':1-selected['cell_sd_mean']/baseline['cell_sd_mean'],
                    'worst_range_sd_ratio':selected['worst_range_ratio'],
                    'expected_measured_table_l1_noise':np.sqrt(2/np.pi)*graph.cells*selected['cell_sd_mean']/np.sqrt(2*rho_measure)/doc['rows'],
                    'baseline_expected_table_l1_noise':np.sqrt(2/np.pi)*graph.cells*baseline['cell_sd_mean']/np.sqrt(2*rho_measure)/doc['rows']})
                alternatives.extend({**key,**a,'chosen':a['mix']==graph.mix} for a in graph.search)
    out=ROOT/'analysis'
    frame=pd.DataFrame(rows)
    assert not frame.empty
    frame.to_csv(out/'public_strategy_diagnostics.csv',index=False)
    pd.DataFrame(alternatives).to_csv(out/'public_strategy_search.csv',index=False)
    seed_mean=frame.groupby(['dataset','rho','seed']).agg(
        surrogate_gain=('surrogate_relative_gain','mean'),
        cell_sd_gain=('cell_sd_relative_gain','mean'),
        graph_fraction=('mix',lambda v:float((v==0).mean())),
        expected_table_l1_noise=('expected_measured_table_l1_noise','mean')).reset_index()
    seed_mean.to_csv(out/'public_strategy_seed_diagnostics.csv',index=False)
    examples={'adult':[('age','relationship','income'),('marital.status','relationship','sex')],
              'diabetes':[('GenHlth','PhysHlth','DiffWalk'),('PhysActivity','Fruits','Veggies')]}
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    plt.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none'})
    for column,dataset in enumerate(('adult','diabetes')):
        doc=documents[dataset]
        domain=public_domain(doc)
        for row,clique in enumerate(examples[dataset]):
            graph=strategy.optimize(clique,domain,doc['thresholds'],'bounded',
                doc['settings']['range_guard'],doc['settings']['range_weight'])
            records=pd.DataFrame(graph.search)
            ax=axes[row,column]
            ax.plot(records['mix'],records.cell_sd_mean/records.cell_sd_mean.iloc[0],
                    '-o',color='#0072B2',label='Mean cell SD / graph SD',markersize=4)
            if any(n in doc['encoding'] for n in clique):
                ax.plot(records['mix'],records.worst_range_ratio,'-s',color='#D55E00',
                        label='Worst range-stratum SD ratio',markersize=4)
                ax.axhline(doc['settings']['range_guard'],color='black',linestyle='--',
                           linewidth=.8,label='Public range guard (1.10)')
            chosen=records[records['mix']==graph.mix].iloc[0]
            ax.scatter([graph.mix],[chosen.cell_sd_mean/records.cell_sd_mean.iloc[0]],
                       marker='*',s=120,color='black',zorder=4,label=f'Chosen mix {graph.mix:g}')
            ax.set(xlabel='Covariance mixture (0 graph, 1 isotropic)',ylabel='Public noise SD ratio',
                   title=f"{dataset.title()}: {' × '.join(clique)}"+
                   ('\nNo ordered axes; no interval guard' if not any(n in doc['encoding'] for n in clique) else ''))
            ax.grid(alpha=.2)
            ax.legend(fontsize=7,loc='best')
    fig.suptitle('Public strategy tradeoffs: analytic noise, not fitted-model error')
    name='public-strategy-tradeoffs'
    for extension in ('png','svg','pdf'):
        fig.savefig(out/'figures'/f'{name}.{extension}',dpi=300,facecolor='white')
    plt.close(fig)
    manifest=json.loads((out/'figure_manifest.json').read_text())
    manifest[name]={'caption':'Analytic, exactly calibrated Gaussian noise SD ratios for four public three-way domains. '
        'Four illustrative domains are chosen by axis type from the public eligible candidate pool, not for favorable fitted outcomes. '
        'The star minimizes the finite public objective subject to the surrogate guard; it does not predict final model error. '
        'No counts enter these curves. No uncertainty intervals: curves are deterministic public calculations.',
        'formats':['png','svg','pdf'],'dpi':300,'uncertainty':'not applicable: deterministic public calculation',
        'source_documents':[str(p) for p in ROOT.glob('*/results/confirmation-*.json')],
        'data_tables':['public_strategy_search.csv','public_strategy_diagnostics.csv'],
        'publisher_requirements':'General research export; journal-specific requirements not verified.'}
    (out/'figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(seed_mean.groupby(['dataset','rho']).mean(numeric_only=True).to_string())


if __name__=='__main__':main()
