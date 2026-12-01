"""Age-only theta=1 graph3 fits matched to the preceding partition experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import zipfile

import jax
import numpy as np
import pandas as pd
from experiment.mechanism import optimized_aim, pgm, policy, projection
from experiment.mechanism.data import Domain
from experiment.studies.archive.age_partition_graph_only import run as matched
from experiment.studies.archive.age_threshold_graph_only.evaluation import range_metrics

ROOT=Path('experiment/studies/archive/age_threshold_graph_only')
SETTINGS=dict(matched.SETTINGS)
ARMS=('standard_dp','threshold_graph')
RHOS=[.0025,.01,.04]
SEEDS=[10,11,12,13,14]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,doc):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(doc,indent=2)+'\n',encoding='utf-8')
    temporary.replace(path)


def evaluate(true,model,domain,age,age_bins):
    projector=projection.Projector(model,domain)
    actual,estimated=true.marginal((age,)).ravel(),projector((age,)).ravel()
    tables=[dict(clique=list(cl),age_included=age in cl,
                 l1=float(np.abs(true.marginal(cl)-projector(cl)).sum()/true.total))
            for cl in domain.three_way()]
    return dict(age_histogram_mae_records=float(np.abs(estimated-actual).mean()),
                age_histogram_l1=float(np.abs(estimated-actual).sum()/true.total),
                age_histogram_true=actual.tolist(),age_histogram_estimated=estimated.tolist(),
                three_way_age_l1=float(np.mean([r['l1'] for r in tables if r['age_included']])),
                three_way_all_l1=float(np.mean([r['l1'] for r in tables])),three_way_tables=tables,
                **range_metrics(actual,estimated,age_bins))


def verified_baseline(dataset,true,domain,age_bins):
    path=matched.ROOT/'results'/(dataset+'.json')
    doc=json.loads(path.read_text(encoding='utf-8'))
    assert doc['rhos']==RHOS and doc['seeds']==SEEDS and doc['settings']==SETTINGS
    assert doc['domain']==dict(zip(domain.names,domain.sizes)) and doc['age_bins']==age_bins
    assert doc['rows']==int(true.total)
    assert doc['dataset_sha256']==digest(Path('dataset')/(dataset+'.csv'))
    for source,expected in doc['source_sha256'].items():
        assert digest(source)==expected,source+' changed since DP controls were fitted'
    selected=[r for r in doc['runs'] if r['arm']=='standard_dp']
    assert {(r['rho'],r['seed']) for r in selected}=={(rho,seed) for rho in RHOS for seed in SEEDS}
    assert len(selected)==15
    actual=true.marginal(('age' if dataset=='adult' else 'Age',)).ravel()
    baseline_hash=digest(path)
    rows=[]
    keys=('rho','seed','arm','age_histogram_mae_records','age_histogram_l1',
          'age_histogram_true','age_histogram_estimated','three_way_age_l1','three_way_all_l1',
          'three_way_tables','seconds','selected','diagnostics')
    for r in selected:
        np.testing.assert_allclose(r['age_histogram_true'],actual,atol=1e-9)
        row={key:r[key] for key in keys}
        row.update(range_metrics(r['age_histogram_true'],r['age_histogram_estimated'],age_bins))
        row['reused_from']=dict(path=str(path),sha256=baseline_hash,rho=r['rho'],seed=r['seed'],arm='standard_dp')
        rows.append(row)
    return dict(path=str(path),sha256=baseline_hash,verified=True),rows


def checks():
    actual=np.array([3.,6.,4.]); estimated=np.array([2.,8.,3.])
    result=range_metrics(actual,estimated,[dict(lo=a,hi=a) for a in range(3)])
    brute=[]
    for lo in range(3):
        for hi in range(lo+1,4):
            brute.append(abs(estimated[lo:hi].sum()-actual[lo:hi].sum()))
    np.testing.assert_allclose([q['absolute_error'] for q in result['age_range_queries']],brute)
    np.testing.assert_allclose(result['age_range_mae_records'],1.)
    np.testing.assert_allclose(result['age_range_multi_bin_mae_records'],2/3)
    # Verify actual protected substitutions: adjacent age codes, complete category graph.
    domain=Domain('toy',('age','category'),(5,3))
    graph=policy.graph(domain.names,domain,{'age':1},'bounded')
    assert graph.edges.shape==(15,27)
    source=graph.edges.indices[graph.edges.indptr[:-1]]
    target=graph.edges.indices[graph.edges.indptr[:-1]+1]
    i,j=np.array(np.unravel_index(source,(5,3))),np.array(np.unravel_index(target,(5,3)))
    age_change=i[0]!=j[0]
    assert np.all(np.abs(i[0,age_change]-j[0,age_change])==1)
    assert np.all(i[1,age_change]==j[1,age_change])
    assert np.all(i[0,~age_change]==j[0,~age_change])
    Q=graph.P_G.T@graph.inverse
    np.testing.assert_allclose(graph.P_G@Q,np.eye(15),atol=1e-11)
    np.testing.assert_allclose(np.linalg.norm(Q@graph.edges.toarray(),axis=0).max(),graph.sensitivity,atol=1e-11)
    from mbi import Factor
    x=np.arange(1,16,dtype=float).reshape(5,3)
    factor=Factor(pgm.mbi_domain(domain),x)
    np.testing.assert_allclose(np.asarray(pgm.policy_query(graph)(factor)),graph.transform(x),atol=1e-9)
    outcomes=dict(range_cumsum_vs_brute_force=True,theta_one_adjacent_edges=True,
                  full_category_edges=True,exact_right_inverse=True,exact_sensitivity=True,
                  jax_query_parity=True,source_sha256=digest(__file__))
    save(ROOT/'validation.json',outcomes)
    print('PASS range evaluation, theta=1 edges, non-age full edges, right inverse, exact sensitivity and JAX query',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',choices=('adult','diabetes'))
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if args.check:
        checks();return
    true,domain,age,unused_labels,age_bins=matched.load(args.dataset)
    baseline,rows=verified_baseline(args.dataset,true,domain,age_bins)
    source_paths=matched.SOURCES+(str(matched.ROOT/'run.py'),str(ROOT/'run.py'),
                                 str(ROOT/'evaluation.py'),str(ROOT/'PROTOCOL.md'))
    sources={p:digest(p) for p in source_paths}
    path=ROOT/'results'/(args.dataset+'.json')
    document=dict(study='age_threshold_graph_only',dataset=args.dataset,rows=int(true.total),
        domain=dict(zip(domain.names,domain.sizes)),age_bins=age_bins,theta=1,thresholds={age:1},
        policy='bounded single-coordinate substitutions; adjacent age bins only, other attributes complete',
        theta_units='encoded age-bin index distance, not years',
        mechanism='unchanged optimized_aim.run(optimized=False,three_way=True), original policy.graph and pgm.fit',
        fitting_information='only noisy observations and bounded-public N; no exact range or group constraints',
        rhos=RHOS,seeds=SEEDS,arms=list(ARMS),settings=SETTINGS,baseline=baseline,
        new_policy_fits=15,reused_dp_fits=15,source_sha256=sources,
        dataset_sha256=digest(Path('dataset')/(args.dataset+'.csv')),
        environment=dict(python=platform.python_version(),jax=jax.__version__,numpy=np.__version__,
                         pandas=pd.__version__,platform=platform.platform()),
        range_definition='uniform mean absolute error across every contiguous encoded-age interval, including width one and the full domain',
        sampling='none; fitted-model errors',runs=rows)
    if path.exists():
        old=json.loads(path.read_text())
        assert {k:v for k,v in old.items() if k!='runs'}=={k:v for k,v in document.items() if k!='runs'},'resume metadata mismatch'
        document=old
    else:
        save(path,document)
        with zipfile.ZipFile(path.with_suffix('.source.zip'),'w',zipfile.ZIP_DEFLATED) as archive:
            for source in source_paths:archive.write(source,source)
    complete={(r['rho'],r['seed'],r['arm']) for r in document['runs']}
    for rho in RHOS:
        for seed in SEEDS:
            if (rho,seed,'threshold_graph') in complete:continue
            print('START',args.dataset,rho,seed,'threshold_graph',flush=True)
            started=time.perf_counter()
            model,selected,diagnostics=optimized_aim.run(true,domain,{age:1},rho,seed,
                relation='bounded',measurement='policy',**SETTINGS)
            outcome=evaluate(true,model,domain,age,age_bins)
            document['runs'].append(dict(rho=rho,seed=seed,arm='threshold_graph',**outcome,
                seconds=time.perf_counter()-started,selected=[list(cl) for cl in selected],diagnostics=diagnostics))
            save(path,document)
            print('DONE',args.dataset,rho,seed,'rangeMAE',outcome['age_range_mae_records'],
                  'ageMAE',outcome['age_histogram_mae_records'],'age3',outcome['three_way_age_l1'],
                  'seconds',time.perf_counter()-started,flush=True)
            del model
            jax.clear_caches()
    assert sources=={p:digest(p) for p in source_paths}
    assert digest(baseline['path'])==baseline['sha256']
    print('COMPLETE',path,flush=True)


if __name__=='__main__':main()
