"""Matched theta=1 experiment with transformed SELECT and MEASURE."""
import argparse
import json
from pathlib import Path
import platform
import time
import zipfile
import jax
import numpy as np
from experiment.mechanism import transformed_select_aim as mechanism, policy
from experiment.studies.archive.age_threshold_graph_only import run as previous

ROOT=Path('experiment/studies/archive/age_threshold_select_transform')
RHOS,SEEDS,SETTINGS=previous.RHOS,previous.SEEDS,previous.SETTINGS
ARMS=('standard_dp','threshold_graph','select_measure_graph')
digest,save=previous.digest,previous.save


def baseline(dataset,true,domain,age_bins):
    path=previous.ROOT/'results'/(dataset+'.json')
    doc=json.loads(path.read_text())
    assert doc['rhos']==RHOS and doc['seeds']==SEEDS and doc['settings']==SETTINGS
    assert doc['domain']==dict(zip(domain.names,domain.sizes)) and doc['age_bins']==age_bins
    assert doc['rows']==int(true.total) and doc['theta']==1
    assert doc['dataset_sha256']==digest(Path('dataset')/(dataset+'.csv'))
    for source,expected in doc['source_sha256'].items():assert digest(source)==expected,source
    assert digest(doc['baseline']['path'])==doc['baseline']['sha256']
    assert len(doc['runs'])==30
    assert {(r['rho'],r['seed'],r['arm']) for r in doc['runs']}=={(rho,seed,arm) for rho in RHOS for seed in SEEDS for arm in ARMS[:2]}
    actual=true.marginal(('age' if dataset=='adult' else 'Age',)).ravel()
    rows=[]
    for row in doc['runs']:
        np.testing.assert_allclose(row['age_histogram_true'],actual)
        row=dict(row)
        row['reused_from']=dict(path=str(path),sha256=digest(path),rho=row['rho'],seed=row['seed'],arm=row['arm'])
        rows.append(row)
    return dict(path=str(path),sha256=digest(path),verified=True),rows


def checks():
    comparisons=0
    for shape in ((2,),(5,),(2,3),(4,3),(2,3,4),(3,2,3),(1,4,2)):
        for path_axis in [None]+list(range(len(shape))):
            radii=tuple(1 if j==path_axis else None for j in range(len(shape)))
            graph=policy.PolicyGraph(tuple(map(str,range(len(shape)))),shape,radii,'bounded')
            Q=np.asarray(graph.P_G.T@graph.inverse)
            steps=np.asarray(Q@graph.edges.toarray())
            exact=np.abs(steps).sum(axis=0).max(initial=0)
            bound=mechanism.score_sensitivity(graph,radii)
            assert bound>=exact-1e-9
            np.testing.assert_allclose(bound,exact,rtol=1e-9,atol=1e-9)
            actual=np.arange(graph.cells,dtype=float).reshape(shape)+2
            fitted=np.flip(actual).copy()
            score,noise=mechanism.transformed_score(graph,actual,fitted,3.)
            np.testing.assert_allclose(score+noise,np.abs(Q@(actual-fitted).ravel()).sum())
            np.testing.assert_allclose(noise,np.sqrt(2/np.pi)*3*graph.sensitivity*Q.shape[0])
            for e in range(graph.edges.shape[1]):
                changed=actual+graph.edges[:,[e]].toarray().reshape(shape)
                changed_score,_=mechanism.transformed_score(graph,changed,fitted,3.)
                assert abs(changed_score-score)<=bound+1e-8
            # Entire exponential mechanism over three fixed candidate residuals.
            scores=np.array([score,score/2,0.])
            eps=.7
            for change in (-bound,bound):
                other=scores+np.array([change,-change,0])
                a=eps*scores/(2*bound);b=eps*other/(2*bound)
                from scipy.special import logsumexp
                ratio=(a-logsumexp(a))-(b-logsumexp(b))
                assert np.abs(ratio).max()<=eps+1e-8
            comparisons+=graph.edges.shape[1]
    # Identity-query parity with the preceding raw-cell score and sensitivity2.
    from types import SimpleNamespace
    graph=SimpleNamespace(transform=lambda x:np.asarray(x).ravel(),P_G=np.eye(3),sensitivity=np.sqrt(2))
    score,noise=mechanism.transformed_score(graph,np.array([4,7,3]),np.array([5,4,5]),2.)
    np.testing.assert_allclose(score,6-np.sqrt(2/np.pi)*2*np.sqrt(2)*3)
    for cl in ((0,1),(0,2),(1,2)):
        step=np.eye(3)[cl[0]]-np.eye(3)[cl[1]]
        assert np.abs(step).sum()==2
    save(ROOT/'validation.json',dict(exhaustive_small_graph_edge_comparisons=comparisons,
        symmetry_calibration=True,transformed_score_and_noise=True,neighbor_score_bound=True,
        exponential_mechanism_probability_ratio=True,identity_query_parity=True,
        source_sha256=digest('experiment/mechanism/transformed_select_aim.py')))
    print('PASS exhaustive symmetry calibration, score/noise, neighboring score bounds, EM privacy ratios and identity parity:',comparisons,flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',choices=('adult','diabetes'))
    parser.add_argument('--check',action='store_true');args=parser.parse_args()
    if args.check:checks();return
    true,domain,age,_,age_bins=previous.matched.load(args.dataset)
    control,rows=baseline(args.dataset,true,domain,age_bins)
    source_paths=previous.matched.SOURCES+(str(previous.matched.ROOT/'run.py'),str(previous.ROOT/'run.py'),
        str(previous.ROOT/'evaluation.py'),str(ROOT/'run.py'),str(ROOT/'PROTOCOL.md'),
        'experiment/mechanism/transformed_select_aim.py')
    sources={p:digest(p) for p in source_paths}
    path=ROOT/'results'/(args.dataset+'.json')
    doc=dict(study='age_threshold_select_transform',dataset=args.dataset,rows=int(true.total),
        domain=dict(zip(domain.names,domain.sizes)),age_bins=age_bins,theta=1,thresholds={age:1},
        policy='adjacent age-bin substitutions; other coordinate graphs complete; bounded',
        mechanism='Q_G applied in SELECT residual and MEASURE; common L1 SELECT edge bound',
        rhos=RHOS,seeds=SEEDS,settings=SETTINGS,arms=list(ARMS),baseline=control,
        new_fits=15,reused_fits=30,dataset_sha256=digest(Path('dataset')/(args.dataset+'.csv')),
        source_sha256=sources,environment=dict(python=platform.python_version(),jax=jax.__version__,numpy=np.__version__),runs=rows)
    if path.exists():
        old=json.loads(path.read_text())
        assert {k:v for k,v in old.items() if k!='runs'}=={k:v for k,v in doc.items() if k!='runs'},'resume metadata mismatch'
        doc=old
    else:
        save(path,doc)
        with zipfile.ZipFile(path.with_suffix('.source.zip'),'w',zipfile.ZIP_DEFLATED) as archive:
            for source in source_paths:archive.write(source,source)
    done={(r['rho'],r['seed'],r['arm']) for r in doc['runs']}
    for rho in RHOS:
        for seed in SEEDS:
            if (rho,seed,'select_measure_graph') in done:continue
            print('START',args.dataset,rho,seed,'SELECT+MEASURE',flush=True)
            start=time.perf_counter()
            model,selected,diagnostics=mechanism.run(true,domain,{age:1},rho,seed,
                relation='bounded',measurement='policy',**SETTINGS)
            outcome=previous.evaluate(true,model,domain,age,age_bins)
            doc['runs'].append(dict(rho=rho,seed=seed,arm='select_measure_graph',**outcome,
                seconds=time.perf_counter()-start,selected=[list(cl) for cl in selected],diagnostics=diagnostics))
            save(path,doc)
            print('DONE',args.dataset,rho,seed,'range',outcome['age_range_mae_records'],
                'fine',outcome['age_histogram_mae_records'],'age3',outcome['three_way_age_l1'],
                'seconds',time.perf_counter()-start,flush=True)
            del model
            jax.clear_caches()
    assert sources=={p:digest(p) for p in source_paths}
    assert digest(control['path'])==control['sha256']
    print('COMPLETE',path,flush=True)


if __name__=='__main__':main()
