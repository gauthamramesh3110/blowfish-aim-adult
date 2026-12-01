"""Postprocessing audit: reconstruct saved releases and continue a saved fit."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import jax.numpy as jnp
import numpy as np
from mbi import CliqueVector, Factor

from experiment.mechanism import aim, adaptive_aim, pgm, policy, projection, smooth_aim
from experiment.evaluation.smooth_aim import evaluate
from .run import ROOT, ARMS, THRESHOLDS, case_path, load, save


def reconstruct(saved, true, domain):
    case=saved['case']
    rho=case['rho'];kind=case['arm']
    rng=np.random.default_rng(case['seed'])
    measurements={}
    plans={}
    def query(cl):
        if cl not in plans:
            plans[cl]=(None if kind=='haney' else smooth_aim.plan(
                cl,domain,tuple(THRESHOLDS.items()),kind,true.total))
        return (policy.graph(cl,domain,THRESHOLDS,'bounded') if kind=='haney' else plans[cl].query)
    def release(cl,sigma):
        q=query(cl)
        exact=q.transform(true.marginal(cl))
        values=exact+rng.normal(0,sigma,exact.shape)
        if cl in measurements:
            adaptive_aim.merge(measurements[cl],values,sigma)
        else:
            measurements[cl]=aim.Measurement(values,sigma,q)
    nominal=.90*rho/(16*len(domain.names))
    for cl in domain.one_way():
        q=query(cl)
        sensitivity=(q.sensitivity if kind=='haney' else plans[cl].sensitivity)
        sigma=(sensitivity*(1/np.sqrt(2*nominal)) if kind=='haney'
               else sensitivity/np.sqrt(2*nominal))
        release(cl,sigma)
    for row in saved['outcome']['rounds']:
        # Generator.choice(..., p=...) consumes one scalar uniform draw.
        rng.random()
        release(tuple(row['clique']),row['measurement_stddev'])
    scoped=list(measurements.items())
    if kind!='haney':
        for cl in measurements:
            chosen=plans[cl]
            if chosen.prior is not None:
                scoped.append((cl,aim.Measurement(np.zeros(chosen.prior.matrix.shape[0]),
                                                 chosen.tau,chosen.prior)))
    return scoped,measurements,plans


def objective(model, scoped, domain):
    projector=projection.Projector(model,domain)
    return sum(float(np.square((state.graph.transform(projector(cl))-state.values)/state.stddev).sum())
               for cl,state in scoped)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm',choices=ARMS,required=True)
    parser.add_argument('--iters',type=int,default=5000)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    path=case_path(.01,10,args.arm)
    saved=json.loads(path.read_text())
    true,domain=load()
    scoped,measurements,plans=reconstruct(saved,true,domain)
    model_path=Path(saved['outcome']['model_path'])
    archive=np.load(model_path,allow_pickle=False)
    cliques=[tuple(cl) for cl in json.loads(str(archive['cliques']))]
    md=pgm.mbi_domain(domain)
    potentials=CliqueVector(md,cliques,{cl:Factor(md.project(cl),jnp.asarray(archive[f'potential_{i}']))
                                      for i,cl in enumerate(cliques)})
    started=time.perf_counter()
    model=pgm.fit_scoped(scoped,true.total,0,domain,potentials=potentials)
    np.testing.assert_allclose(projection.Projector(model,domain)(('age',)).ravel(),
        saved['outcome']['metrics']['age_histogram'],rtol=1e-6,atol=1e-5)
    before=objective(model,scoped,domain)
    if args.arm!='haney':
        expected=saved['outcome']['final_measurement_loss']+saved['outcome']['final_prior_loss']
        np.testing.assert_allclose(before,expected,rtol=1e-6,atol=1e-4)
    print('Replay verified:',args.arm,'objective=',before,flush=True)
    if args.verify_only:
        return
    extended=pgm.fit_scoped(scoped,true.total,args.iters,domain,potentials=model.potentials)
    after=objective(extended,scoped,domain)
    metrics=evaluate(true,projection.Projector(extended,domain),domain)
    outcome=dict(arm=args.arm,rho=.01,seed=10,additional_final_iterations=args.iters,
        release_replay_verified=True,no_new_measurements=True,
        original_objective=before,extended_objective=after,
        relative_objective_decrease=(before-after)/before,
        original_metrics=saved['outcome']['metrics'],extended_metrics=metrics,
        model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
        audit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        seconds=time.perf_counter()-started)
    assert after<=before*(1+1e-5),'extended fit raised objective materially'
    save(ROOT/'results/convergence'/f'{args.arm}.json',outcome)
    print('DONE convergence audit',args.arm,'objective change',(before-after)/before,
          'cell',metrics['cell_error'],'age range',metrics['age_range_rmse'],flush=True)


if __name__=='__main__':
    main()

