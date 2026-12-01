"""Public, noise-only age-range budget calculation. Reads no records or results.

Run from the repository root:
  .venv/Scripts/python.exe docs/research/age_range_budget_estimator.py
  .venv/Scripts/python.exe docs/research/age_range_budget_estimator.py --output PATH

Only NumPy and the standard library are required. No AIM fits are executed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import numpy as np

PUBLIC_DOMAINS = {'adult': (17, 14), 'diabetes': (13, 22)}


def incidence(k, complete=False):
    pairs = [(i,j) for i in range(k) for j in range(i+1,k)
             if complete or j == i+1]
    E = np.zeros((k,len(pairs)))
    for column,(i,j) in enumerate(pairs):
        E[i,column], E[j,column] = 1., -1.
    return E


def workload(k):
    lo,hi = np.triu_indices(k+1,k=1)
    W = ((np.arange(k)[None,:] >= lo[:,None]) &
         (np.arange(k)[None,:] < hi[:,None])).astype(float)
    return W,lo,hi


def coefficient(W, B, delta):
    # Gaussian coordinate noise variance delta^2/(2*b).
    S = delta**2/2 * (B @ B.T)
    loadings = W @ B
    variances = delta**2/2 * np.einsum('ij,ij->i',loadings,loadings)
    assert variances.min() > -1e-10
    per_query = np.sqrt(2/np.pi) * np.sqrt(np.maximum(variances,0.))
    return float(per_query.mean()), per_query, S


def monte_carlo(W,B,delta,b,draws,seed):
    rng = np.random.default_rng(seed)
    samples = []
    for offset in range(0,draws,1000):
        count=min(1000,draws-offset)
        eta=rng.normal(size=(count,B.shape[1])) * delta/np.sqrt(2*b)
        errors=(eta @ B.T) @ W.T
        samples.append(np.abs(errors).mean(axis=1))
    values=np.concatenate(samples)
    return {'draws':draws,'seed':seed,'mean_range_mae':float(values.mean()),
            'monte_carlo_se':float(values.std(ddof=1)/np.sqrt(draws))}


def estimate(k,d,draws=20000):
    W,lo,hi=workload(k)
    widths=hi-lo
    E=incidence(k)
    e0=np.eye(k)[:,0]
    P=np.column_stack((E,e0))
    Q=P.T @ np.linalg.inv(P @ P.T)
    B_bf=np.column_stack((E,np.zeros(k)))
    H=np.eye(k)-np.ones((k,k))/k
    B_dp=H
    delta_dp=float(np.linalg.norm(incidence(k,complete=True),axis=0).max())
    delta_bf=float(np.linalg.norm(Q @ E,axis=0).max())
    np.testing.assert_allclose(delta_dp,np.sqrt(2),atol=1e-12)
    np.testing.assert_allclose(delta_bf,1.,atol=1e-12)
    np.testing.assert_allclose(B_bf @ Q+np.outer(e0,np.ones(k)),np.eye(k),atol=1e-11)
    np.testing.assert_allclose(H+np.ones((k,k))/k,np.eye(k),atol=1e-12)
    c_dp,per_dp,S_dp=coefficient(W,B_dp,delta_dp)
    c_bf,per_bf,S_bf=coefficient(W,B_bf,delta_bf)
    boundaries=(lo>0).astype(float)+(hi<k).astype(float)
    v_dp=widths*(k-widths)/k
    v_bf=boundaries/2
    np.testing.assert_allclose(np.einsum('ij,jk,ik->i',W,S_dp,W),v_dp,atol=1e-11)
    np.testing.assert_allclose(np.einsum('ij,jk,ik->i',W,S_bf,W),v_bf,atol=1e-11)
    np.testing.assert_allclose(c_dp,np.sqrt(2/np.pi)*np.sqrt(v_dp).mean(),rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(c_bf,np.sqrt(2/np.pi)*np.sqrt(v_bf).mean(),rtol=1e-12,atol=1e-12)
    fraction=(c_bf/c_dp)**2
    positive=widths<k
    all_ranges_fraction=float(np.max((per_bf[positive]/per_dp[positive])**2))
    np.testing.assert_allclose(all_ranges_fraction,k/(k-1),atol=1e-11)
    np.testing.assert_allclose(c_bf/np.sqrt(fraction),c_dp,atol=1e-12)
    # Checks that shrinking the age budget raises some individual range errors.
    assert all_ranges_fraction>1 and fraction<1
    initial=.30/d
    mc={}
    if draws:
        for name,B,delta,b,seed in (
            ('dp_reference',B_dp,delta_dp,1.,20261026+k),
            ('bf_matched_mean',B_bf,delta_bf,fraction,20261126+k)):
            result=monte_carlo(W,B,delta,b,draws,seed)
            assert abs(result['mean_range_mae']-c_dp) < 6*result['monte_carlo_se']+1e-10
            result['analytic_mean_range_mae']=c_dp
            mc[name]=result
    return dict(age_bins=k,attributes=d,range_queries=len(W),
        c_dp=c_dp,c_bf=c_bf,age_budget_fraction=fraction,
        age_budget_saved_fraction=1-fraction,
        every_individual_range_budget_fraction=all_ranges_fraction,
        original_age_budget_fraction_of_total=initial,
        new_age_budget_fraction_of_total=initial*fraction,
        transferable_budget_fraction_of_total=initial*(1-fraction),
        new_income_budget_fraction_of_total=initial*(2-fraction),
        predicted_income_noise_sd_ratio=1/np.sqrt(2-fraction),
        predicted_income_noise_reduction_fraction=1-1/np.sqrt(2-fraction),
        checks=dict(unbiased_known_total_reconstruction=True,
            exact_path_and_complete_graph_sensitivity=True,
            matrix_vs_closed_form_covariances=True,
            equal_expected_average_range_error=True,
            every_range_requirement_checked=True),monte_carlo=mc)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path)
    parser.add_argument('--draws',type=int,default=20000)
    args=parser.parse_args()
    if args.draws<0:parser.error('--draws must be nonnegative')
    result=dict(calculation_date='2026-10-26',
        scope='fixed unbiased linear reconstruction; expected uniform 1D range MAE; bounded-public total; theta1 age only',
        private_data_read=False,aim_fits_executed=False,
        environment=dict(python=platform.python_version(),numpy=np.__version__),
        calculator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        datasets={name:estimate(k,d,args.draws) for name,(k,d) in PUBLIC_DOMAINS.items()})
    serialized=json.dumps(result,indent=2)+'\n'
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(serialized,encoding='utf-8')
    print(serialized)


if __name__=='__main__':main()
