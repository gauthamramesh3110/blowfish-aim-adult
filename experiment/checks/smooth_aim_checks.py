"""Checks for smoothing queries, public priors and integrated AIM accounting."""
import json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import null_space
from mbi import Factor

from experiment.mechanism import aim, pgm, policy, smooth_aim
from experiment.mechanism.data import Domain


def main():
    rng = np.random.default_rng(71)
    domain = Domain('checks', ('category', 'age', 'binary'), (3, 5, 2),
                    (None, (0, 5, 1), None))
    rows = []
    for theta in (1, 2):
        thresholds = (('age', theta),)
        for cl in [('age',), ('category', 'age'), domain.names]:
            shape = domain.shape(cl)
            graph = policy.graph(cl, domain, dict(thresholds), 'bounded')
            x = rng.uniform(1, 20, size=shape)
            for kind in ('haney_curvature', 'smooth3_curvature', 'smooth5_curvature'):
                chosen = smooth_aim.plan(cl, domain, thresholds, kind, 1000.)
                A = (chosen.query.matrix if hasattr(chosen.query, 'matrix')
                     else np.asarray(graph.P_G.T @ graph.inverse))
                actual = np.linalg.norm(A @ graph.edges, axis=0).max()
                np.testing.assert_allclose(actual, chosen.sensitivity, rtol=1e-9)
                if kind.startswith('smooth'):
                    np.testing.assert_allclose(A.sum(axis=0), 1.)
                np.testing.assert_allclose(chosen.prior.transform(x).reshape(-1),
                    np.diff(x, n=2, axis=cl.index('age')).ravel())
                factor = Factor(pgm.mbi_domain(domain).project(cl), jnp.asarray(x))
                query = pgm.policy_query(chosen.query)
                np.testing.assert_allclose(query(factor), chosen.query.transform(x), atol=1e-7)
                gradient = jax.grad(lambda z: jnp.sum(query(Factor(factor.domain, z)) ** 2))(factor.values)
                np.testing.assert_allclose(np.asarray(gradient).ravel(),
                    2 * A.T @ (A @ x.ravel()), rtol=1e-7, atol=1e-6)
                sigma = 2.3
                B = null_space(np.ones((1, x.size)))
                C = A @ B
                R = chosen.prior.matrix @ B
                decode = B @ np.linalg.solve(C.T @ C + (sigma / chosen.tau) ** 2 * R.T @ R, C.T)
                expected_cov = sigma ** 2 * decode @ decode.T
                np.testing.assert_allclose(chosen.noise.covariance(sigma), expected_cov, rtol=1e-5, atol=1e-6)
                noise = sigma * rng.standard_normal((12000, A.shape[0])) @ decode.T
                expected = chosen.expected_l1(sigma)
                empirical = np.abs(noise).sum(axis=1).mean()
                assert abs(empirical / expected - 1) < .03
                rows.append(dict(theta=theta, clique=list(cl), arm=kind,
                    sensitivity=chosen.sensitivity, tau=chosen.tau, expected_l1=expected,
                    empirical_l1=empirical))
    print('PASS exact edge sensitivities, mass, curvature, JAX operators/adjoints and regularized covariance.', flush=True)
    records = np.column_stack([rng.integers(0, s, 240) for s in domain.sizes])
    true = pgm.dataset(records, domain)
    for kind in ('haney', 'haney_curvature', 'smooth3_curvature', 'smooth5_curvature'):
        model, diagnostics = smooth_aim.run(true, domain, {'age': 1}, .5, 17, kind=kind,
            iters=50, max_three_cells=256, max_model_mb=2)
        spent = diagnostics['rho_warm'] + sum(r['rho_select'] + r['rho_measure'] for r in diagnostics['rounds'])
        np.testing.assert_allclose(spent, .5)
        assert diagnostics['rounds'][-1]['final_round']
        for cl in domain.one_way():
            values = pgm.project(model, cl, domain)
            assert np.all(np.isfinite(values)) and np.min(values) >= 0
            np.testing.assert_allclose(values.sum(), true.total)
        np.random.seed(991)
        sample = model.synthetic_data(rows=240, method='sample')
        assert all(len(sample.to_dict()[name]) == 240 for name in domain.names)
        print('PASS tiny full-loop fit, budget, feasibility and sampling:', kind, flush=True)
    path = Path('experiment/studies/smooth_aim_adult/results/checks.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(checks_passed=True, query_checks=rows), indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()

