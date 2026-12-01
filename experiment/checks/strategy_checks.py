"""Check exact edge calibration, reconstruction, query adjoints, and guards."""
import jax
import jax.numpy as jnp
import numpy as np
from mbi import Factor

from experiment.mechanism import pgm, policy, strategy
from experiment.mechanism.data import Domain


def main():
    domain = Domain('check', ('ordered', 'category', 'binary'), (5, 3, 2),
                    ((0, 5, 1), None, None))
    thresholds = {'ordered': 1}
    rng = np.random.default_rng(5)
    for relation in ('bounded', 'unbounded'):
        for clique in [('ordered',), ('ordered', 'category'), domain.names]:
            graph = strategy.optimize(clique, domain, thresholds, relation)
            edges = policy.incidence(graph.shape, tuple(thresholds.get(n) for n in clique))
            actual = np.linalg.norm(graph.matrix @ edges.toarray(), axis=0).max()
            if relation == 'unbounded':
                actual = max(actual, np.linalg.norm(graph.matrix, axis=0).max())
            assert np.isclose(actual, graph.sensitivity, rtol=1e-9)
            assert graph.range_ratio <= 1.1 + 1e-8
            x = rng.uniform(1, 100, graph.cells)
            reconstructed = graph.reconstruction @ graph.transform(x)
            if relation == 'bounded':
                reconstructed += x.mean()
            np.testing.assert_allclose(reconstructed, x, atol=1e-8)
            factor = Factor(pgm.mbi_domain(domain).project(clique), jnp.asarray(x.reshape(graph.shape)))
            query = pgm.policy_query(graph)
            np.testing.assert_allclose(query(factor), graph.transform(x), atol=1e-8)
            grad = jax.grad(lambda z: jnp.sum(query(Factor(factor.domain, z)) ** 2))(factor.values)
            np.testing.assert_allclose(np.asarray(grad).ravel(),
                                       2 * graph.matrix.T @ graph.transform(x), atol=1e-7)
            reference = graph.search[0]['loss']
            chosen = next(r for r in graph.search if r['mix'] == graph.mix)
            assert chosen['loss'] <= reference + 1e-8
            print(relation, clique, 'mix', graph.mix, 'checks passed', flush=True)
        graph = strategy.optimize(domain.names, domain, thresholds, relation, residual=True)
        x = rng.uniform(1, 100, graph.cells).reshape(graph.shape)
        univariate_component = np.full(graph.shape, x.mean())
        for axis in range(x.ndim):
            other = tuple(i for i in range(x.ndim) if i != axis)
            univariate_component += x.mean(axis=other, keepdims=True) - x.mean()
        reconstructed = (graph.reconstruction @ graph.transform(x)).reshape(graph.shape)
        np.testing.assert_allclose(reconstructed + univariate_component, x, atol=1e-8)
        for rows in strategy.range_readouts(graph.shape, (0,)).values():
            np.testing.assert_allclose(rows @ graph.reconstruction, 0, atol=1e-8)
        edges = policy.incidence(graph.shape, (1,None,None))
        actual = np.linalg.norm(graph.matrix @ edges.toarray(),axis=0).max()
        if relation=='unbounded': actual=max(actual,np.linalg.norm(graph.matrix,axis=0).max())
        np.testing.assert_allclose(actual,graph.sensitivity,rtol=1e-9)
        print(relation, 'residual completeness and privacy checks passed',flush=True)
    print('all strategy checks passed', flush=True)


if __name__ == '__main__':
    main()
