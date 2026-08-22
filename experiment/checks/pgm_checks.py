"""Private-PGM projection, policy-query, adjoint, and fit checks."""
import itertools

import jax
import jax.numpy as jnp
import numpy as np
from mbi import Factor

from experiment.mechanism import pgm, policy
from experiment.mechanism.data import encode
from experiment.studies.policy_comparison.adult import encoding, policy_spec


def main():
    records, domain = encode(encoding)
    thresholds = policy_spec.THRESHOLDS
    true = pgm.dataset(records, domain)

    bad = 0
    for clique in domain.three_way():
        factor = Factor(pgm.mbi_domain(domain).project(clique),
                        jnp.asarray(true.marginal(clique)))
        for dimensions in (1, 2):
            for subclique in itertools.combinations(clique, dimensions):
                projected = np.asarray(factor.project(subclique).datavector())
                bad += np.abs(projected - true.marginal(subclique).ravel()).max() > 1e-6
    assert bad == 0
    print("named-clique axis alignment passed")

    rng = np.random.default_rng(0)
    cases = [("age",), ("workclass",), ("income",),
             ("education.num", "income"), ("age", "workclass")]
    for clique in cases:
        for relation in ("bounded", "unbounded"):
            graph = policy.graph(clique, domain, thresholds, relation)
            query = pgm.policy_query(graph)
            values = true.marginal(clique)
            factor = Factor(pgm.mbi_domain(domain).project(clique),
                            jnp.asarray(values))
            assert np.abs(np.asarray(query(factor))
                          - graph.transform(values)).max() < 1e-9

            target = graph.transform(values) + rng.normal(
                0, 5.0, size=graph.P_G.shape[1])
            loss = lambda value: 0.5 * jnp.sum(  # noqa: E731
                (query(Factor(factor.domain, value)) - jnp.asarray(target)) ** 2)
            actual = np.asarray(jax.grad(loss)(jnp.asarray(values))).reshape(values.shape)
            residual = graph.transform(values) - target
            expected = (graph.inverse @ (graph.P_G @ residual)).reshape(values.shape)
            assert np.abs(actual - expected).max() < 1e-9
    print("policy query and autodiff adjoint passed")

    class State:
        def __init__(self, values):
            self.values = values
            self.stddev = 1.0
            self.graph = None

    cliques = [("age",), ("education.num",), ("income",),
               ("age", "education.num")]
    measurements = {clique: State(true.marginal(clique)) for clique in cliques}
    model = pgm.fit(measurements, 32561.0, 100, domain)
    assert abs(pgm.total(model) - 32561.0) < 1.0
    for clique in [("age",), ("workclass", "education.num"),
                   ("age", "education.num", "income")]:
        assert pgm.project(model, clique, domain).shape == domain.shape(clique)
        assert pgm.project(model, clique, domain).min() >= 0
    print("Private-PGM fit and projection passed")


if __name__ == "__main__":
    main()
