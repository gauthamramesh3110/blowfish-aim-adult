"""Compare exact NumPy model projections against the eager JAX reference."""
import itertools
import time
import numpy as np

from experiment.mechanism import aim, pgm, projection
from experiment.mechanism.data import Domain


def main():
    domain = Domain('check', ('a','b','c','d'), (3,4,2,5))
    rng = np.random.default_rng(3)
    records = np.column_stack([rng.integers(size, size=500) for size in domain.sizes])
    true = pgm.dataset(records,domain)
    maximum = 0.0
    started = time.perf_counter()
    for pairs in [[('a','b'),('b','c'),('c','d')],[('a','b'),('c','d')]]:
        states = {clique:aim.Measurement(true.marginal(clique),1.0)
                  for clique in domain.one_way()+pairs}
        model = pgm.fit(states,500,1000,domain)
        fast = projection.Projector(model,domain)
        for size in (1,2,3):
            for clique in itertools.combinations(domain.names,size):
                expected = pgm.project(model,clique,domain)
                actual = fast(clique)
                maximum = max(maximum,float(np.abs(actual-expected).max()))
                np.testing.assert_allclose(actual,expected,atol=1e-7,rtol=1e-9)
                np.testing.assert_allclose(fast(tuple(reversed(clique))),
                                           actual.transpose(tuple(reversed(range(size)))),atol=1e-7)
    print('projection maximum absolute discrepancy',maximum,
          'seconds',time.perf_counter()-started,flush=True)


if __name__=='__main__':
    main()
