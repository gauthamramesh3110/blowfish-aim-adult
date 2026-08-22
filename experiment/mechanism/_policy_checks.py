"""Regression checks invoked by ``python experiment/mechanism/policy.py``."""
import itertools
import time

import numpy as np


def run(graph):
    from data import encode
    from pgm import dataset, marginal
    from policy import Policy, make_policy
    from policy_comparison.adult import encoding, policy_spec
    from schema import Domain

    recs, dom = encode(encoding)
    pol = make_policy(dom, policy_spec.THRESHOLDS)

    print("--- 1-way marginals ---")
    print(f"{'attr':<16}{'k':>5}{'edges':>8}{'Delta2':>10}{'penalty':>10}")
    for axis, name in enumerate(dom.names):
        g = graph((axis,), dom, pol)
        print(f"{name:<16}{g.k:>5}{g.P_G.shape[1]:>8}"
              f"{g.delta:>10.4f}{g.penalty:>10.1f}")

    print("\n--- 2-way candidates ---")
    print(f"{'S':<10}{'cells':>8}{'edges':>9}{'Delta2':>10}{'build':>9}")
    for S in dom.candidates():
        started = time.time()
        g = graph(S, dom, pol)
        print(f"{str(S):<10}{g.k:>8}{g.P_G.shape[1]:>9}"
              f"{g.delta:>10.4f}{time.time()-started:>8.1f}s")

    print("\n--- round trip: P_G x_G must return every cell, not just some ---")
    true = dataset(recs, dom)
    age = dom.axis("age")
    workclass = dom.axis("workclass")
    education = dom.axis("education.num")
    income = dom.axis("income")
    for S in [(age,), (workclass,), (education, income), (age, workclass)]:
        g = graph(S, dom, pol)
        x = marginal(true, S, dom)
        rebuilt = np.asarray(g.P_G @ g.transform(x)).reshape(-1)
        print(f"  S={str(S):<8} max |P_G x_G - x| = "
              f"{np.abs(rebuilt - x.ravel()).max():.3e}")

    print("\n--- multiple paths can lower sensitivity below the tree value 1 ---")
    g = graph((income,), dom, pol)
    print(f"  income (K_2 + 2 bottom edges): Delta2 = {g.delta:.4f}")
    assert np.isclose(g.delta, np.sqrt(2 / 3))

    print("\n--- a graph with only bottom edges matches direct counts ---")
    isolated = Domain("isolated", ("a",), (3,))
    no_edges = Policy((0,))
    unbounded = graph((0,), isolated, no_edges)
    bounded = graph((0,), isolated, no_edges, True)
    print(f"  unbounded Delta2 = {unbounded.delta:.1f}, "
          f"penalty = {unbounded.penalty:.1f}")
    assert unbounded.delta == 1.0 and unbounded.penalty == 3.0
    assert bounded.delta == 0.0 and bounded.penalty == 3.0

    print("\n--- dense solve residual, every marginal and both relations ---")
    rng = np.random.default_rng(0)
    worst = 0.0
    for dimensions in (1, 2):
        for S in itertools.combinations(range(dom.ndim), dimensions):
            for bounded in (False, True):
                g = graph(S, dom, pol, bounded)
                value = rng.normal(size=g.k)
                levels = g.solver.solve(value)
                rebuilt = np.asarray(g.P_G @ (g.P_G.T @ levels)).reshape(-1)
                worst = max(worst, np.abs(rebuilt - value).max())
    print(f"  max |L @ solve(v) - v| = {worst:.2e}")
    assert worst < 1e-8

    print("\n--- the dense solver intentionally stops above two-way size ---")
    too_large = Domain("too-large", ("a", "b", "c"), (20, 20, 20))
    try:
        graph((0, 1, 2), too_large, Policy((1, 1, 1)))
    except ValueError as error:
        print(f"  {error}")
    else:
        raise AssertionError("dense size guard did not run")

    print("\n--- cache keys use only domain sizes, policy, axes, and relation ---")
    other = Domain("other", ("a", "b"), (5, 4))
    other_policy = Policy((1, 1))
    a = graph((age, workclass), dom, pol)
    b = graph((0, 1), other, other_policy)
    print(f"  adult: k={a.k:>6}  Delta2={a.delta:.4f}")
    print(f"  other: k={b.k:>6}  Delta2={b.delta:.4f}")
    assert a is not b and a.k != b.k
    assert graph((age, workclass), dom, pol) is a
    print("  distinct graphs, and repeated construction hits the cache")
