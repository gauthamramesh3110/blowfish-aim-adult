"""Regression checks invoked by ``python experiment/mechanism/policy.py``."""
import itertools
import time

import numpy as np


def run(graph):
    from data import load
    from policy_comparison.adult import dataset as adult
    from pgm import dataset, marginal
    from schema import Attribute, Schema, threshold

    recs, sch = load(adult)
    ndim = sch.ndim

    print("--- 1-way marginals ---")
    print(f"{'attr':<16}{'k':>5}{'edges':>8}{'Delta2':>10}{'penalty':>10}")
    for a, name in enumerate(sch.names):
        g = graph((a,), sch)
        print(f"{name:<16}{g.k:>5}{g.P_G.shape[1]:>8}"
              f"{g.delta:>10.4f}{g.penalty:>10.1f}")

    print("\n--- 2-way candidates ---")
    print(f"{'S':<10}{'cells':>8}{'edges':>9}{'Delta2':>10}{'build':>9}")
    for i in range(ndim):
        for j in range(i + 1, ndim):
            t = time.time()
            g = graph((i, j), sch)
            print(f"{str((i, j)):<10}{g.k:>8}{g.P_G.shape[1]:>9}"
                  f"{g.delta:>10.4f}{time.time()-t:>8.1f}s")

    print("\n--- round trip: P_G x_G must return every cell, not just some ---")
    true = dataset(recs, sch)
    for S in [(0,), (3,), (2, 4), (0, 3)]:
        g = graph(S, sch)
        x = marginal(true, S, sch)
        xg = g.transform(x)
        back = np.asarray(g.P_G @ xg).reshape(-1)
        print(f"  S={str(S):<8} max |P_G x_G - x| = "
              f"{np.abs(back - x.ravel()).max():.3e}")

    print("\n--- multiple paths can lower sensitivity below the tree value 1 ---")
    g = graph((4,), sch)
    print(f"  income (K_2 + 2 bottom edges): Delta2 = {g.delta:.4f}")
    assert np.isclose(g.delta, np.sqrt(2 / 3))

    print("\n--- a graph with only bottom edges matches direct counts ---")
    isolated = Schema("isolated", (Attribute("a", 3, threshold(0)),))
    unbounded = graph((0,), isolated)
    bounded = graph((0,), isolated, True)
    print(f"  unbounded Delta2 = {unbounded.delta:.1f}, "
          f"penalty = {unbounded.penalty:.1f}")
    assert unbounded.delta == 1.0 and unbounded.penalty == 3.0
    assert bounded.delta == 0.0 and bounded.penalty == 3.0

    print("\n--- dense solve residual, every marginal and both relations ---")
    rng = np.random.default_rng(0)
    worst = 0.0
    for r in (1, 2):
        for S in itertools.combinations(range(ndim), r):
            for bounded in (False, True):
                g = graph(S, sch, bounded)
                v = rng.normal(size=g.k)
                z = g.solver.solve(v)
                rebuilt = np.asarray(g.P_G @ (g.P_G.T @ z)).reshape(-1)
                worst = max(worst, np.abs(rebuilt - v).max())
    print(f"  max |L @ solve(v) - v| = {worst:.2e}")
    assert worst < 1e-8

    print("\n--- the dense solver intentionally stops above two-way size ---")
    too_large = Schema("too-large", tuple(
        Attribute(f"a{i}", 20, threshold(1)) for i in range(3)))
    try:
        graph((0, 1, 2), too_large)
    except ValueError as e:
        print(f"  {e}")
    else:
        raise AssertionError("dense size guard did not run")

    print("\n--- two schemas in one process must not share a cache entry ---")
    other = Schema("other", (Attribute("a", 5, threshold(1)),
                             Attribute("b", 4, threshold(1))))
    a, b = graph((0, 1), sch), graph((0, 1), other)
    print(f"  adult (0,1): k={a.k:>6}  Delta2={a.delta:.4f}")
    print(f"  other (0,1): k={b.k:>6}  Delta2={b.delta:.4f}")
    assert a is not b and a.k != b.k, "cache collision across schemas"
    assert graph((0, 1), sch) is a, "cache should still hit within a schema"
    print("  distinct graphs, and each schema still hits its own entry")
