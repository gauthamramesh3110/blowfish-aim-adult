"""Exact policy-matrix, sensitivity, solver, and cache checks."""
import itertools

import numpy as np

from experiment.mechanism import policy
from experiment.mechanism.data import Domain, encode
from experiment.studies.policy_comparison.adult import encoding, policy_spec


def main():
    records, domain = encode(encoding)
    thresholds = policy_spec.THRESHOLDS
    policy.validate(domain, thresholds)

    print(f"{'attribute':<22}{'cells':>7}{'edges':>8}"
          f"{'unbounded':>12}{'bounded':>11}{'penalty':>10}")
    for name in domain.names:
        unbounded = policy.graph((name,), domain, thresholds, "unbounded")
        bounded = policy.graph((name,), domain, thresholds, "bounded")
        print(f"{name:<22}{unbounded.cells:>7}{unbounded.P_G.shape[1]:>8}"
              f"{unbounded.sensitivity:>12.4f}{bounded.sensitivity:>11.4f}"
              f"{unbounded.penalty:>10.1f}")

    rng = np.random.default_rng(0)
    worst = 0.0
    for dimensions in (1, 2):
        for clique in itertools.combinations(domain.names, dimensions):
            for relation in ("bounded", "unbounded"):
                graph = policy.graph(clique, domain, thresholds, relation)
                value = rng.normal(size=graph.cells)
                rebuilt = np.asarray(
                    graph.P_G @ (graph.P_G.T @ (graph.inverse @ value))).ravel()
                worst = max(worst, np.abs(rebuilt - value).max())
    assert worst < 1e-8
    print(f"max |L @ solve(v) - v| = {worst:.2e}")

    income = policy.graph(("income",), domain, thresholds, "unbounded")
    assert np.isclose(income.sensitivity, np.sqrt(2 / 3))

    too_large = Domain("large", ("a", "b", "c"), (20, 20, 20),
                       ((0, 20, 1),) * 3)
    try:
        policy.graph(("a", "b", "c"), too_large,
                     {"a": 1, "b": 1, "c": 1}, "bounded")
    except ValueError as error:
        print(error)
    else:
        raise AssertionError("dense size guard did not run")

    graph = policy.graph(("age", "workclass"), domain, thresholds, "bounded")
    assert policy.graph(("age", "workclass"), domain, thresholds, "bounded") is graph


if __name__ == "__main__":
    main()
