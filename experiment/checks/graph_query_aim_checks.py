"""Small-model regressions for policy queries, private scores, and the ledger."""
import itertools
import math
from unittest.mock import patch

import numpy as np

from experiment.mechanism import graph_queries, graph_query_aim as mechanism, pgm, policy
from experiment.mechanism.data import Domain


def check_graph():
    edges = policy.incidence((4,), (1,))
    row = graph_queries.distance_weights(graph_queries.distances(edges), 0, 3)
    np.testing.assert_allclose(row, [0, 1/3, 2/3, 1])
    np.testing.assert_allclose(np.max(np.abs(edges.T @ row)), 1/3)
    disconnected = policy.incidence((2, 2), (1, 0))
    np.testing.assert_equal(disconnected.T @ [1, 0, 1, 0], 0)

    adult_shape = Domain("test", ("income", "age", "other"), (2, 17, 2))
    for theta, delta in [(1, 1/16), (4, 1/4), (7, 1/3), (16, 1)]:
        bank = graph_queries.bank(adult_shape, 256, "age", theta)
        age = next(q for q in bank if q.id.startswith("distance:age:0-"))
        np.testing.assert_allclose([age.dp, age.bf], [1, delta])
        interaction = next(q for q in bank if q.graph and len(q.scope) == 2)
        assert interaction.scope == ("income", "age")
        np.testing.assert_allclose([interaction.dp, interaction.bf], [1, 1])


def check_gaussian():
    means = np.array([-7., 1., 0., 100.])
    scales = np.array([2., 2., 10., 0.])
    noise = np.random.default_rng(24).normal(size=(150_000, len(means)))
    empirical = np.abs(means + noise * scales).mean(axis=0)
    np.testing.assert_allclose(mechanism.expected_abs(means, scales), empirical,
                               rtol=0, atol=.045)


def check_selection_bonus():
    gains = np.array([.003, .002])
    reference = .01
    charges = np.array([reference, reference / 32])
    payments = charges + .001
    bounds = np.array([.00004, .00003])
    score, bound = mechanism.selection_scores(gains, charges, payments, bounds, reference, None)
    np.testing.assert_allclose(score, gains / payments)
    np.testing.assert_allclose(bound, bounds / payments)
    for bonus in (0., .0015, .05):
        score, bound = mechanism.selection_scores(
            gains, charges, payments, bounds, reference, bonus)
        neighbor, _ = mechanism.selection_scores(
            gains + bounds, charges, payments, bounds, reference, bonus)
        terminal, _ = mechanism.selection_scores(
            gains, np.full_like(charges, reference), payments, bounds, reference, bonus)
        np.testing.assert_allclose(score, gains + np.array([0., 31 * bonus / 32]))
        np.testing.assert_array_equal(bound, bounds)
        np.testing.assert_allclose(neighbor - score, bounds)
        np.testing.assert_array_equal(terminal, gains)
    assert mechanism.choose(np.random.default_rng(4), np.array([0., 1.]), 0, .01) == 1


class Counts:
    def __init__(self, domain, values):
        self.values = values
        self.domain = domain
        self.total = values.sum()

    def marginal(self, scope):
        return self.values.sum(axis=tuple(i for i, name in enumerate(self.domain.names)
                                          if name not in scope))


def check_scores():
    domain = Domain("test", ("age", "income", "other"), (4, 2, 2))
    queries = graph_queries.bank(domain, 256, "age", 1)
    workload = mechanism.Workload(domain, queries)
    truth = Counts(domain, np.arange(1., 17.).reshape(domain.sizes))
    model = Counts(domain, np.full(domain.sizes, truth.total / 16))
    lookahead = mechanism.Lookahead(workload, truth, model.marginal)
    histogram = next(q for q in queries if q.scope == domain.names)
    residual = truth.values - model.values
    expected = np.abs(residual).sum() / truth.total
    np.testing.assert_allclose(lookahead.gain(histogram, 0), expected)
    scalar = next(q for q in queries if q.graph is not None)
    correction = scalar.correction * scalar.answers(residual.sum(axis=(1, 2)))[0]
    np.testing.assert_allclose(correction.sum(), 0, atol=1e-12)
    expected = (np.abs(residual).sum()
                - np.abs(residual - correction[:, None, None] / 4).sum()) / truth.total
    np.testing.assert_allclose(lookahead.gain(scalar, 0), expected)
    edges = policy.incidence(domain.sizes, (1, None, None))
    actual_edges = set(tuple(sorted(edges.indices[start:end]))
                       for start, end in zip(edges.indptr[:-1], edges.indptr[1:]))
    rho_select, stddev = .0001, 7
    for first, second in itertools.combinations(range(16), 2):
        updated = truth.values.copy()
        updated.flat[first] -= 1
        updated.flat[second] += 1
        alternate = mechanism.Lookahead(workload, Counts(domain, updated), model.marginal)
        for query in queries:
            diff = abs(alternate.gain(query, stddev) - lookahead.gain(query, stddev))
            for blowfish in (False, True):
                if blowfish and (first, second) not in actual_edges:
                    continue
                payment = rho_select + query.sensitivity(blowfish)**2 / (2 * stddev**2)
                bound = mechanism.gain_bound(query, workload, truth.total, blowfish)
                assert diff / payment <= bound / payment + 1e-12


def check_fit():
    domain = Domain("test", ("age", "income", "other"), (4, 2, 2))
    records = np.array(list(itertools.product(*(range(size) for size in domain.sizes))))
    truth = pgm.dataset(np.repeat(records, 8, axis=0), domain)
    queries = graph_queries.bank(domain, 256, "age", 1)
    age_hist = next(q for q in queries if q.scope == ("age",))
    scalar = next(q for q in queries if q.graph is not None and q.scope == ("age",))
    choose_scalar = next(i for i, query in enumerate(queries) if query is scalar)
    for blowfish in (False, True):
        # Hold the selected operator fixed to exercise same-scope fitting and pooling.
        with patch.object(mechanism, "choose", return_value=choose_scalar), patch.object(
            mechanism, "WARM_START_SCALE", 4
        ):
            model, ledger = mechanism.run(truth, domain, queries, .1, 8,
                                          blowfish=blowfish, iters=6, max_model_mb=32)
        rounds = ledger["rounds"]
        assert any(row["query_id"] == age_hist.id for row in ledger["warm"])
        assert all(row["query_id"] == scalar.id for row in rounds)
        assert rounds[-1]["repeats"] == len(rounds)
        assert rounds[-1]["final_round"] and math.isclose(ledger["rho_used"], .1)
        assert all(math.isclose(row["rho_measure"],
                                scalar.sensitivity(blowfish)**2 / (2 * row["stddev"]**2))
                   for row in rounds)
        np.testing.assert_allclose(pgm.project(model, ("age",), domain).sum(), truth.total)
    reference = .01
    selection = .001
    budget = .05
    for _ in range(2):
        budget -= selection + reference / 2
    bf_after_two = .05 - 2 * (selection + reference / 18)
    assert int(bf_after_two / (selection + reference / 18)) > int(
        budget / (selection + reference / 2))


if __name__ == "__main__":
    check_graph()
    check_gaussian()
    check_selection_bonus()
    check_scores()
    check_fit()
    print("PASS graph construction, Gaussian gain, ratio sensitivity, and scoped adaptive fit")
