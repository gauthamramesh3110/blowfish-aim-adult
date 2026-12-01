"""The AIM warm-start plus ten SELECT–MEASURE–refit rounds."""
from dataclasses import dataclass

import numpy as np

from experiment.mechanism import pgm, policy


@dataclass(frozen=True)
class Cost:
    sensitivity: float
    penalty: float


@dataclass
class Measurement:
    """One averaged noisy marginal and everything needed to fit it."""

    values: np.ndarray
    stddev: float
    graph: object = None
    repeats: int = 1

    def add(self, values, stddev):
        if not np.isclose(stddev, self.stddev * np.sqrt(self.repeats)):
            raise ValueError("repeated measurements must have equal base noise")
        self.values = (self.values * self.repeats + values) / (self.repeats + 1)
        self.repeats += 1
        self.stddev = stddev / np.sqrt(self.repeats)


def standard_sensitivity(relation):
    return np.sqrt(2.0) if relation == "bounded" else 1.0


def measurement_cost(clique, graph, domain, relation):
    if graph is None:
        return Cost(standard_sensitivity(relation), domain.cells(clique))
    return Cost(graph.sensitivity, graph.penalty)


def noisy(marginal, sigma, rng, graph, relation):
    if graph is None:
        sensitivity = standard_sensitivity(relation)
        return marginal + rng.normal(0, sigma * sensitivity, marginal.shape)
    transformed = graph.transform(marginal)
    return transformed + rng.normal(
        0, sigma * graph.sensitivity, transformed.shape)


def select(true, model, domain, sigma, epsilon, rng, graphs, relation, projector=None):
    """Exponential-mechanism selection using AIM's quality score."""
    candidates = domain.two_way()
    scores = []
    for clique in candidates:
        graph = graphs.get(clique) if graphs else None
        cost = measurement_cost(clique, graph, domain, relation)
        predicted = (projector(clique) if projector else pgm.project(model, clique, domain))
        error = np.abs(true.marginal(clique) - predicted).sum()
        expected_noise = (np.sqrt(2.0 / np.pi) * sigma
                          * cost.sensitivity * cost.penalty)
        scores.append(error - expected_noise)

    sensitivity = 2.0 if (graphs or relation == "bounded") else 1.0
    scores = np.asarray(scores)
    probability = np.exp(
        epsilon * (scores - scores.max()) / (2.0 * sensitivity))
    return candidates[rng.choice(len(candidates), p=probability / probability.sum())]


def run(true, domain, thresholds, rho, seed, relation="unbounded",
        measurement="standard", rounds=10, iters=1000, fast_projection=False):
    """Run one standard or policy-aware AIM arm and return its fitted model."""
    if relation not in {"bounded", "unbounded"}:
        raise ValueError("relation must be 'bounded' or 'unbounded'")
    if measurement not in {"standard", "policy"}:
        raise ValueError("measurement must be 'standard' or 'policy'")

    rng = np.random.default_rng(seed)
    one_way = domain.one_way()
    candidates = domain.two_way()
    graphs = ({clique: policy.graph(clique, domain, thresholds, relation)
               for clique in one_way + candidates}
              if measurement == "policy" else None)

    releases = len(one_way) if relation == "bounded" else len(one_way) + 1
    rho_warm = 0.10 * rho / releases
    rho_round = 0.90 * rho / rounds
    sigma_warm = 1.0 / np.sqrt(2.0 * rho_warm)
    sigma_measure = 1.0 / np.sqrt(rho_round)
    epsilon_select = np.sqrt(4.0 * rho_round)
    n_hat = (true.total if relation == "bounded"
             else true.total + rng.normal(0, sigma_warm))

    measurements = {}
    for clique in one_way:
        graph = graphs.get(clique) if graphs else None
        cost = measurement_cost(clique, graph, domain, relation)
        measurements[clique] = Measurement(
            noisy(true.marginal(clique), sigma_warm, rng, graph, relation),
            sigma_warm * cost.sensitivity, graph)

    model = pgm.fit(measurements, n_hat, iters, domain)
    selected = []
    for _ in range(rounds):
        if fast_projection:
            from experiment.mechanism.projection import Projector
            projector = Projector(model, domain)
        else:
            projector = None
        clique = select(true, model, domain, sigma_measure, epsilon_select,
                        rng, graphs, relation, projector)
        selected.append(clique)
        graph = graphs.get(clique) if graphs else None
        cost = measurement_cost(clique, graph, domain, relation)
        values = noisy(true.marginal(clique), sigma_measure, rng, graph, relation)
        stddev = sigma_measure * cost.sensitivity
        if clique in measurements:
            measurements[clique].add(values, stddev)
        else:
            measurements[clique] = Measurement(values, stddev, graph)
        model = pgm.fit(measurements, n_hat, iters, domain,
                        potentials=model.potentials)

    final = pgm.fit(measurements, n_hat, iters * 5, domain,
                    potentials=model.potentials)
    return final, selected


def run_optimized(*args, **kwargs):
    """Opt-in public strategy study; the original ``run`` remains reproducible."""
    from experiment.mechanism.optimized_aim import run as optimized_run
    return optimized_run(*args, **kwargs)
