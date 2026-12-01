"""Controlled AIM variants with public covariance optimization and 3-way options."""
import time

import numpy as np
from mbi.junction_tree import hypothetical_model_size

from experiment.mechanism import aim, pgm, policy, strategy, projection
from experiment.mechanism.model_guard import ModelGuard


class DirectStrategy:
    """Ordinary DP cell release, used only as a matched information-set control."""

    def __init__(self, clique, domain, relation):
        self.matrix = np.eye(domain.cells(clique))
        self.sensitivity = aim.standard_sensitivity(relation)
        self.penalty = domain.cells(clique)

    def transform(self, marginal):
        return np.asarray(marginal).reshape(-1)


def run(true, domain, thresholds, rho, seed, relation='bounded',
        optimized=True, three_way=False, rounds=10, iters=1000,
        max_three_cells=256, max_model_mb=32, range_guard=1.1,
        range_weight=0.15, selection_share=0.45, measurement='policy', residual=False,
        warm_share=0.1):
    """Same warm start and accounting as AIM; changed releases are explicit.

    Range guard constrains a *public per-measurement noise surrogate*, not the
    eventual fitted range error. Both optimized and graph controls use the same
    candidates, budget, memory guard, and L1 discrepancy selector.
    """
    if rho <= 0 or rounds < 1 or not 0 < warm_share < 1 or not 0 < selection_share < 1-warm_share:
        raise ValueError('invalid privacy budget or rounds')
    if measurement not in ('policy', 'standard') or (measurement == 'standard' and optimized):
        raise ValueError('standard control cannot use the policy optimizer')
    rng = np.random.default_rng(seed)
    candidates = domain.two_way()
    if three_way:
        candidates += [clique for clique in domain.three_way()
                       if domain.cells(clique) <= max_three_cells]
    one_way = domain.one_way()
    releases = len(one_way) + (relation == 'unbounded')
    rho_warm = warm_share * rho / releases
    rho_select = selection_share * rho / rounds
    rho_measure = (1 - warm_share - selection_share) * rho / rounds
    sigma_warm = 1 / np.sqrt(2 * rho_warm)
    sigma_measure = 1 / np.sqrt(2 * rho_measure)
    epsilon_select = np.sqrt(8 * rho_select)
    n_hat = (true.total if relation == 'bounded'
             else max(1.0, true.total + rng.normal(0, sigma_warm)))
    measurements = {}
    # Original graph warm start protects the existing one-dimensional ranges.
    for clique in one_way:
        graph = (policy.graph(clique, domain, thresholds, relation)
                 if measurement == 'policy' else DirectStrategy(clique, domain, relation))
        measurements[clique] = aim.Measurement(
            aim.noisy(true.marginal(clique), sigma_warm, rng, graph, relation),
            sigma_warm * graph.sensitivity, graph)
    model = pgm.fit(measurements, n_hat, iters, domain)
    graphs = {}
    model_guard = ModelGuard(domain)
    selected, history = [], []
    for round_index in range(rounds):
        started = time.perf_counter()
        projector = projection.Projector(model, domain)
        allowed, scores = [], []
        for clique in candidates:
            if model_guard.size(list(measurements) + [clique]) > max_model_mb:
                continue
            if clique not in graphs:
                graphs[clique] = (DirectStrategy(clique, domain, relation)
                    if measurement == 'standard' else strategy.optimize(
                    clique, domain, thresholds, relation, range_guard, range_weight, residual)
                    if optimized else policy.graph(clique, domain, thresholds, relation))
            graph = graphs[clique]
            discrepancy = float(np.abs(true.marginal(clique) - projector(clique)).sum())
            noise = np.sqrt(2 / np.pi) * sigma_measure * graph.sensitivity * graph.penalty
            allowed.append(clique)
            scores.append(discrepancy - noise)
        if not allowed:
            raise RuntimeError('no feasible measurement candidates')
        scores = np.asarray(scores)
        score_sensitivity = 1.0 if (measurement == 'standard' and relation == 'unbounded') else 2.0
        probabilities = np.exp(epsilon_select * (scores - scores.max()) / (2*score_sensitivity))
        clique = allowed[rng.choice(len(allowed), p=probabilities / probabilities.sum())]
        graph = graphs[clique]
        values = aim.noisy(true.marginal(clique), sigma_measure, rng, graph, relation)
        stddev = sigma_measure * graph.sensitivity
        if clique in measurements:
            measurements[clique].add(values, stddev)
        else:
            measurements[clique] = aim.Measurement(values, stddev, graph)
        model = pgm.fit(measurements, n_hat, iters, domain, potentials=model.potentials)
        selected.append(clique)
        history.append({'round': round_index + 1, 'clique': list(clique),
                        'mix': float(graph.mix) if optimized else None,
                        'sensitivity': graph.sensitivity,
                        'expected_cell_l1': float(np.sqrt(2 / np.pi) * stddev * graph.penalty),
                        'model_mb': model_guard.size(list(measurements)),
                        'seconds': time.perf_counter() - started})
        print(f'  round={round_index + 1} clique={clique} '
              f'mix={getattr(graph, "mix", None)} seconds={history[-1]["seconds"]:.1f}',
              flush=True)
    final = pgm.fit(measurements, n_hat, iters * 5, domain, potentials=model.potentials)
    squared, dimensions = 0.0, 0
    final_projector = projection.Projector(final, domain)
    for clique, state in measurements.items():
        predicted = state.graph.transform(final_projector(clique))
        squared += float(np.sum(((predicted - state.values) / state.stddev) ** 2))
        dimensions += state.values.size
    diagnostics = {'rounds': history, 'fit_standardized_residual_mean_square': squared / dimensions,
                   'measurement_dimensions': dimensions,
                   'privacy_ledger': {'warm': warm_share * rho, 'select': selection_share * rho,
                                      'measure': (1-warm_share-selection_share) * rho,
                                      'total': rho}}
    return final, selected, diagnostics
