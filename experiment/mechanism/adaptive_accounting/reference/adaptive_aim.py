"""AIM's adaptive schedule with bounded-DP and Blowfish measurements."""
from collections import Counter
import math

import numpy as np

from experiment.mechanism import aim, pgm, policy, projection, range_workload
from experiment.mechanism.model_guard import ModelGuard


MEASURE_SHARE = 0.90
WARM_START_SCALE = 16


def round_budget(remaining, select_rho, measure_rho):
    """Spend the remainder in one round when it cannot fund two nominal rounds."""
    if remaining <= 2 * (select_rho + measure_rho):
        final_measure = MEASURE_SHARE * remaining
        return remaining - final_measure, final_measure, True
    return select_rho, measure_rho, False


def merge(state, values, stddev):
    """Combine independent repeated measurements with unequal Gaussian variances."""
    old_precision = 1 / state.stddev**2
    new_precision = 1 / stddev**2
    precision = old_precision + new_precision
    state.values = (old_precision * state.values + new_precision * values) / precision
    state.stddev = 1 / math.sqrt(precision)
    state.repeats += 1


def run(true, domain, thresholds, rho, seed, *, iters, max_three_cells, max_model_mb,
        range_weight=0.0, range_attributes=(), range_tables=(), progress=None):
    """Run through the final budget-consuming round and fit all measurements.

    ``range_weight`` is the public mixing weight α between the three-way cell
    workload and a range workload. The range workload is the public list
    ``range_tables``, each viewed through every contiguous interval of each of
    its ``range_attributes`` (rectangles for two ordered attributes). A
    candidate's range view applies intervals on its ordered attributes and
    keeps its other cells. At α=0 the selection score is exactly the original
    cell score.
    """
    if not math.isfinite(rho) or rho <= 0:
        raise ValueError("rho must be finite and positive")
    if not 0 <= range_weight <= 1:
        raise ValueError("range_weight must lie in [0, 1]")
    range_attributes = tuple(range_attributes)
    range_tables = [tuple(cl) for cl in range_tables]
    if range_weight and not (range_tables and set(range_attributes) <= set(domain.names)
                             and all(set(cl) & set(range_attributes) for cl in range_tables)):
        raise ValueError("a positive range_weight needs range tables over ordered attributes")
    rng = np.random.default_rng(seed)
    workload = domain.three_way()
    candidates = domain.one_way() + domain.two_way() + [
        cl for cl in workload if domain.cells(cl) <= max_three_cells
    ]
    attribute_weights = Counter(attr for cl in workload for attr in cl)
    weights = {cl: sum(attribute_weights[attr] for attr in cl) for cl in candidates}
    selection_weights = weights

    def range_axes(clique):
        return tuple(i for i, attr in enumerate(clique) if attr in range_attributes)

    if range_weight:
        range_counts = Counter(attr for cl in range_tables for attr in cl)
        table_scale = len(workload) / len(range_tables)
        range_weights = {cl: table_scale * sum(range_counts[attr] for attr in cl)
                         for cl in candidates}
        selection_weights = {cl: (1 - range_weight) * weights[cl]
                             + range_weight * range_weights[cl] for cl in candidates}
    clique_sets = {cl: frozenset(cl) for cl in candidates}
    graphs = {}
    noise_factors = {}
    range_noise_factors = {}
    measurements = {}
    guard = ModelGuard(domain)
    total = true.total
    horizon = WARM_START_SCALE * len(domain.names)
    nominal_select = (1 - MEASURE_SHARE) * rho / horizon
    nominal_measure = MEASURE_SHARE * rho / horizon

    def graph_for(clique):
        if clique not in graphs:
            graphs[clique] = (None if thresholds is None else
                              policy.graph(clique, domain, thresholds, "bounded"))
            graph = graphs[clique]
            sensitivity = aim.standard_sensitivity("bounded") if graph is None else graph.sensitivity
            penalty = domain.cells(clique) if graph is None else graph.penalty
            noise_factors[clique] = math.sqrt(2 / math.pi) * sensitivity * penalty
            if range_weight and range_axes(clique):
                # Reconstructed cell noise has covariance I (direct counts) or
                # the grounded Laplacian P_G P_Gᵀ (graph transform), per unit scale.
                radii = (None if graph is None else
                         tuple(thresholds.get(attr) for attr in clique))
                range_noise_factors[clique] = range_workload.expected_l1_factor(
                    sensitivity, range_workload.separable_penalty(
                        domain.shape(clique), range_axes(clique), radii))
            elif range_weight:
                range_noise_factors[clique] = noise_factors[clique]
        return graphs[clique]

    def measure(clique, scale):
        graph = graph_for(clique)
        sensitivity = aim.standard_sensitivity("bounded") if graph is None else graph.sensitivity
        values = aim.noisy(true.marginal(clique), scale, rng, graph, "bounded")
        stddev = scale * sensitivity
        if clique in measurements:
            merge(measurements[clique], values, stddev)
        else:
            measurements[clique] = aim.Measurement(values, stddev, graph)
        return sensitivity, stddev

    one_way = domain.one_way()
    for clique in one_way:
        measure(clique, 1 / math.sqrt(2 * nominal_measure))
    warm_rho = nominal_measure * len(one_way)
    spent = warm_rho
    model = pgm.fit(measurements, total, iters, domain)
    history = []
    while spent < rho:
        remaining = rho - spent
        select_rho, measure_rho, final = round_budget(remaining, nominal_select, nominal_measure)
        projected_spend = math.fsum((spent, select_rho, measure_rho))
        if projected_spend > rho + 1e-12 * rho:
            raise RuntimeError("round exceeds the remaining privacy budget")
        scale = 1 / math.sqrt(2 * measure_rho)
        epsilon = math.sqrt(8 * select_rho)
        size_limit = max_model_mb * min(projected_spend / rho, 1.0)
        model_sets = [frozenset(cl) for cl in model.cliques]
        measured = list(measurements)
        allowed = [
            cl for cl in candidates
            if any(clique_sets[cl] <= model_clique for model_clique in model_sets)
            or guard.size(measured + [cl]) <= size_limit
        ]
        if not allowed:
            raise RuntimeError("no feasible AIM candidates")
        projector = projection.Projector(model, domain)
        scores = []
        for cl in allowed:
            graph_for(cl)
            difference = true.marginal(cl) - projector(cl)
            residual = float(np.abs(difference).sum())
            if not range_weight:
                scores.append(weights[cl] * (residual - scale * noise_factors[cl]))
                continue
            range_residual = (range_workload.l1(difference, range_axes(cl))
                              if range_axes(cl) else residual)
            scores.append(
                (1 - range_weight) * weights[cl] * (residual - scale * noise_factors[cl])
                + range_weight * range_weights[cl]
                * (range_residual - scale * range_noise_factors[cl]))
        scores = np.asarray(scores)
        # Under bounded replacement, raw marginal L1 changes by at most 2.
        # The same bound applies to the subset of protected Blowfish edges.
        # Each interval slice changes in at most two coordinates by one, so the
        # mean interval-slice L1 also changes by at most 2.
        select_sensitivity = 2 * max(selection_weights[cl] for cl in allowed)
        logits = epsilon * (scores - scores.max()) / (2 * select_sensitivity)
        probabilities = np.exp(logits)
        clique = allowed[rng.choice(len(allowed), p=probabilities / probabilities.sum())]
        previous = projector(clique)
        sensitivity, stddev = measure(clique, scale)
        model = pgm.fit(measurements, total, iters, domain, potentials=model.potentials)
        updated = projection.Projector(model, domain)(clique)
        change = float(np.abs(updated - previous).sum())
        expected_noise = scale * noise_factors[clique]
        anneal = bool(not final and change <= expected_noise)
        spent = rho if final else projected_spend
        event = dict(round=len(history) + 1, clique=list(clique), rho_select=select_rho,
                     rho_measure=measure_rho, rho_spent=spent, final_round=final,
                     annealed=anneal, measurement_stddev=stddev, sensitivity=sensitivity,
                     expected_cell_l1=expected_noise, model_change_l1=change,
                     candidate_count=len(allowed), model_limit_mib=size_limit,
                     model_size_mib=guard.size(list(measurements)))
        history.append(event)
        if progress is not None:
            progress(event)
        if anneal:
            nominal_select *= 4
            nominal_measure *= 4

    final_model = pgm.fit(measurements, total, iters * 5, domain, potentials=model.potentials)
    return final_model, dict(initial_horizon=horizon, rho_warm=warm_rho, rounds=history,
                             rho_used=spent)
