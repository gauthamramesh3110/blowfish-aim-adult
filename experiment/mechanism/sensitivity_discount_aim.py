"""Adaptive Blowfish AIM that banks a sensitivity-based measurement discount.

A thresholded marginal is measured at ``b * f`` instead of the nominal ``b``,
where ``f = min(1, Delta_BF^2 / Delta_DP^2)`` is the squared sensitivity
(Gaussian variance) ratio. The unspent difference stays in the single global
zCDP ledger. ``discount=0`` is ordinary Blowfish adaptive AIM.
"""
from collections import Counter
import math

import numpy as np

from experiment.mechanism import aim, pgm, policy, projection
from experiment.mechanism.adaptive_aim import MEASURE_SHARE, WARM_START_SCALE, merge
from experiment.mechanism.model_guard import ModelGuard


def price(clique, sensitivity, thresholds, discount):
    """Public pricing of one marginal; uses no record values."""
    if not math.isfinite(sensitivity) or sensitivity <= 0:
        raise ValueError("a zero-sensitivity marginal needs an explicit public release")
    reference = float(aim.standard_sensitivity("bounded"))
    ratio = sensitivity**2 / reference**2
    eligible = any(attr in thresholds for attr in clique)
    capped = min(1.0, ratio) if eligible else 1.0
    return dict(dp_sensitivity=reference, bf_sensitivity=sensitivity,
                squared_sensitivity_ratio=ratio, discount_eligible=eligible,
                capped_fraction=capped, applied_fraction=1 - discount * (1 - capped))


def run(true, domain, thresholds, rho, seed, *, discount, iters, max_three_cells,
        max_model_mb, progress=None):
    """Run through the final budget-consuming round and fit all measurements."""
    if not math.isfinite(rho) or rho <= 0:
        raise ValueError("rho must be finite and positive")
    if not thresholds:
        raise ValueError("the discount arm needs a Blowfish threshold policy")
    if not 0 <= discount <= 1:
        raise ValueError("discount must lie in [0, 1]")
    rng = np.random.default_rng(seed)
    workload = domain.three_way()
    candidates = domain.one_way() + domain.two_way() + [
        cl for cl in workload if domain.cells(cl) <= max_three_cells
    ]
    attribute_weights = Counter(attr for cl in workload for attr in cl)
    weights = {cl: sum(attribute_weights[attr] for attr in cl) for cl in candidates}
    clique_sets = {cl: frozenset(cl) for cl in candidates}
    graphs, prices, noise_factors, measurements = {}, {}, {}, {}
    guard = ModelGuard(domain)
    total = true.total
    horizon = WARM_START_SCALE * len(domain.names)
    nominal_select = (1 - MEASURE_SHARE) * rho / horizon
    nominal_measure = MEASURE_SHARE * rho / horizon

    def graph_for(clique):
        if clique not in graphs:
            graph = graphs[clique] = policy.graph(clique, domain, thresholds, "bounded")
            noise_factors[clique] = math.sqrt(2 / math.pi) * graph.sensitivity * graph.penalty
        return graphs[clique]

    def price_for(clique):
        if clique not in prices:
            prices[clique] = price(clique, graph_for(clique).sensitivity, thresholds, discount)
        return prices[clique]

    def fraction(clique):
        # Only thresholded marginals need their graph before the capacity check.
        if not any(attr in thresholds for attr in clique):
            return 1.0
        return price_for(clique)["applied_fraction"]

    def measure(clique, measure_rho):
        graph = graph_for(clique)
        scale = 1 / math.sqrt(2 * measure_rho)
        values = aim.noisy(true.marginal(clique), scale, rng, graph, "bounded")
        stddev = scale * graph.sensitivity
        if clique in measurements:
            merge(measurements[clique], values, stddev)
        else:
            measurements[clique] = aim.Measurement(values, stddev, graph)
        return scale, stddev

    def record(clique, phase, nominal, actual, stddev, terminal, cumulative):
        applied = bool(not terminal and actual < nominal)
        return dict(clique=list(clique), phase=phase, discount=discount,
                    **price_for(clique), nominal_measure_rho=nominal, rho_measure=actual,
                    discount_applied=applied,
                    saved_against_nominal=nominal - actual if applied else 0.0,
                    measurement_stddev=stddev, sensitivity=graphs[clique].sensitivity,
                    coordinates=int(measurements[clique].values.size),
                    repeats=measurements[clique].repeats,
                    pooled_stddev=measurements[clique].stddev,
                    rho_spent=cumulative, rho_remaining=rho - cumulative)

    warm, warm_fractions = [], []
    for clique in domain.one_way():
        share = fraction(clique)
        actual = nominal_measure * share
        _, stddev = measure(clique, actual)
        warm_fractions.append(share)
        warm.append(record(clique, "warm", nominal_measure, actual, stddev, False,
                           nominal_measure * math.fsum(warm_fractions)))
    warm_rho = nominal_measure * math.fsum(warm_fractions)
    spent = warm_rho
    model = pgm.fit(measurements, total, iters, domain)
    history = []
    while spent < rho:
        remaining = rho - spent
        final = remaining <= 2 * (nominal_select + nominal_measure)
        if final:
            # Terminal-remainder convention: no discount, every candidate costs the same.
            terminal_measure = MEASURE_SHARE * remaining
            select_rho = remaining - terminal_measure
        else:
            select_rho = nominal_select
        epsilon = math.sqrt(8 * select_rho)
        model_sets = [frozenset(cl) for cl in model.cliques]
        measured = list(measurements)
        costs, limits, allowed = {}, {}, []
        for cl in candidates:
            costs[cl] = terminal_measure if final else nominal_measure * fraction(cl)
            projected = math.fsum((spent, select_rho, costs[cl]))
            if projected > rho + 1e-12 * rho:
                raise RuntimeError("round exceeds the remaining privacy budget")
            limits[cl] = max_model_mb * min(projected / rho, 1.0)
            if (any(clique_sets[cl] <= model_clique for model_clique in model_sets)
                    or guard.size(measured + [cl]) <= limits[cl]):
                allowed.append(cl)
        if not allowed:
            raise RuntimeError("no feasible AIM candidates")
        projector = projection.Projector(model, domain)
        scores = []
        for cl in allowed:
            graph_for(cl)
            residual = float(np.abs(true.marginal(cl) - projector(cl)).sum())
            scale = 1 / math.sqrt(2 * costs[cl])
            scores.append(weights[cl] * (residual - scale * noise_factors[cl]))
        scores = np.asarray(scores)
        # Under bounded replacement, raw marginal L1 changes by at most 2.
        # The same bound applies to the subset of protected Blowfish edges.
        select_sensitivity = 2 * max(weights[cl] for cl in allowed)
        logits = epsilon * (scores - scores.max()) / (2 * select_sensitivity)
        probabilities = np.exp(logits)
        clique = allowed[rng.choice(len(allowed), p=probabilities / probabilities.sum())]
        previous = projector(clique)
        measure_rho = costs[clique]
        scale, stddev = measure(clique, measure_rho)
        model = pgm.fit(measurements, total, iters, domain, potentials=model.potentials)
        updated = projection.Projector(model, domain)(clique)
        change = float(np.abs(updated - previous).sum())
        expected_noise = scale * noise_factors[clique]
        anneal = bool(not final and change <= expected_noise)
        projected = math.fsum((spent, select_rho, measure_rho))
        if final and not math.isclose(projected, rho, rel_tol=1e-12):
            raise RuntimeError("terminal round did not consume the remaining budget")
        spent = rho if final else projected
        reference = terminal_measure if final else nominal_measure
        event = dict(round=len(history) + 1, rho_select=select_rho,
                     nominal_select_rho=nominal_select, final_round=final, annealed=anneal,
                     expected_cell_l1=expected_noise, model_change_l1=change,
                     candidate_count=len(allowed), model_limit_mib=limits[clique],
                     model_size_mib=guard.size(list(measurements)),
                     **record(clique, "adaptive", reference, measure_rho, stddev, final, spent))
        history.append(event)
        if progress is not None:
            progress(event)
        if anneal:
            nominal_select *= 4
            nominal_measure *= 4

    final_model = pgm.fit(measurements, total, iters * 5, domain, potentials=model.potentials)
    return final_model, dict(initial_horizon=horizon, rho_warm=warm_rho, warm=warm,
                             rounds=history, rho_used=spent,
                             terminal_convention="remainder split 10/90 without discount",
                             capacity_convention="candidate prospective actual spend")
