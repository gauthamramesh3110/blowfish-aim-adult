"""Bounded AIM with measurement budgets matched to direct-DP cell MAE."""
from dataclasses import dataclass
import math

import numpy as np

from experiment.mechanism import aim, pgm, policy, projection
from experiment.mechanism.model_guard import ModelGuard
from experiment.mechanism.optimized_aim import DirectStrategy


@dataclass(frozen=True)
class MeasurementPlan:
    graph: object
    budget_fraction: float
    policy_to_dp_mae: float
    strategy: str


def candidates(domain, max_three_cells):
    return domain.two_way() + [
        clique for clique in domain.three_way()
        if domain.cells(clique) <= max_three_cells
    ]


def price_measurements(domain, thresholds, max_three_cells):
    """Price the same cells using unbiased reconstruction with public N."""
    plans = {}
    for clique in domain.one_way() + candidates(domain, max_three_cells):
        graph = policy.graph(clique, domain, thresholds, "bounded")
        # Public N removes the single anchor noise. The remaining marginal
        # covariance is proportional to the ungrounded graph Laplacian.
        degrees = np.asarray(graph.edges.power(2).sum(axis=1))
        # Direct Gaussian counts can also be projected onto the public total.
        dp_scale = aim.standard_sensitivity("bounded") * math.sqrt(1 - 1 / graph.cells)
        ratio = float(graph.sensitivity * np.sqrt(degrees).mean() / dp_scale)
        if ratio < 1 - 1e-12:
            plans[clique] = MeasurementPlan(graph, ratio**2, ratio, "policy")
        else:
            direct = DirectStrategy(clique, domain, "bounded")
            plans[clique] = MeasurementPlan(direct, 1.0, ratio, "direct_dp")
    return plans


def run(true, domain, plans, rho, seed, *, rounds, iters, max_three_cells,
        max_model_mb, warm_share, selection_share):
    """Run the existing select/measure/refit schedule and at most one extra round."""
    rng = np.random.default_rng(seed)
    one_way = domain.one_way()
    available = candidates(domain, max_three_cells)
    warm_rho = warm_share * rho / len(one_way)
    select_rho = selection_share * rho / rounds
    measure_rho = (1 - warm_share - selection_share) * rho / rounds
    epsilon = math.sqrt(8 * select_rho)
    measurements = {}
    ledger = []
    guard = ModelGuard(domain)

    def remaining():
        spent = math.fsum(row["rho_measure"] + row["rho_select"] for row in ledger)
        return rho - spent

    def measure(clique, reference_rho, selection_cost, round_number):
        plan = plans[clique]
        cost = reference_rho * plan.budget_fraction
        if cost + selection_cost > remaining() + 1e-12 * rho:
            raise ValueError("measurement and selection exceed the total zCDP budget")
        sigma = 1 / math.sqrt(2 * cost)
        values = aim.noisy(true.marginal(clique), sigma, rng, plan.graph, "bounded")
        stddev = sigma * plan.graph.sensitivity
        if clique in measurements:
            measurements[clique].add(values, stddev)
        else:
            measurements[clique] = aim.Measurement(values, stddev, plan.graph)
        ledger.append(dict(clique=list(clique), round=round_number,
                           strategy=plan.strategy, rho_measure=cost,
                           rho_select=selection_cost, rho_dp_reference=reference_rho,
                           noise_stddev=stddev))

    def feasible(extra=False):
        return [
            clique for clique in available
            if guard.size(list(measurements) + [clique]) <= max_model_mb
            and (not extra or select_rho + measure_rho * plans[clique].budget_fraction
                 <= remaining())
        ]

    def select(model, allowed):
        projector = projection.Projector(model, domain)
        scores = []
        for clique in allowed:
            plan = plans[clique]
            sigma = 1 / math.sqrt(2 * measure_rho * plan.budget_fraction)
            discrepancy = float(np.abs(true.marginal(clique) - projector(clique)).sum())
            penalty = math.sqrt(2 / math.pi) * sigma * plan.graph.sensitivity * plan.graph.penalty
            scores.append(discrepancy - penalty)
        scores = np.asarray(scores)
        # Bounded L1 score sensitivity 2 as in optimized_aim.
        weights = np.exp(epsilon * (scores - scores.max()) / 4)
        return allowed[rng.choice(len(allowed), p=weights / weights.sum())]

    for clique in one_way:
        measure(clique, warm_rho, 0.0, 0)
    model = pgm.fit(measurements, true.total, iters, domain)
    for round_number in range(1, rounds + 1):
        allowed = feasible()
        if not allowed:
            raise RuntimeError("no feasible measurement candidates")
        clique = select(model, allowed)
        measure(clique, measure_rho, select_rho, round_number)
        model = pgm.fit(measurements, true.total, iters, domain, potentials=model.potentials)

    before_extra = remaining()
    allowed = feasible(extra=True) if before_extra >= select_rho else []
    models = {rounds: pgm.fit(measurements, true.total, iters * 5, domain,
                              potentials=model.potentials)}
    if allowed:
        clique = select(model, allowed)
        measure(clique, measure_rho, select_rho, rounds + 1)
        model = pgm.fit(measurements, true.total, iters, domain, potentials=model.potentials)
        models[rounds + 1] = pgm.fit(measurements, true.total, iters * 5, domain,
                                    potentials=model.potentials)

    return models, dict(ledger=ledger, rho_before_extra=before_extra,
                        rho_unused=remaining(), extra_candidates=len(allowed))
