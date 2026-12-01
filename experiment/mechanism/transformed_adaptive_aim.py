"""Adaptive AIM with public, age-gated query plans."""

from collections import Counter
from dataclasses import dataclass
import math

import numpy as np

from experiment.mechanism import aim, pgm, policy, projection
from experiment.mechanism.adaptive_aim import MEASURE_SHARE, WARM_START_SCALE, merge, round_budget
from experiment.mechanism.model_guard import ModelGuard
from experiment.mechanism.transformed_select_aim import score_sensitivity


@dataclass(frozen=True, eq=False)
class EdgeQuery:
    inverse: np.ndarray
    P_G: object


@dataclass(frozen=True)
class Query:
    graph: EdgeQuery | None
    cells: int
    l1: float
    l2: float

    @property
    def score_scale(self):
        # Use the average discrepancy per informative coordinate, scaled back
        # to the original table size so direct queries keep AIM's usual score.
        return 1.0 if self.graph is None else self.cells / self.graph.P_G.shape[1]

    def answers(self, counts):
        if self.graph is None:
            return np.asarray(counts).ravel()
        return np.asarray(self.graph.P_G.T @ (self.graph.inverse @ np.asarray(counts).ravel()))

    def budget(self, nominal, proportional):
        # The nominal direct query would have variance 1 / nominal.
        return nominal * self.l2**2 / 2 if proportional and self.graph is not None else nominal


def query_plans(domain, candidates, thresholds):
    if thresholds:
        if len(thresholds) != 1:
            raise ValueError("this study supports one threshold attribute")
        attribute, radius = next(iter(thresholds.items()))
        if attribute not in domain.names or not 1 <= radius < domain.size(attribute):
            raise ValueError("threshold must be between 1 and the attribute's number of bins minus 1")
    plans = {}
    for clique in candidates:
        cells = domain.cells(clique)
        if thresholds and any(attr in thresholds for attr in clique):
            graph = policy.graph(clique, domain, thresholds, "bounded")
            radii = tuple(thresholds.get(attr) for attr in clique)
            # PGM's PolicyQuery uses P_G and the grounded inverse. Select,
            # release and fit the identical edge rows, dropping the public total.
            edge_query = EdgeQuery(graph.inverse, graph.edges)
            plans[clique] = Query(edge_query, cells, threshold_l1(graph, radii), graph.sensitivity)
        else:
            plans[clique] = Query(None, cells, 2.0, float(aim.standard_sensitivity("bounded")))
    return plans


def threshold_l1(graph, radii):
    """Maximum L1 query change over all bounded edge types."""
    radius = next(value for value in radii if value is not None)
    if radius == 1:
        return score_sensitivity(graph, radii)

    # Permutations within each complete axis preserve edge-current norms.
    # Keep every threshold edge and every threshold location of a complete-axis
    # edge. The grounded total's change is zero on these substitutions.
    threshold_axis = next(axis for axis, value in enumerate(radii) if value is not None)
    shape = graph.shape
    sources, targets = [], []
    for axis, size in enumerate(shape):
        if size < 2:
            continue
        if axis == threshold_axis:
            representatives = ((0, u, v) for u, v in policy.attribute_edges(size, radius))
        else:
            representatives = ((position, 0, 1) for position in range(shape[threshold_axis]))
        for position, u, v in representatives:
            first = [0] * len(shape)
            first[threshold_axis] = position
            second = first.copy()
            first[axis], second[axis] = u, v
            sources.append(np.ravel_multi_index(first, shape))
            targets.append(np.ravel_multi_index(second, shape))
    levels = graph.inverse[:, sources] - graph.inverse[:, targets]
    edge_changes = graph.edges.T @ levels
    bound = float(np.abs(edge_changes).sum(axis=0).max())
    return float(np.nextafter(bound * (1 + 1e-10), np.inf))


def run(true, domain, thresholds, rho, seed, *, proportional, iters,
        max_three_cells, max_model_mb, progress=None):
    if not math.isfinite(rho) or rho <= 0:
        raise ValueError("rho must be finite and positive")
    workload = domain.three_way()
    one_way = domain.one_way()
    candidates = one_way + domain.two_way() + [
        cl for cl in workload if domain.cells(cl) <= max_three_cells
    ]
    plans = query_plans(domain, candidates, thresholds)
    counts = {cl: plans[cl].answers(true.marginal(cl)) for cl in candidates}
    occurrences = Counter(attr for cl in workload for attr in cl)
    weights = {cl: sum(occurrences[attr] for attr in cl) for cl in candidates}
    scopes = {cl: frozenset(cl) for cl in candidates}
    total = true.total
    rng = np.random.default_rng(seed)
    guard = ModelGuard(domain)
    measurements = {}
    horizon = WARM_START_SCALE * len(domain.names)
    nominal_select = (1 - MEASURE_SHARE) * rho / horizon
    nominal_measure = MEASURE_SHARE * rho / horizon

    def measure(clique, budget):
        query = plans[clique]
        stddev = (1 / math.sqrt(2 * budget)) * query.l2
        answer = counts[clique]
        noisy = answer + rng.normal(0, stddev, answer.shape)
        if clique in measurements:
            merge(measurements[clique], noisy, stddev)
        else:
            measurements[clique] = aim.Measurement(noisy, stddev, query.graph)
        return stddev

    def event(clique, nominal, budget, stddev):
        query = plans[clique]
        return dict(clique=list(clique), transformed=query.graph is not None,
                    nominal_measure_rho=nominal, rho_measure=budget,
                    selected_query_l1=query.l1, sensitivity=query.l2,
                    score_scale=query.score_scale, measurement_stddev=stddev,
                    saved_against_nominal=nominal - budget)

    warm = []
    for cl in one_way:
        budget = plans[cl].budget(nominal_measure, proportional)
        warm.append(event(cl, nominal_measure, budget, measure(cl, budget)))
    warm_rho = spent = math.fsum(row["rho_measure"] for row in warm)
    model = pgm.fit(measurements, total, iters, domain)
    rounds = []
    while spent < rho:
        remaining = rho - spent
        select_rho, reference, final = round_budget(remaining, nominal_select, nominal_measure)
        supported = [frozenset(cl) for cl in model.cliques]
        budgets, limits, allowed = {}, {}, []
        for cl in candidates:
            budgets[cl] = plans[cl].budget(reference, proportional and not final)
            projected = math.fsum((spent, select_rho, budgets[cl]))
            if projected > rho + 1e-12 * rho:
                raise RuntimeError("round exceeds available budget")
            limits[cl] = max_model_mb * min(projected / rho, 1)
            if any(scopes[cl] <= other for other in supported) or (
                guard.size(list(measurements) + [cl]) <= limits[cl]
            ):
                allowed.append(cl)
        if not allowed:
            raise RuntimeError("no feasible candidates")

        projector = projection.Projector(model, domain)
        scores, predicted, expected = [], {}, {}
        for cl in allowed:
            query = plans[cl]
            predicted[cl] = query.answers(projector(cl))
            stddev = query.l2 / math.sqrt(2 * budgets[cl])
            expected[cl] = math.sqrt(2 / math.pi) * stddev * counts[cl].size
            residual = float(np.abs(counts[cl] - predicted[cl]).sum())
            scores.append(weights[cl] * query.score_scale * (residual - expected[cl]))
        bound = max(weights[cl] * plans[cl].score_scale * plans[cl].l1 for cl in allowed)
        scores = np.asarray(scores)
        logits = math.sqrt(8 * select_rho) * (scores - scores.max()) / (2 * bound)
        probabilities = np.exp(logits)
        selected = allowed[rng.choice(len(allowed), p=probabilities / probabilities.sum())]
        budget = budgets[selected]
        stddev = measure(selected, budget)
        model = pgm.fit(measurements, total, iters, domain, potentials=model.potentials)
        update = plans[selected].answers(projection.Projector(model, domain)(selected))
        change = float(np.abs(update - predicted[selected]).sum())
        annealed = bool(not final and change <= expected[selected])
        spent = math.fsum((spent, select_rho, budget))
        row = event(selected, reference, budget, stddev)
        row.update(round=len(rounds) + 1, rho_select=select_rho, rho_spent=spent,
                   final_round=final, annealed=annealed, select_sensitivity=bound,
                   selected_score_sensitivity=weights[selected] * plans[selected].score_scale
                   * plans[selected].l1, candidate_count=len(allowed),
                   expected_query_l1=expected[selected], model_change_query_l1=change,
                   model_limit_mib=limits[selected], model_size_mib=guard.size(list(measurements)))
        rounds.append(row)
        if progress is not None:
            progress(row)
        if final:
            if not math.isclose(spent, rho, rel_tol=1e-12):
                raise RuntimeError("terminal round did not exhaust the budget")
            break
        if annealed:
            nominal_select *= 4
            nominal_measure *= 4
    final_model = pgm.fit(measurements, total, iters * 5, domain, potentials=model.potentials)
    return final_model, dict(warm=warm, rounds=rounds, rho_warm=warm_rho, rho_used=spent)
