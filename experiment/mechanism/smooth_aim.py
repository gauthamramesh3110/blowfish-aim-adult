"""Opt-in AIM experiment with smooth age queries and public curvature priors."""
from collections import Counter
from dataclasses import dataclass
from functools import cache
import math

import numpy as np
from scipy.linalg import eigh, null_space

from experiment.mechanism import aim, pgm, policy, projection, adaptive_aim
from experiment.mechanism.model_guard import ModelGuard


@dataclass(eq=False)
class MatrixOperator:
    matrix: np.ndarray

    def transform(self, values):
        return self.matrix @ np.asarray(values).ravel()


@cache
def axis_operator(shape, axis, matrix_rows):
    matrix = np.asarray(matrix_rows)
    basis = np.eye(int(np.prod(shape))).reshape(*shape, -1)
    result = np.tensordot(matrix, basis, axes=([1], [axis]))
    return np.moveaxis(result, 0, axis).reshape(-1, int(np.prod(shape)))


def along_axis(shape, axis, matrix):
    return axis_operator(tuple(shape), axis, tuple(tuple(row) for row in matrix))


@cache
def age_curvature(shape, axis):
    return along_axis(shape, axis, np.diff(np.eye(shape[axis]), n=2, axis=0))


@cache
def prior_stddev(bins, groups, total):
    """Public fixture-based prior; no real histogram enters this function."""
    rng = np.random.default_rng(2026113001 + bins)
    points = np.arange(bins)
    curvatures = []
    for _ in range(24):
        center = rng.uniform(.2, .8) * (bins - 1)
        width = rng.uniform(.12, .24) * bins
        p = np.exp(-.5 * ((points - center) / width) ** 2)
        p = .98 * p / p.sum() + .02 / bins
        curvatures.extend(np.diff(p * total / groups, n=2))
    return max(1., float(np.sqrt(np.mean(np.square(curvatures)))))


class LocalNoise:
    """Known-total linear reconstruction covariance with a public D2 penalty."""
    def __init__(self, information, curvature, tau):
        size = information.shape[0]
        B = null_space(np.ones((1, size)))
        H = B.T @ information @ B
        R = (curvature @ B).T @ (curvature @ B)
        eigenvalues, vectors = eigh(R, H, check_finite=True)
        if eigenvalues.min() < -1e-6 * max(1., eigenvalues.max()):
            raise ValueError('invalid generalized curvature spectrum')
        self.eigenvalues = np.maximum(eigenvalues, 0.)
        self.basis = B @ vectors
        self.tau = tau

    def covariance(self, sigma):
        attenuation = 1 / (1 + (sigma / self.tau) ** 2 * self.eigenvalues)
        scaled = self.basis * attenuation
        return sigma ** 2 * scaled @ scaled.T

    def expected_l1(self, sigma):
        attenuation = 1 / (1 + (sigma / self.tau) ** 2 * self.eigenvalues)
        variance = sigma ** 2 * ((self.basis * attenuation) ** 2).sum(axis=1)
        return float(math.sqrt(2 / math.pi) * np.sqrt(variance).sum())


@dataclass(eq=False)
class Plan:
    query: object
    sensitivity: float
    penalty: float
    prior: MatrixOperator | None = None
    tau: float | None = None
    noise: LocalNoise | None = None

    def expected_l1(self, sigma):
        if self.noise is not None:
            return self.noise.expected_l1(sigma)
        return math.sqrt(2 / math.pi) * sigma * self.penalty


@cache
def plan(clique, domain, thresholds_tuple, kind, total):
    thresholds = dict(thresholds_tuple)
    graph = policy.graph(clique, domain, thresholds, 'bounded')
    if 'age' not in clique:
        return Plan(graph, graph.sensitivity, graph.penalty)
    shape = domain.shape(clique)
    axis = clique.index('age')
    D = age_curvature(shape, axis)
    tau = prior_stddev(shape[axis], graph.cells // shape[axis], total)
    if kind == 'haney_curvature':
        query, sensitivity = graph, graph.sensitivity
        information = graph.inverse
    else:
        kernel = ([.25, .5, .25] if kind == 'smooth3_curvature'
                  else [.0625, .25, .375, .25, .0625])
        S = np.zeros((shape[axis] + len(kernel) - 1, shape[axis]))
        for j in range(shape[axis]):
            S[j:j + len(kernel), j] = kernel
        A = along_axis(shape, axis, S)
        edge_changes = A @ graph.edges
        sensitivity = float(np.linalg.norm(edge_changes, axis=0).max())
        query = MatrixOperator(A)
        information = A.T @ A
    noise = LocalNoise(information, D, tau)
    return Plan(query, sensitivity, graph.penalty, MatrixOperator(D), tau, noise)


def run(true, domain, thresholds, rho, seed, *, kind, iters=1000,
        max_three_cells=256, max_model_mb=32, progress=None):
    if kind == 'haney':
        return adaptive_aim.run(true, domain, thresholds, rho, seed, iters=iters,
            max_three_cells=max_three_cells, max_model_mb=max_model_mb, progress=progress)
    if kind not in ('haney_curvature', 'smooth3_curvature', 'smooth5_curvature'):
        raise ValueError('unknown arm')
    if not math.isfinite(rho) or rho <= 0:
        raise ValueError('rho must be finite and positive')
    rng = np.random.default_rng(seed)
    workload = domain.three_way()
    one_way = domain.one_way()
    candidates = one_way + domain.two_way() + [cl for cl in workload if domain.cells(cl) <= max_three_cells]
    occurrences = Counter(a for cl in workload for a in cl)
    weights = {cl: sum(occurrences[a] for a in cl) for cl in candidates}
    scopes = {cl: frozenset(cl) for cl in candidates}
    declarations = tuple(sorted(thresholds.items()))
    plans, measurements = {}, {}
    guard = ModelGuard(domain)
    total = true.total
    horizon = adaptive_aim.WARM_START_SCALE * len(domain.names)
    nominal_select = (1 - adaptive_aim.MEASURE_SHARE) * rho / horizon
    nominal_measure = adaptive_aim.MEASURE_SHARE * rho / horizon

    def get_plan(cl):
        if cl not in plans:
            plans[cl] = plan(cl, domain, declarations, kind, total)
        return plans[cl]

    def fit(model=None, final=False):
        scoped = list(measurements.items())
        for cl in measurements:
            chosen = get_plan(cl)
            if chosen.prior is not None:
                scoped.append((cl, aim.Measurement(
                    np.zeros(chosen.prior.matrix.shape[0]), chosen.tau, chosen.prior)))
        return pgm.fit_scoped(scoped, total, iters * (5 if final else 1), domain,
                              potentials=None if model is None else model.potentials)

    def measure(cl, budget):
        chosen = get_plan(cl)
        sigma = chosen.sensitivity / math.sqrt(2 * budget)
        answer = chosen.query.transform(true.marginal(cl))
        values = answer + rng.normal(0, sigma, answer.shape)
        if cl in measurements:
            adaptive_aim.merge(measurements[cl], values, sigma)
        else:
            measurements[cl] = aim.Measurement(values, sigma, chosen.query)
        return chosen, sigma

    for cl in one_way:
        measure(cl, nominal_measure)
    warm_rho = spent = nominal_measure * len(one_way)
    model = fit()
    history = []
    while spent < rho:
        remaining = rho - spent
        select_rho, measure_rho, final = adaptive_aim.round_budget(remaining, nominal_select, nominal_measure)
        projected_spend = math.fsum((spent, select_rho, measure_rho))
        if projected_spend > rho + 1e-12 * rho:
            raise RuntimeError('privacy budget exceeded')
        scale = 1 / math.sqrt(2 * measure_rho)
        limit = max_model_mb * min(projected_spend / rho, 1.)
        supported = [frozenset(cl) for cl in model.cliques]
        allowed = [cl for cl in candidates if any(scopes[cl] <= other for other in supported)
                   or guard.size(list(measurements) + [cl]) <= limit]
        if not allowed:
            raise RuntimeError('no feasible AIM candidate')
        projector = projection.Projector(model, domain)
        expected = {}
        scores = []
        for cl in allowed:
            chosen = get_plan(cl)
            expected[cl] = chosen.expected_l1(scale * chosen.sensitivity)
            residual = float(np.abs(true.marginal(cl) - projector(cl)).sum())
            scores.append(weights[cl] * (residual - expected[cl]))
        scores = np.asarray(scores)
        selection_sensitivity = 2 * max(weights[cl] for cl in allowed)
        logits = math.sqrt(8 * select_rho) * (scores - scores.max()) / (2 * selection_sensitivity)
        probabilities = np.exp(logits)
        cl = allowed[rng.choice(len(allowed), p=probabilities / probabilities.sum())]
        previous = projector(cl)
        chosen, sigma = measure(cl, measure_rho)
        model = fit(model)
        updated = projection.Projector(model, domain)(cl)
        change = float(np.abs(updated - previous).sum())
        annealed = bool(not final and change <= expected[cl])
        spent = rho if final else projected_spend
        row = dict(round=len(history) + 1, clique=list(cl), rho_select=select_rho,
            rho_measure=measure_rho, rho_spent=spent, final_round=final,
            annealed=annealed, measurement_stddev=sigma, sensitivity=chosen.sensitivity,
            expected_cell_l1=expected[cl], model_change_l1=change,
            candidate_count=len(allowed), select_sensitivity=selection_sensitivity,
            model_limit_mib=limit, model_size_mib=guard.size(list(measurements)),
            prior_stddev=chosen.tau)
        history.append(row)
        if progress is not None:
            progress(row)
        if annealed:
            nominal_select *= 4
            nominal_measure *= 4
    final_model = fit(model, final=True)
    projector = projection.Projector(final_model, domain)
    residual = 0.
    prior_loss = 0.
    for cl, state in measurements.items():
        x = projector(cl)
        residual += float(np.square((state.graph.transform(x) - state.values) / state.stddev).sum())
        chosen = get_plan(cl)
        if chosen.prior is not None:
            prior_loss += float(np.square(chosen.prior.transform(x) / chosen.tau).sum())
    return final_model, dict(initial_horizon=horizon, rho_warm=warm_rho, rho_used=spent,
        rounds=history, measured_cliques=[list(cl) for cl in measurements],
        final_measurement_loss=residual, final_prior_loss=prior_loss,
        public_priors=[dict(clique=list(cl), tau=get_plan(cl).tau) for cl in measurements
                       if get_plan(cl).prior is not None])
