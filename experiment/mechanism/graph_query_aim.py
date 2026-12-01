"""Adaptive AIM with mixed queries scored on a common three-way workload."""
from collections import Counter
import math

import numpy as np
from scipy.special import ndtr

from experiment.mechanism import aim, pgm, projection
from experiment.mechanism.adaptive_aim import (
    MEASURE_SHARE, WARM_START_SCALE, merge, round_budget,
)
from experiment.mechanism.model_guard import ModelGuard


def expected_abs(mean, stddev):
    """Cellwise expected absolute value of a normal random variable."""
    absolute = np.abs(np.asarray(mean, dtype=float))
    distance = np.divide(absolute, stddev, out=np.zeros_like(absolute),
                         where=stddev > 0)
    return absolute + 2 * (
        stddev * np.exp(-0.5 * distance**2) / math.sqrt(2 * math.pi)
        - absolute * ndtr(-distance) * (stddev > 0)
    )


class Workload:
    def __init__(self, domain, queries):
        self.tables = domain.three_way()
        if not self.tables:
            raise ValueError("at least three attributes are required")
        self.targets = {query.scope: [] for query in queries}
        self.shared_scopes = {scope for scope, count in Counter(
            query.scope for query in queries).items() if count > 1}
        projections = {}
        for table in self.tables:
            coordinates = np.indices(domain.shape(table))
            for scope in self.targets:
                if all(attr in table for attr in scope):
                    layout = tuple(table.index(attr) for attr in scope)
                    key = (coordinates.shape, layout)
                    if key not in projections:
                        projections[key] = np.ravel_multi_index(
                            tuple(coordinates[axis] for axis in layout),
                            domain.shape(scope),
                        ).ravel()
                    self.targets[scope].append((table, projections[key]))


class Lookahead:
    """Cache and reuse all fitted projections within one private SELECT."""

    def __init__(self, workload, true, projector):
        self.workload = workload
        self.true = true
        self.projector = projector
        self.normalizer = true.total * len(workload.tables)
        self.residual = {}
        self.by_scope = {}

    def residual_for(self, scope):
        if scope not in self.residual:
            self.residual[scope] = (np.asarray(self.true.marginal(scope)).ravel()
                                    - np.asarray(self.projector(scope)).ravel())
        return self.residual[scope]

    def scope_lift(self, scope):
        if scope not in self.by_scope:
            cells = self.projector(scope).size
            residuals, probabilities, indices = [], [], []
            for table, index in self.workload.targets[scope]:
                residuals.append(self.residual_for(table))
                fitted = self.projector(table).ravel()
                denominator = np.bincount(index, weights=fitted, minlength=cells)[index]
                weights = np.full(index.size, cells / index.size)
                np.divide(fitted, denominator, out=weights,
                          where=denominator > 0)
                probabilities.append(weights)
                indices.append(index)
            residual = np.concatenate(residuals)
            result = (
                residual, np.concatenate(probabilities), np.concatenate(indices),
                float(np.abs(residual).sum()),
            )
            if scope not in self.workload.shared_scopes:
                return result
            self.by_scope[scope] = result
        return self.by_scope[scope]

    def gain(self, query, stddev):
        if not self.workload.targets[query.scope]:
            return 0.0
        residual, probability, index, before = self.scope_lift(query.scope)
        error = self.residual_for(query.scope)
        if query.correction is None:
            shift = error - error.mean()
            noise = stddev * math.sqrt(1 - 1 / error.size)
        else:
            shift = query.correction * query.answers(error)[0]
            noise = stddev * np.abs(query.correction[index])
        remaining = residual - probability * shift[index]
        expected = expected_abs(remaining, probability * noise).sum()
        return (before - float(expected)) / self.normalizer


def gain_bound(query, workload, total, blowfish):
    affected = len(workload.targets[query.scope])
    return affected * (4 + query.correction_bound(blowfish)) / (total * len(workload.tables))


def choose(rng, scores, bound, select_rho):
    if bound == 0:
        winners = np.flatnonzero(scores == np.max(scores))
        return int(winners[rng.integers(len(winners))])
    logits = math.sqrt(8 * select_rho) * (scores - np.max(scores)) / (2 * bound)
    weights = np.exp(logits)
    return int(rng.choice(len(scores), p=weights / weights.sum()))


def selection_scores(gains, charges, payments, gain_bounds, reference, selection_bonus):
    if selection_bonus is None:
        return gains / payments, gain_bounds / payments
    # Charges and the reference are fixed by the policy and prior transcript.
    # Adding the same candidate-specific offset on each neighbor changes no bound.
    return gains + selection_bonus * (1 - charges / reference), gain_bounds


def run(true, domain, queries, rho, seed, *, blowfish, iters, max_model_mb,
        progress=None, observe_refit=None, selection_bonus=None):
    if not math.isfinite(rho) or rho <= 0 or not math.isfinite(true.total) or true.total <= 0:
        raise ValueError("rho and the public total must be finite and positive")
    if selection_bonus is not None and (not math.isfinite(selection_bonus) or selection_bonus < 0):
        raise ValueError("selection bonus must be finite and nonnegative")
    if any(query.sensitivity(blowfish) <= 0 for query in queries):
        raise ValueError("zero-sensitivity queries belong outside noisy selection")

    workload = Workload(domain, queries)
    total = true.total
    guard = ModelGuard(domain)
    rng = np.random.default_rng(seed)
    horizon = WARM_START_SCALE * len(domain.names)
    nominal_select = (1 - MEASURE_SHARE) * rho / horizon
    nominal_measure = MEASURE_SHARE * rho / horizon
    bounds = {query: gain_bound(query, workload, total, blowfish) for query in queries}
    scope_sets = {query.scope: frozenset(query.scope) for query in queries}
    measurements = {}

    def measure(query, stddev, charge):
        answer = query.answers(true.marginal(query.scope))
        noisy = answer + rng.normal(0, stddev, answer.shape)
        if query in measurements:
            merge(measurements[query], noisy, stddev)
        else:
            measurements[query] = aim.Measurement(noisy, stddev, query.graph)
        dp_charge = query.dp**2 / (2 * stddev**2)
        return dict(query_id=query.id, clique=list(query.scope),
                    query_type="histogram" if query.graph is None else "weighted_count",
                    sensitivity=query.sensitivity(blowfish), sensitivity_dp=query.dp,
                    stddev=stddev, rho_measure=charge, same_query_dp_rho=dp_charge,
                    repeats=measurements[query].repeats)

    def fit(previous=None, iterations=iters):
        return pgm.fit_scoped(
            ((query.scope, state) for query, state in measurements.items()),
            total, iterations, domain,
            potentials=None if previous is None else previous.potentials,
        )

    warm = [measure(query, 1 / math.sqrt(nominal_measure), nominal_measure)
            for query in queries if query.graph is None and len(query.scope) == 1]
    warm_rho = spent = math.fsum(event["rho_measure"] for event in warm)
    model = fit()
    projector = projection.Projector(model, domain)
    rounds = []
    while spent < rho:
        remaining = rho - spent
        select_rho, reference, final = round_budget(remaining, nominal_select, nominal_measure)
        scopes = tuple(dict.fromkeys(query.scope for query in measurements))
        supported = tuple(map(frozenset, model.cliques))
        eligible = []
        pending_sizes = {}
        for query in queries:
            sensitivity = query.sensitivity(blowfish)
            charge = reference if final else reference * (sensitivity / math.sqrt(2))**2
            stddev = sensitivity / math.sqrt(2 * charge) if final else 1 / math.sqrt(reference)
            payment = math.fsum((select_rho, charge))
            if payment > remaining + 1e-12 * rho:
                continue
            limit = max_model_mb * min(1, math.fsum((spent, payment)) / rho)
            if not any(scope_sets[query.scope] <= clique for clique in supported):
                if query.scope not in pending_sizes:
                    pending_sizes[query.scope] = guard.size([*scopes, query.scope])
                if pending_sizes[query.scope] > limit:
                    continue
            eligible.append((query, charge, stddev, payment, limit))
        if not eligible:
            raise RuntimeError("no affordable candidate satisfies the model guard")

        lookahead = Lookahead(workload, true, projector)
        scores, score_bounds = selection_scores(
            np.array([lookahead.gain(query, stddev) for query, _, stddev, _, _ in eligible]),
            np.array([charge for _, charge, _, _, _ in eligible]),
            np.array([payment for _, _, _, payment, _ in eligible]),
            np.array([bounds[query] for query, _, _, _, _ in eligible]),
            reference, selection_bonus,
        )
        bound = float(score_bounds.max()) * (1 + 1e-12)
        index = choose(rng, scores, bound, select_rho)
        selected, charge, stddev, payment, limit = eligible[index]
        previous = selected.answers(projector(selected.scope))
        event = measure(selected, stddev, charge)
        new_model = fit(model)
        projector = projection.Projector(new_model, domain)
        change = float(np.abs(selected.answers(projector(selected.scope)) - previous).sum())
        noise = len(previous) * stddev * math.sqrt(2 / math.pi)
        annealed = not final and change <= noise
        spent = math.fsum((spent, select_rho, charge))
        event.update(
            round=len(rounds) + 1, rho_select=select_rho, rho_spent=spent,
            final_round=final, annealed=annealed, candidate_count=len(eligible),
            select_sensitivity=bound, selected_score_bound=float(score_bounds[index]),
            expected_query_l1=noise, model_change_query_l1=change,
            model_limit_mib=limit,
            model_size_mib=guard.size(tuple(dict.fromkeys(query.scope for query in measurements))),
        )
        if selection_bonus is not None:
            event.update(rho_measure_reference=reference,
                         public_score_bonus=selection_bonus * (1 - charge / reference))
        rounds.append(event)
        if progress is not None:
            progress(event)
        if observe_refit is not None:
            observe_refit(event, selected, model, new_model)
        model = new_model
        if final:
            if not math.isclose(spent, rho, rel_tol=1e-12):
                raise RuntimeError("terminal round did not exhaust the budget")
            break
        if annealed:
            nominal_select *= 4
            nominal_measure *= 4

    final_model = fit(model, iters * 5)
    return final_model, dict(warm=warm, rounds=rounds, rho_warm=warm_rho, rho_used=spent)
