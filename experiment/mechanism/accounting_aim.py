"""Baseline AIM with either scalar or coordinate-exposure stopping.

Only bounded product-policy measurements are supported. Existing aim.run is
not modified; this module reuses its selector whenever the full bank fits.
"""
import hashlib
import numpy as np

from experiment.mechanism import aim, pgm, policy
from experiment.mechanism.exposure_accounting import BudgetPlan, Ledger, audit


def _select_subset(true, model, domain, sigma, epsilon, rng, graphs, allowed):
    scores = []
    for clique in allowed:
        cost = aim.measurement_cost(clique, graphs[clique], domain, "bounded")
        error = np.abs(true.marginal(clique) - pgm.project(model, clique, domain)).sum()
        expected_noise = np.sqrt(2 / np.pi) * sigma * cost.sensitivity * cost.penalty
        scores.append(error - expected_noise)
    scores = np.asarray(scores)
    probability = np.exp(epsilon * (scores - scores.max()) / 4.0)
    return allowed[rng.choice(len(allowed), p=probability / probability.sum())]


def run(true, domain, thresholds, rho, seed, *, mode="scalar", rounds=10,
        iters=1000, relation="bounded", progress=None):
    if relation != "bounded":
        raise ValueError("attribute accounting supports only bounded product neighbors")
    if not isinstance(iters, int) or iters < 1:
        raise ValueError("iters must be a positive integer")
    policy.validate(domain, thresholds)
    plan = BudgetPlan(rho, tuple(domain.names), rounds)
    ledger = Ledger(plan, mode)
    rng = np.random.default_rng(seed)
    one_way = domain.one_way()
    candidates = domain.two_way()
    graphs = {cl: policy.graph(cl, domain, thresholds, "bounded")
              for cl in one_way + candidates}
    # Preserve the baseline expressions, including their floating-point order.
    rho_warm = .10 * rho / len(one_way)
    rho_round = .90 * rho / rounds
    sigma_warm = 1 / np.sqrt(2 * rho_warm)
    sigma_measure = 1 / np.sqrt(rho_round)
    epsilon_select = np.sqrt(4 * rho_round)
    measurements = {}
    release_hashes = []
    for clique in one_way:
        ledger.warm(clique[0])
        graph = graphs[clique]
        cost = aim.measurement_cost(clique, graph, domain, "bounded")
        values = aim.noisy(true.marginal(clique), sigma_warm, rng, graph, "bounded")
        measurements[clique] = aim.Measurement(values, sigma_warm*cost.sensitivity, graph)
        release_hashes.append(hashlib.sha256(values.tobytes()).hexdigest())
    model = pgm.fit(measurements, true.total, iters, domain)
    selected, history = [], []
    # SELECT is charged to every coordinate, so this bound is public and finite.
    for _ in range(plan.cap // plan.select + 1):
        allowed = [cl for cl in candidates if ledger.affordable(cl)]
        if not allowed:
            break
        ledger.selection()
        if len(allowed) == len(candidates):
            clique = aim.select(true, model, domain, sigma_measure, epsilon_select,
                                rng, graphs, "bounded")
        else:
            clique = _select_subset(true, model, domain, sigma_measure,
                                    epsilon_select, rng, graphs, allowed)
        ledger.measurement(clique)
        selected.append(clique)
        graph = graphs[clique]
        cost = aim.measurement_cost(clique, graph, domain, "bounded")
        values = aim.noisy(true.marginal(clique), sigma_measure, rng, graph, "bounded")
        release_hashes.append(hashlib.sha256(values.tobytes()).hexdigest())
        stddev = sigma_measure * cost.sensitivity
        if clique in measurements:
            measurements[clique].add(values, stddev)
        else:
            measurements[clique] = aim.Measurement(values, stddev, graph)
        model = pgm.fit(measurements, true.total, iters, domain,
                        potentials=model.potentials)
        event = {"round": len(selected), "clique": list(clique),
                 "feasible_candidates": len(allowed),
                 "scalar_rho": plan.rho_for(ledger.scalar),
                 "max_attribute_rho": plan.rho_for(max(ledger.exposure.values())),
                 "measurement_stddev": float(stddev)}
        history.append(event)
        if progress is not None:
            progress(event)
    else:
        raise RuntimeError("accounting filter did not stop within the public bound")
    if mode == "scalar" and len(selected) != rounds:
        raise RuntimeError("scalar control failed to reproduce the fixed-round budget")
    final = pgm.fit(measurements, true.total, iters*5, domain,
                    potentials=model.potentials)
    summary = ledger.summary()
    audit(summary)
    return final, selected, {
        "accounting": summary, "rounds": history,
        "stop_reason": "no_affordable_candidate", "release_sha256": release_hashes,
        "baseline_rounds": rounds, "actual_rounds": len(selected),
        "unique_pairs": len(set(selected)), "repeated_pairs": len(selected)-len(set(selected)),
    }
