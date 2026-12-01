"""Opt-in age-path experiment: transform both SELECT residuals and releases."""
import time

import numpy as np
from mbi.junction_tree import hypothetical_model_size

from experiment.mechanism import aim, pgm, policy, projection
from experiment.mechanism.model_guard import ModelGuard


def score_sensitivity(graph, radii):
    """L1 edge bound of Q, exact over symmetry orbits for one path x cliques.

    The anchor output is zero on bounded substitutions. Edge currents are
    invariant under a change of grounding and under complete-axis permutations.
    Keep all path positions, and one 0->1 edge per complete coordinate.
    """
    if graph.relation != 'bounded' or any(r not in (None, 1) for r in radii):
        raise ValueError('SELECT calibration supports bounded theta=1/full graphs')
    paths=[j for j,(n,r) in enumerate(zip(graph.shape,radii)) if r==1 and n>1]
    if len(paths)>1:
        raise ValueError('at most one path attribute is supported')
    path=paths[0] if paths else None
    sources,targets=[],[]
    for axis,size in enumerate(graph.shape):
        if size<2:continue
        positions=range(size-1) if axis==path else range(graph.shape[path]) if path is not None else [0]
        for position in positions:
            first=[0]*len(graph.shape);second=first.copy()
            if axis==path:
                first[axis]=position;second[axis]=position+1
            else:
                if path is not None:first[path]=second[path]=position
                second[axis]=1
            sources.append(np.ravel_multi_index(tuple(first),graph.shape))
            targets.append(np.ravel_multi_index(tuple(second),graph.shape))
    if not sources:return 0.0
    levels=graph.inverse[:,sources]-graph.inverse[:,targets]
    columns=np.asarray(graph.P_G.T@levels)
    bound=float(np.abs(columns).sum(axis=0).max())
    return float(np.nextafter(bound*(1+1e-10),np.inf))


def transformed_score(graph, actual, fitted, sigma):
    discrepancy=float(np.abs(graph.transform(np.asarray(actual)-np.asarray(fitted))).sum())
    noise=float(np.sqrt(2/np.pi)*sigma*graph.sensitivity*graph.P_G.shape[1])
    return discrepancy-noise,noise


def run(true, domain, thresholds, rho, seed, relation='bounded',
        optimized=True, three_way=False, rounds=10, iters=1000,
        max_three_cells=256, max_model_mb=32, range_guard=1.1,
        range_weight=0.15, selection_share=0.45, measurement='policy', residual=False,
        warm_share=0.1):
    """Matched fixed-round pipeline; SELECT and MEASURE use the same Q_G.

    Selection uses one common maximum L1 edge bound over feasible candidates.
    Gaussian measurement and all fitting/settings remain the preceding control.
    """
    if relation != 'bounded' or measurement != 'policy' or optimized or residual:
        raise ValueError('this ablation requires bounded, unoptimized policy measurements')
    if any(theta != 1 for theta in thresholds.values()):
        raise ValueError('this ablation supports theta=1 only')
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
        graph = policy.graph(clique,domain,thresholds,relation)
        measurements[clique] = aim.Measurement(
            aim.noisy(true.marginal(clique), sigma_warm, rng, graph, relation),
            sigma_warm * graph.sensitivity, graph)
    model = pgm.fit(measurements, n_hat, iters, domain)
    graphs, select_bounds = {}, {}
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
                graphs[clique] = policy.graph(clique,domain,thresholds,relation)
            graph = graphs[clique]
            if clique not in select_bounds:
                select_bounds[clique] = score_sensitivity(graph,tuple(thresholds.get(a) for a in clique))
            score, noise = transformed_score(graph,true.marginal(clique),projector(clique),sigma_measure)
            allowed.append(clique)
            scores.append(score)
        if not allowed:
            raise RuntimeError('no feasible measurement candidates')
        scores = np.asarray(scores)
        common_sensitivity = max(select_bounds[cl] for cl in allowed)
        if common_sensitivity <= 0:raise RuntimeError('no protected changes in candidates')
        probabilities = np.exp(epsilon_select * (scores - scores.max()) / (2*common_sensitivity))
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
                        'select_common_l1_sensitivity': common_sensitivity,
                        'selected_query_l1_sensitivity': select_bounds[clique],
                        'expected_transformed_l1': float(np.sqrt(2/np.pi)*stddev*graph.P_G.shape[1]),
                        'transformed_dimensions': graph.P_G.shape[1],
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
