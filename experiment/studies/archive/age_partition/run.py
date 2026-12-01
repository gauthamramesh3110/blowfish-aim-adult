"""Age-only disconnected partition study; isolated from existing experiments."""
import argparse
from functools import lru_cache
import hashlib
import itertools
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.sparse import csc_array

from experiment.mechanism import aim, pgm, projection, policy
from experiment.mechanism.data import Domain, encode
from experiment.mechanism.model_guard import ModelGuard
from experiment.studies.policy_comparison.adult import encoding as adult_encoding
from experiment.studies.policy_comparison.diabetes import encoding as diabetes_encoding

import jax
import jax.numpy as jnp
from mbi import Factor, CliqueVector, LinearMeasurement, MarkovRandomField, estimation, marginal_oracles

ROOT = Path("experiment/studies/archive/age_partition")
GROUP_NAMES = ("infant", "child", "teenage", "young_adult", "middle_age", "senior")
RANGES = ((0, 1), (2, 12), (13, 17), (18, 39), (40, 64), (65, None))
ARMS = ("standard_dp", "full_graph", "partition_graph")


def load(name):
    spec = adult_encoding if name == "adult" else diabetes_encoding
    records, original = encode(spec)
    age = "age" if name == "adult" else "Age"
    axis = original.names.index(age)
    if name == "adult":
        # Preserve the old five-year bins except for the approved boundary at 18.
        edges = np.asarray([15, 18, 20] + list(range(25, 100, 5)))
        raw = pd.read_csv(spec.CSV, usecols=["age"]).age.to_numpy()
        codes = np.searchsorted(edges, raw, side="right") - 1
        labels = np.searchsorted([2, 13, 18, 40, 65], edges[:-1], side="right")
        age_bins = [{"lo": int(lo), "hi": int(hi - 1)} for lo, hi in zip(edges[:-1], edges[1:])]
        sizes, bins = list(original.sizes), list(original.bins)
        sizes[axis], bins[axis] = len(edges) - 1, None
        records[:, axis] = codes
        domain = Domain(name, original.names, tuple(sizes), tuple(bins))
    else:
        # CDC age codes: 18-24, 25-29, ..., 75-79, 80+.
        labels = np.asarray([3] * 4 + [4] * 5 + [5] * 4)
        bounds = [(18,24)] + [(lo,lo+4) for lo in range(25,80,5)] + [(80,None)]
        age_bins = [{"lo": lo, "hi": hi} for lo, hi in bounds]
        domain = original
    assert len(labels) == domain.size(age)
    active = sorted(set(labels.tolist()))
    components = np.searchsorted(active, labels)
    return pgm.dataset(records, domain), domain, age, labels, components, age_bins


class GraphQuery:
    def __init__(self, shape, age_axis, groups, partition):
        self.shape = shape
        cells = int(np.prod(shape))
        if cells > policy.MAX_CELLS:
            raise ValueError("dense policy graph exceeds supported size")
        grid = np.arange(cells).reshape(shape)
        src, dst = [], []
        for axis, size in enumerate(shape):
            for i in range(size):
                for j in range(i + 1, size):
                    if partition and axis == age_axis and groups[i] != groups[j]:
                        continue
                    src.extend(np.take(grid, i, axis=axis).ravel())
                    dst.extend(np.take(grid, j, axis=axis).ravel())
        src, dst = np.asarray(src, dtype=int), np.asarray(dst, dtype=int)
        m = len(src)
        E = csc_array((np.r_[np.ones(m), -np.ones(m)],
            (np.r_[src, dst], np.r_[np.arange(m), np.arange(m)])), shape=(cells, m))
        self.edges = E
        L = (E @ E.T).toarray()
        values, vectors = eigh(L)
        keep = values > max(1e-10, float(values.max(initial=0)) * 1e-12)
        values, vectors = values[keep], vectors[:, keep]
        self.matrix = vectors.T / np.sqrt(values)[:, None]
        self.reconstruction = vectors * np.sqrt(values)[None, :]
        if m:
            # Exact maximum on ALL protected graph edges, never sampled.
            norms2 = (((vectors[src] - vectors[dst]) ** 2) / values).sum(axis=1)
            self.sensitivity = float(np.sqrt(norms2.max()))
        else:
            self.sensitivity = 0.0
        # Reconstructed cell SDs at unit transformed-coordinate noise.
        self.penalty = float(np.sqrt(np.maximum(np.diag(L), 0)).sum())
        self.L = L

    def transform(self, counts):
        return self.matrix @ np.asarray(counts).reshape(-1)


@lru_cache(maxsize=None)
def cached_graph(shape, age_axis, groups, partition):
    return GraphQuery(shape, age_axis, groups, partition)


def graph_for(clique, domain, age, components, arm):
    if arm == "standard_dp":
        return None
    axis = clique.index(age) if age in clique else -1
    return cached_graph(domain.shape(clique), axis,
        tuple(components) if axis >= 0 else (), arm == "partition_graph")


def adjust(theta, total, age, labels, group_counts, mesh=None):
    mu = marginal_oracles.message_passing_fast(theta, total, mesh=mesh)
    age_values = mu.project((age,)).values.reshape(-1)
    group_mass = jnp.zeros(len(group_counts)).at[labels].add(age_values)
    correction = jnp.log(jnp.asarray(group_counts) / jnp.maximum(group_mass, 1e-250))[labels]
    parent = theta.parent((age,))
    arrays = dict(theta.arrays)
    arrays[parent] = theta[parent] + Factor(theta.domain.project((age,)), correction).expand(theta[parent].domain)
    return CliqueVector(theta.domain, theta.cliques, arrays)


def fit(states, n, iters, domain, age, components, totals=None, potentials=None):
    measurements = [LinearMeasurement(state.values.ravel(), clique,
        stddev=float(state.stddev), query=Factor.datavector if state.graph is None else pgm.policy_query(state.graph))
        for clique, state in states.items()]
    if totals is None:
        return estimation.mirror_descent(pgm.mbi_domain(domain), measurements,
            known_total=float(n), potentials=potentials, iters=iters)
    labels = jnp.asarray(components)
    totals = jnp.asarray(totals)
    def oracle(theta, total, mesh=None):
        corrected = adjust(theta, total, age, labels, totals, mesh)
        return marginal_oracles.message_passing_fast(corrected, total, mesh=mesh)
    model = estimation.mirror_descent(pgm.mbi_domain(domain), measurements,
        known_total=float(n), potentials=potentials, iters=iters, marginal_oracle=oracle)
    # Store potentials consistent with the constrained marginals for arbitrary queries.
    corrected = adjust(model.potentials, n, age, labels, totals)
    marginals = marginal_oracles.message_passing_fast(corrected, n)
    return MarkovRandomField(potentials=corrected, marginals=marginals, total=float(n))


def run_arm(true, domain, age, components, rho, seed, arm, rounds=10, iters=1000):
    rng = np.random.default_rng(seed)
    one_way = domain.one_way()
    candidates = domain.two_way() + [cl for cl in domain.three_way() if domain.cells(cl) <= 256]
    # These totals are invariant under the PARTITION policy ONLY. Never passed to DP/full-graph arms.
    totals = (np.bincount(components, weights=true.marginal((age,)).ravel())
              if arm == "partition_graph" else None)
    assert totals is None or np.all(totals > 0)
    warm = .30 * rho / len(one_way)
    select = .10 * rho / rounds
    measure = .60 * rho / rounds
    sigma_warm, sigma_measure = 1 / np.sqrt(2 * warm), 1 / np.sqrt(2 * measure)
    epsilon = np.sqrt(8 * select)
    states = {}
    for clique in one_way:
        graph = graph_for(clique, domain, age, components, arm)
        cost = aim.measurement_cost(clique, graph, domain, "bounded")
        if cost.sensitivity == 0:
            continue
        states[clique] = aim.Measurement(aim.noisy(true.marginal(clique), sigma_warm, rng, graph, "bounded"),
            sigma_warm * cost.sensitivity, graph)
    model = fit(states, true.total, iters, domain, age, components, totals)
    guard = ModelGuard(domain)
    history, selected = [], []
    for index in range(rounds):
        start = time.perf_counter()
        projector = projection.Projector(model, domain)
        allowed, scores, graphs = [], [], []
        for clique in candidates:
            if guard.size(list(states) + [clique]) > 32:
                continue
            graph = graph_for(clique, domain, age, components, arm)
            cost = aim.measurement_cost(clique, graph, domain, "bounded")
            if cost.sensitivity == 0:
                continue
            discrepancy = float(np.abs(true.marginal(clique) - projector(clique)).sum())
            expected = np.sqrt(2 / np.pi) * sigma_measure * cost.sensitivity * cost.penalty
            allowed.append(clique); graphs.append(graph); scores.append(discrepancy - expected)
        scores = np.asarray(scores)
        probability = np.exp(epsilon * (scores - scores.max()) / 4.0)  # score sensitivity = 2
        choice = rng.choice(len(allowed), p=probability / probability.sum())
        clique, graph = allowed[choice], graphs[choice]
        cost = aim.measurement_cost(clique, graph, domain, "bounded")
        values = aim.noisy(true.marginal(clique), sigma_measure, rng, graph, "bounded")
        sd = sigma_measure * cost.sensitivity
        if clique in states:
            states[clique].add(values, sd)
        else:
            states[clique] = aim.Measurement(values, sd, graph)
        model = fit(states, true.total, iters, domain, age, components, totals, model.potentials)
        selected.append(clique)
        history.append({"round": index + 1, "clique": list(clique),
                        "sensitivity": cost.sensitivity, "seconds": time.perf_counter() - start})
        print(" ROUND", index + 1, arm, clique, flush=True)
    final = fit(states, true.total, iters * 5, domain, age, components, totals, model.potentials)
    return final, history


def evaluate(true, model, domain, age, labels):
    projector = projection.Projector(model, domain)
    actual, estimated = true.marginal((age,)).ravel(), projector((age,)).ravel()
    real_groups = np.bincount(labels, weights=actual, minlength=6)
    fitted_groups = np.bincount(labels, weights=estimated, minlength=6)
    occupied = np.unique(labels)
    tables = []
    for clique in domain.three_way():
        error = float(np.abs(true.marginal(clique) - projector(clique)).sum() / true.total)
        tables.append({"clique": list(clique), "age_included": age in clique, "l1": error})
    age_tables = [row["l1"] for row in tables if row["age_included"]]
    return {
        "partition_mae_records": float(np.abs(fitted_groups - real_groups)[occupied].mean()),
        "partition_l1": float(np.abs(fitted_groups - real_groups).sum() / true.total),
        "partition_counts": [{"group": name, "true": float(x), "estimated": float(y), "absolute_error": float(abs(x-y)),
                             "domain_present": i in occupied}
                            for i, (name, x, y) in enumerate(zip(GROUP_NAMES, real_groups, fitted_groups))],
        "age_histogram_mae_records": float(np.abs(estimated - actual).mean()),
        "age_histogram_l1": float(np.abs(estimated - actual).sum() / true.total),
        "age_histogram_true": actual.tolist(), "age_histogram_estimated": estimated.tolist(),
        "three_way_age_l1": float(np.mean(age_tables)),
        "three_way_all_l1": float(np.mean([row["l1"] for row in tables])),
        "three_way_tables": tables,
    }


def checks():
    shape, groups = (5, 3), (0, 0, 1, 1, 1)
    graph = cached_graph(shape, 0, groups, True)
    np.testing.assert_allclose(np.linalg.norm(graph.matrix @ graph.edges.toarray(), axis=0).max(),
                               graph.sensitivity, rtol=1e-10)
    P = graph.reconstruction @ graph.matrix
    assert np.linalg.matrix_rank(P, tol=1e-8) == 13
    rng = np.random.default_rng(99)
    x = rng.integers(1, 20, size=shape).astype(float)
    means = np.zeros(shape)
    for group in (0, 1):
        rows = np.asarray(groups) == group
        means[rows] = x[rows].mean()
    np.testing.assert_allclose((graph.reconstruction @ graph.transform(x)).reshape(shape) + means, x, atol=1e-9)
    # Protected substitutions preserve group totals; cross-group substitution does not.
    src = graph.edges.indices[graph.edges.indptr[:-1]]
    dst = graph.edges.indices[graph.edges.indptr[:-1] + 1]
    full_groups = np.repeat(groups, shape[1])
    assert np.all(full_groups[src] == full_groups[dst])
    # Meaningful PGM check: all inferred marginals and arbitrary projections agree under exact totals.
    domain = Domain("toy", ("age", "category"), shape)
    labels = np.asarray(groups)
    totals = np.bincount(labels, weights=x.sum(axis=1))
    states = {("age",): aim.Measurement(x.sum(axis=1), 1, None),
              ("category",): aim.Measurement(x.sum(axis=0), 1, None),
              domain.names: aim.Measurement(graph.transform(x), 1, graph)}
    model = fit(states, float(x.sum()), 500, domain, "age", labels, totals)
    estimated = projection.Projector(model, domain)(("age",))
    np.testing.assert_allclose(np.bincount(labels, weights=estimated), totals, atol=1e-8)
    np.testing.assert_allclose(projection.Projector(model, domain)(domain.names),
                               np.asarray(model.project(domain.names).values), atol=1e-8)
    np.testing.assert_allclose(np.asarray(model.project(domain.names).values), x, atol=.05)
    print("PASS exact edge sensitivity, disconnected nullspace, reconstruction, group invariants, constrained PGM", flush=True)


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["adult", "diabetes"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[20, 21, 22])
    parser.add_argument("--rho", type=float, default=.04)
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        checks(); return
    true, domain, age, labels, components, age_bins = load(args.dataset)
    path = ROOT / "results" / (args.dataset + ".json")
    metadata = {
        "study": "age_partition", "dataset": args.dataset, "rows": int(true.total),
        "ranges": {name: list(bounds) for name, bounds in zip(GROUP_NAMES, RANGES)},
        "policy": "bounded single-coordinate substitutions; complete within age group, none across; other attributes full",
        "domain": dict(zip(domain.names, domain.sizes)), "age_bins": age_bins, "age_bin_groups": labels.tolist(),
        "rho": args.rho, "seeds": args.seeds, "arms": list(ARMS),
        "settings": {"rounds": args.rounds, "iters": args.iters, "final_iters": 5 * args.iters,
                     "warm_share": .3, "selection_share": .1, "measurement_share": .6,
                     "max_three_cells": 256, "max_model_mb": 32},
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "dataset_sha256": hashlib.sha256((Path("dataset") / (args.dataset + ".csv")).read_bytes()).hexdigest(),
        "dependency_sha256": {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in (
            "experiment/mechanism/aim.py", "experiment/mechanism/pgm.py", "experiment/mechanism/projection.py",
            "experiment/mechanism/model_guard.py", "experiment/mechanism/policy.py", "experiment/mechanism/data.py",
            "experiment/studies/policy_comparison/adult/encoding.py", "experiment/studies/policy_comparison/diabetes/encoding.py")},
        "environment": {"jax": jax.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "sampling": "none; evaluate fitted PGM to avoid sampling noise",
        "status": "exploratory; three paired algorithm seeds at one budget, not an equivalence study",
        "runs": [],
    }
    if path.exists():
        document = json.loads(path.read_text())
        assert {k:v for k,v in document.items() if k != "runs"} == {k:v for k,v in metadata.items() if k != "runs"}, "resume metadata mismatch"
    else:
        document = metadata
    complete = {(row["seed"], row["arm"]) for row in document["runs"]}
    order_rng = np.random.default_rng(20261014)
    for seed in args.seeds:
        arms = list(ARMS); order_rng.shuffle(arms)
        for arm in arms:
            if (seed, arm) in complete:
                continue
            print("START", args.dataset, seed, arm, flush=True)
            start = time.perf_counter()
            model, history = run_arm(true, domain, age, components, args.rho, seed, arm, args.rounds, args.iters)
            outcome = evaluate(true, model, domain, age, labels)
            if arm == "partition_graph":
                assert outcome["partition_mae_records"] < 1e-5
            document["runs"].append({"seed": seed, "arm": arm, "rho": args.rho, **outcome,
                                    "seconds": time.perf_counter() - start, "history": history})
            save(path, document)
            print("DONE", args.dataset, seed, arm, "age3", outcome["three_way_age_l1"],
                  "groupMAE", outcome["partition_mae_records"], "seconds", time.perf_counter()-start, flush=True)


if __name__ == "__main__":
    main()
