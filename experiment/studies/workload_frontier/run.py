"""Fit the workload-frontier grid: two arms × five α × three ρ × five seeds.

Run from the repository root with an interpreter whose JAX loads:

    python -B -m experiment.studies.workload_frontier.run --check
    python -B -m experiment.studies.workload_frontier.run --pilot
    python -B -m experiment.studies.workload_frontier.run --sweep --workers 4

Each case is saved as its own JSON file and skipped on resume when its
metadata matches. Workers use distinct JAX caches.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time


ROOT = Path("experiment/studies/workload_frontier")
MODULE = "experiment.studies.workload_frontier.run"
ARCHIVE = Path("experiment/studies/archive/age_adaptive_aim/results/cases")
ARMS = ("standard_dp", "blowfish")
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
RHOS = (0.01, 0.0025, 0.04)  # primary budget first
SEEDS = (10, 11, 12, 13, 14)
THETA = 1
SETTINGS = dict(iters=1000, max_three_cells=256, max_model_mb=32)
SOURCES = (
    "experiment/mechanism/adaptive_aim.py", "experiment/mechanism/range_workload.py",
    "experiment/mechanism/aim.py", "experiment/mechanism/pgm.py",
    "experiment/mechanism/policy.py", "experiment/mechanism/projection.py",
    "experiment/mechanism/model_guard.py", "experiment/mechanism/data.py",
    "experiment/evaluation/range_workload.py",
    "experiment/studies/policy_comparison/adult/encoding.py",
    str(ROOT / "run.py"),
)
AGE_EDGES = [15, 18, 20] + list(range(25, 100, 5))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def grid():
    return [(rho, seed, alpha, arm)
            for rho in RHOS for seed in SEEDS for alpha in ALPHAS for arm in ARMS]


def case_path(rho, seed, alpha, arm):
    return ROOT / "results" / "cases" / f"{arm}-a{alpha:g}-{rho:g}-{seed}.json"


def load():
    """Adult with the archived 17-bin age encoding (15–17, 18–19, 20–24, …, 90–94)."""
    import numpy as np
    import pandas as pd

    from experiment.mechanism import pgm
    from experiment.mechanism.data import Domain, encode
    from experiment.studies.policy_comparison.adult import encoding

    records, original = encode(encoding)
    axis = original.names.index("age")
    edges = np.asarray(AGE_EDGES)
    raw = pd.read_csv(encoding.CSV, usecols=["age"]).age.to_numpy()
    records[:, axis] = np.searchsorted(edges, raw, side="right") - 1
    sizes, bins = list(original.sizes), list(original.bins)
    sizes[axis], bins[axis] = len(edges) - 1, None
    domain = Domain("adult", original.names, tuple(sizes), tuple(bins))
    age_bins = [dict(lo=int(lo), hi=int(hi - 1)) for lo, hi in zip(edges[:-1], edges[1:])]
    return pgm.dataset(records, domain), domain, age_bins


def check():
    """Checks 2–5 of the protocol; checks 1 and 6 run with ``--pilot``."""
    import math

    import numpy as np

    from experiment.mechanism import policy, range_workload as rw

    rng = np.random.default_rng(0)

    # 2. Range operator against brute-force interval sums.
    values = rng.normal(size=(6, 3, 2))
    for axis in range(3):
        size = values.shape[axis]
        brute = np.stack([np.take(values, range(lo, hi), axis=axis).sum(axis=axis)
                          for lo, hi in zip(*rw.intervals(size))], axis=axis)
        np.testing.assert_allclose(rw.view(values, axis), brute)
        np.testing.assert_allclose(rw.operator(values.shape, axis) @ values.ravel(),
                                   brute.ravel())
    print("PASS 2: range view equals brute-force interval sums", flush=True)

    true, domain, _ = load()
    thresholds = {"age": THETA}

    # 3. Identity view reproduces the existing cell penalties.
    for clique in [("age", "sex"), ("age", "race", "sex"), ("education.num", "income")]:
        graph = policy.graph(clique, domain, thresholds, "bounded")
        laplacian = (graph.P_G @ graph.P_G.T).toarray()
        np.testing.assert_allclose(np.sqrt(np.diag(laplacian)).sum(), graph.penalty)
        assert np.isclose(np.sqrt(np.ones(domain.cells(clique))).sum(), domain.cells(clique))
    print("PASS 3: cell-view penalties equal the existing penalties", flush=True)

    # 4. Monte Carlo expected range-view noise L1 after reconstruction.
    clique = ("age", "sex")
    shape, axis = domain.shape(clique), 0
    graph = policy.graph(clique, domain, thresholds, "bounded")
    laplacian = (graph.P_G @ graph.P_G.T).toarray()
    draws = 20_000
    for name, sensitivity, covariance in [
            ("standard DP", math.sqrt(2), None),
            ("Blowfish", graph.sensitivity, laplacian)]:
        expected = rw.expected_l1_factor(sensitivity, rw.penalty(shape, axis, covariance))
        if covariance is None:
            noise = rng.normal(0, sensitivity, (draws, graph.cells))
        else:
            edge_noise = rng.normal(0, sensitivity, (draws, graph.P_G.shape[1]))
            noise = np.asarray(graph.P_G @ edge_noise.T).T
        observed = np.mean([rw.l1(z.reshape(shape), axis) for z in noise])
        assert abs(observed / expected - 1) < 0.01, (name, observed, expected)
        print(f"PASS 4: {name} range noise L1 expected {expected:.3f}, "
              f"Monte Carlo {observed:.3f}", flush=True)

    # 5. Residual sensitivity under one bounded replacement.
    worst = 0.0
    for _ in range(5_000):
        shape = (17, int(rng.integers(2, 6)), int(rng.integers(2, 4)))
        counts = rng.integers(0, 5, size=shape).astype(float)
        model = rng.uniform(0, 5, size=shape)
        u = np.unravel_index(rng.choice(counts.size, p=(counts / counts.sum()).ravel()), shape)
        v = tuple(int(rng.integers(0, s)) for s in shape)
        neighbour = counts.copy()
        neighbour[u] -= 1
        neighbour[v] += 1
        for difference, axis in [(counts - model, 0), (counts - model, 1)]:
            moved = neighbour - model
            worst = max(worst, abs(rw.l1(moved, axis) - rw.l1(difference, axis)),
                        abs(np.abs(moved).sum() - np.abs(difference).sum()))
    assert worst <= 2 + 1e-9, worst
    print(f"PASS 5: largest residual change under replacement {worst:.3f} <= 2", flush=True)


def metadata():
    import jax
    import numpy as np
    import pandas as pd

    from experiment.mechanism import adaptive_aim

    return dict(dataset="adult", dataset_sha256=digest("dataset/adult.csv"),
                age_edges=AGE_EDGES, range_attribute="age", theta=THETA,
                settings=SETTINGS, measurement_share=adaptive_aim.MEASURE_SHARE,
                source_sha256={source: digest(source) for source in SOURCES},
                environment=dict(python=platform.python_version(), jax=jax.__version__,
                                 numpy=np.__version__, pandas=pd.__version__,
                                 platform=platform.platform()))


def fit_cases(cases):
    import jax

    from experiment.evaluation import range_workload
    from experiment.mechanism import adaptive_aim

    true, domain, _ = load()
    meta = metadata()
    for rho, seed, alpha, arm in cases:
        path = case_path(rho, seed, alpha, arm)
        case = dict(rho=rho, seed=seed, alpha=alpha, arm=arm)
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["metadata"] != meta or saved["case"] != case:
                raise ValueError(f"resume metadata changed for {path}")
            continue
        print(f"START {arm} alpha={alpha:g} rho={rho:g} seed={seed}", flush=True)
        started = time.perf_counter()
        thresholds = None if arm == "standard_dp" else {"age": THETA}
        model, diagnostics = adaptive_aim.run(
            true, domain, thresholds, rho, seed, range_weight=alpha,
            range_attributes=("age",),
            range_tables=[cl for cl in domain.three_way() if "age" in cl], **SETTINGS)
        metrics = range_workload.evaluate(true, model, domain, "age")
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        save(path, dict(metadata=meta, case=case,
                        outcome=dict(metrics=metrics, seconds=time.perf_counter() - started,
                                     peak_rss_mib=peak, **diagnostics)))
        print(f"DONE {arm} alpha={alpha:g} rho={rho:g} seed={seed} "
              f"E_C={metrics['cell_error']:.4f} E_R={metrics['range_error']:.4f} "
              f"seconds={time.perf_counter() - started:.0f}", flush=True)
        del model
        jax.clear_caches()


def pilot():
    """Checks 1 and 6: α=0 reproduces the archived adaptive fits."""
    cases = [(0.01, 10, 0.0, arm) for arm in ARMS]
    fit_cases(cases)
    archived_arm = dict(standard_dp="standard_dp", blowfish="threshold_graph")
    pairs = dict(cell_error="three_way_all_l1", attribute_cell_error="three_way_age_l1",
                 range_mae_records="age_range_mae_records",
                 histogram_mae_records="age_histogram_mae_records")
    for case in cases:
        new = json.loads(case_path(*case).read_text(encoding="utf-8"))["outcome"]
        old = json.loads((ARCHIVE / f"{archived_arm[case[3]]}-0.01-10.json")
                         .read_text(encoding="utf-8"))["outcome"]
        same_schedule = ([r["clique"] for r in new["rounds"]]
                         == [r["clique"] for r in old["rounds"]])
        print(f"{case[3]}: archived selections reproduced = {same_schedule} "
              f"({len(new['rounds'])} vs {len(old['rounds'])} rounds)", flush=True)
        for key, old_key in pairs.items():
            print(f"  {key}: new {new['metrics'][key]:.6f} archived "
                  f"{old['metrics'][old_key]:.6f}", flush=True)


def launch(*args, cache):
    env = os.environ.copy()
    env.update(BLOWFISH_JAX_CACHE=f".jaxcache-workload-frontier-{cache}",
               OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    subprocess.run([sys.executable, "-B", "-m", MODULE, *args], env=env, check=True)


def sweep(workers):
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(launch, "--worker", str(i), "--workers", str(workers),
                                   cache=f"worker-{i}") for i in range(workers)]
        for future in futures:
            future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--sweep", action="store_true")
    mode.add_argument("--worker", type=int)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.check:
        check()
    elif args.pilot:
        pilot()
    elif args.sweep:
        sweep(args.workers)
    else:
        fit_cases(grid()[args.worker::args.workers])


if __name__ == "__main__":
    main()
