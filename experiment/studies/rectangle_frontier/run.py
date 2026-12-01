"""Fit the rectangle-frontier grid: two arms × three α × three ρ × five seeds.

Run from the repository root with an interpreter whose JAX loads:

    python -B -m experiment.studies.rectangle_frontier.run --check
    python -B -m experiment.studies.rectangle_frontier.run --pilot
    python -B -m experiment.studies.rectangle_frontier.run --sweep --workers 4

Each case is saved as its own JSON file and skipped on resume when its
metadata matches. Workers use distinct JAX caches and, on Linux, disjoint CPU
cores.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import time


ROOT = Path("experiment/studies/rectangle_frontier")
MODULE = "experiment.studies.rectangle_frontier.run"
ARMS = ("standard_dp", "blowfish")
ALPHAS = (0.0, 0.5, 1.0)
RHOS = (0.01, 0.0025, 0.04)  # primary budget first
SEEDS = (10, 11, 12, 13, 14)
SETTINGS = dict(iters=1000, max_three_cells=256, max_model_mb=32)
SOURCES = (
    "experiment/mechanism/adaptive_aim.py", "experiment/mechanism/range_workload.py",
    "experiment/mechanism/aim.py", "experiment/mechanism/pgm.py",
    "experiment/mechanism/policy.py", "experiment/mechanism/projection.py",
    "experiment/mechanism/model_guard.py", "experiment/mechanism/data.py",
    "experiment/evaluation/range_workload.py", "experiment/studies/sweep.py",
    "experiment/studies/policy_comparison/adult/encoding.py",
    "experiment/studies/policy_comparison/adult/policy_spec.py",
    str(ROOT / "run.py"),
)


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
    from experiment.studies.sweep import load_dataset

    true, domain, thresholds = load_dataset("adult")
    ordered = tuple(name for name in domain.names if name in thresholds)
    tables = list(itertools.combinations(ordered, 2))
    return true, domain, thresholds, ordered, tables


def check():
    """Checks 1–4 of the protocol; check 5 runs with ``--pilot``."""
    import math

    import numpy as np

    from experiment.mechanism import policy, range_workload as rw

    rng = np.random.default_rng(0)
    true, domain, thresholds, ordered, tables = load()

    # 1. Separable penalty against the dense reference.
    for clique in [("age", "sex"), ("age", "hours.per.week"), ("age", "race", "sex"),
                   ("capital.gain", "sex", "income"), ("education.num", "hours.per.week"),
                   ("age", "education.num", "income")]:
        graph = policy.graph(clique, domain, thresholds, "bounded")
        covariance = (graph.P_G @ graph.P_G.T).toarray()
        shape = domain.shape(clique)
        axes = tuple(i for i, attr in enumerate(clique) if attr in ordered)
        radii = tuple(thresholds.get(attr) for attr in clique)
        np.testing.assert_allclose(rw.separable_penalty(shape, axes, radii),
                                   rw.penalty(shape, axes, covariance))
        np.testing.assert_allclose(rw.separable_penalty(shape, axes, None),
                                   rw.penalty(shape, axes, None))
    print("PASS 1: separable penalty equals dense reference for both arms", flush=True)

    # 2. Range view against brute-force interval sums, one and two axes.
    values = rng.normal(size=(5, 4, 3))
    for axes in [(0,), (1,), (0, 2), (1, 2)]:
        expected = values
        for axis in axes:
            size = expected.shape[axis]
            expected = np.stack([np.take(expected, range(lo, hi), axis=axis).sum(axis=axis)
                                 for lo, hi in zip(*rw.intervals(size))], axis=axis)
        np.testing.assert_allclose(rw.view(values, axes), expected)
        np.testing.assert_allclose(rw.operator(values.shape, axes) @ values.ravel(),
                                   expected.ravel())
    print("PASS 2: range view equals brute-force interval sums", flush=True)

    # 3. Monte Carlo expected rectangle noise after reconstruction.
    clique = ("age", "education.num")
    shape, axes = domain.shape(clique), (0, 1)
    graph = policy.graph(clique, domain, thresholds, "bounded")
    radii = tuple(thresholds.get(attr) for attr in clique)
    draws = 4_000
    for name, sensitivity, arm_radii in [("standard DP", math.sqrt(2), None),
                                         ("Blowfish", graph.sensitivity, radii)]:
        expected = rw.expected_l1_factor(sensitivity, rw.separable_penalty(shape, axes, arm_radii))
        if arm_radii is None:
            noise = rng.normal(0, sensitivity, (draws, graph.cells))
        else:
            noise = np.asarray(graph.P_G @ rng.normal(0, sensitivity,
                                                      (graph.P_G.shape[1], draws))).T
        observed = np.mean([rw.l1(z.reshape(shape), axes) for z in noise])
        assert abs(observed / expected - 1) < 0.02, (name, observed, expected)
        print(f"PASS 3: {name} rectangle noise L1 expected {expected:.2f}, "
              f"Monte Carlo {observed:.2f}", flush=True)

    # 4. Residual sensitivity under one bounded replacement.
    worst = 0.0
    for _ in range(3_000):
        shape = tuple(int(s) for s in rng.integers(2, 9, size=3))
        counts = rng.integers(0, 5, size=shape).astype(float)
        model = rng.uniform(0, 5, size=shape)
        u = np.unravel_index(rng.choice(counts.size, p=(counts / counts.sum()).ravel()), shape)
        v = tuple(int(rng.integers(0, s)) for s in shape)
        neighbour = counts.copy()
        neighbour[u] -= 1
        neighbour[v] += 1
        for axes in [(0,), (0, 1), (0, 1, 2)]:
            worst = max(worst, abs(rw.l1(neighbour - model, axes) - rw.l1(counts - model, axes)))
    assert worst <= 2 + 1e-9, worst
    print(f"PASS 4: largest range-residual change under replacement {worst:.3f} <= 2", flush=True)


def metadata(thresholds, tables):
    import jax
    import numpy as np
    import pandas as pd

    from experiment.mechanism import adaptive_aim

    return dict(dataset="adult", dataset_sha256=digest("dataset/adult.csv"),
                thresholds=thresholds, range_tables=[list(t) for t in tables],
                settings=SETTINGS, measurement_share=adaptive_aim.MEASURE_SHARE,
                source_sha256={source: digest(source) for source in SOURCES},
                environment=dict(python=platform.python_version(), jax=jax.__version__,
                                 numpy=np.__version__, pandas=pd.__version__,
                                 platform=platform.platform()))


def fit_cases(cases):
    import jax

    from experiment.evaluation import range_workload
    from experiment.mechanism import adaptive_aim

    true, domain, thresholds, ordered, tables = load()
    meta = metadata(thresholds, tables)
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
        model, diagnostics = adaptive_aim.run(
            true, domain, None if arm == "standard_dp" else thresholds, rho, seed,
            range_weight=alpha, range_attributes=ordered, range_tables=tables, **SETTINGS)
        metrics = range_workload.evaluate_ranges(true, model, domain, ordered, tables)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        seconds = time.perf_counter() - started
        save(path, dict(metadata=meta, case=case,
                        outcome=dict(metrics=metrics, seconds=seconds, peak_rss_mib=peak,
                                     **diagnostics)))
        print(f"DONE {arm} alpha={alpha:g} rho={rho:g} seed={seed} "
              f"E_C={metrics['cell_error']:.4f} E_R={metrics['range_error']:.5f} "
              f"seconds={seconds:.0f} peak_MiB={peak:.0f}", flush=True)
        del model
        jax.clear_caches()


def pilot():
    fit_cases([(0.01, 10, 1.0, arm) for arm in ARMS])


def launch(index, workers):
    env = os.environ.copy()
    env.update(BLOWFISH_JAX_CACHE=f".jaxcache-rectangle-frontier-worker-{index}",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    command = [sys.executable, "-B", "-m", MODULE, "--worker", str(index),
               "--workers", str(workers)]
    cores = os.cpu_count() or workers
    share = max(1, cores // workers)
    if shutil.which("taskset"):
        command = ["taskset", "-c", f"{index * share}-{index * share + share - 1}", *command]
    subprocess.run(command, env=env, check=True)


def sweep(workers):
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for future in [executor.submit(launch, i, workers) for i in range(workers)]:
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
