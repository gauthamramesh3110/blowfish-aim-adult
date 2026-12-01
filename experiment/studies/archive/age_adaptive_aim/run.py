"""Run the Adult-only adaptive AIM comparison with resumable cases."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


ROOT = Path("experiment/studies/archive/age_adaptive_aim")
MODULE = "experiment.studies.archive.age_adaptive_aim.run"
RHOS = (0.0025, 0.01, 0.04)
SEEDS = (10, 11, 12, 13, 14)
ARMS = ("standard_dp", "threshold_graph")
SETTINGS = dict(iters=1000, max_three_cells=256, max_model_mb=32)
METRICS = ("age_range_mae_records", "age_histogram_mae_records",
           "three_way_age_l1", "three_way_all_l1", "age_range_multi_bin_mae_records")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def available_memory_mib():
    if sys.platform != "win32":
        return None

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (field, ctypes.c_uint64) for field in
            ("total", "available", "page_total", "page_available",
             "virtual_total", "virtual_available", "extended_available")
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return status.available / 2**20
    return None


def peak_working_set_mib():
    if sys.platform != "win32":
        return None

    class Counters(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [
            (field, ctypes.c_size_t) for field in
            ("peak_working_set", "working_set", "peak_paged", "paged",
             "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")
        ]

    process = ctypes.windll.kernel32.GetCurrentProcess
    process.restype = ctypes.c_void_p
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = (ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_uint32)
    counters = Counters()
    counters.size = ctypes.sizeof(counters)
    if get_memory(process(), ctypes.byref(counters), counters.size):
        return counters.peak_working_set / 2**20
    return None


def case_path(rho, seed, arm):
    return ROOT / "results" / "cases" / f"{arm}-{rho:g}-{seed}.json"


def check():
    import numpy as np

    from experiment.mechanism import adaptive_aim, aim

    nominal = adaptive_aim.round_budget(.003, .0001, .0009)
    np.testing.assert_allclose(nominal[:2], [.0001, .0009])
    assert not nominal[2]
    select, measure, final = adaptive_aim.round_budget(.0015, .0001, .0009)
    np.testing.assert_allclose([select, measure], [.00015, .00135])
    assert final
    state = aim.Measurement(np.array([2., 0.]), 2.)
    adaptive_aim.merge(state, np.array([5., 5.]), 1.)
    np.testing.assert_allclose(state.values, [4.4, 4.])
    np.testing.assert_allclose(state.stddev, np.sqrt(.8))
    print("PASS budget transition, terminal split, and unequal-variance pooling", flush=True)


def fit_cases(grid):
    import jax
    import numpy as np
    import pandas as pd

    from experiment.mechanism import adaptive_aim
    from experiment.studies.archive.age_threshold_graph_only import run as reference

    true, domain, age, _, bins = reference.matched.load("adult")
    sources = (*reference.matched.SOURCES,
               "experiment/mechanism/adaptive_aim.py",
               str(reference.matched.ROOT / "run.py"),
               str(reference.ROOT / "run.py"),
               str(reference.ROOT / "evaluation.py"), str(ROOT / "run.py"))
    meta = dict(dataset="adult", age_bins=bins, thresholds={age: 1},
                domain=dict(zip(domain.names, domain.sizes)), rows=int(true.total),
                settings=SETTINGS, measurement_share=adaptive_aim.MEASURE_SHARE,
                source_sha256={source: digest(source) for source in sources},
                dataset_sha256=digest("dataset/adult.csv"),
                environment=dict(python=platform.python_version(), jax=jax.__version__,
                                 numpy=np.__version__, pandas=pd.__version__))
    for rho, seed, arm in grid:
        path = case_path(rho, seed, arm)
        case = dict(rho=rho, seed=seed, arm=arm)
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["metadata"] != meta or saved["case"] != case:
                raise ValueError(f"resume metadata changed for {path}")
            continue
        print(f"START {arm} rho={rho:g} seed={seed}", flush=True)
        started = time.perf_counter()

        def progress(event):
            if event["annealed"] or event["final_round"] or event["round"] % 10 == 0:
                print(f"  {arm} rho={rho:g} seed={seed} round={event['round']} "
                      f"spent={event['rho_spent'] / rho:.1%} "
                      f"anneal={event['annealed']} final={event['final_round']}", flush=True)

        thresholds = None if arm == "standard_dp" else {age: 1}
        model, diagnostics = adaptive_aim.run(true, domain, thresholds, rho, seed,
                                              progress=progress, **SETTINGS)
        evaluated = reference.evaluate(true, model, domain, age, bins)
        row = dict(metrics={metric: evaluated[metric] for metric in METRICS},
                   seconds=time.perf_counter() - started,
                   peak_working_set_mib=peak_working_set_mib(), **diagnostics)
        save(path, dict(metadata=meta, case=case, outcome=row))
        print(f"DONE {arm} rho={rho:g} seed={seed} rounds={len(row['rounds'])} "
              f"seconds={row['seconds']:.1f} peak_MiB={row['peak_working_set_mib']}", flush=True)
        del model
        jax.clear_caches()


def launch(*args, cache):
    env = os.environ.copy()
    env.update(BLOWFISH_JAX_CACHE=f".jaxcache-strategy-adaptive-aim-{cache}",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run([sys.executable, "-B", "-m", MODULE, *args], env=env, check=True)


def sweep():
    launch("--check", cache="checks")
    launch("--pilot", cache="budget-1")
    pilot = [json.loads(case_path(.01, 10, arm).read_text(encoding="utf-8")) for arm in ARMS]
    peak = max((doc["outcome"]["peak_working_set_mib"] or 0) for doc in pilot)
    available = available_memory_mib()
    workers = 1
    if available and peak and (os.cpu_count() or 1) >= 8:
        workers = max(1, min(3, int(max(0, available - 2048) / (2.5 * peak))))
    print(f"Pilot complete. Starting {workers} worker(s) in separate JAX caches.", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(launch, "--budget-index", str(i), cache=f"budget-{i}")
            for i in range(len(RHOS))
        ]
        for future in futures:
            future.result()
    subprocess.run([sys.executable, "-B", "-m", "experiment.studies.archive.age_adaptive_aim.analyze"],
                   check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--budget-index", type=int, choices=range(len(RHOS)))
    args = parser.parse_args()
    if args.check:
        check()
    elif args.pilot:
        fit_cases([(.01, 10, arm) for arm in ARMS])
    elif args.budget_index is not None:
        fit_cases([(RHOS[args.budget_index], seed, arm) for arm in ARMS for seed in SEEDS])
    else:
        sweep()


if __name__ == "__main__":
    main()
