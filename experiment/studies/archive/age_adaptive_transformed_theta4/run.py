"""Resume the three-arm, five-seed Adult theta=4 sweep."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiment.studies.archive.age_adaptive_aim import run as control
from experiment.studies.archive.age_adaptive_transformed_workload.run import ARMS, verify


ROOT = Path("experiment/studies/archive/age_adaptive_transformed_theta4")
MODULE = "experiment.studies.archive.age_adaptive_transformed_theta4.run"
THETA = 4
RHOS = (.0025, .01, .04)
SEEDS = (10, 11, 12, 13, 14)


def case_path(rho, seed, arm):
    return ROOT / "results" / f"{arm}-{rho:g}-{seed}.json"


def check():
    import numpy as np

    from experiment.mechanism import policy, transformed_adaptive_aim as mechanism
    from experiment.studies.archive.age_adaptive_sensitivity_discount.run import load
    from experiment.studies.archive.age_adaptive_transformed_workload.evaluation import edge_differences
    from experiment.studies.archive.age_adaptive_transformed_workload.run import check as original_check

    original_check()
    for shape, radii in (
        ((17,), (THETA,)), ((7, 3, 2), (THETA, None, None)),
        ((3, 7, 2), (None, THETA, None)), ((3, 2, 7), (None, None, THETA)),
    ):
        graph = policy.PolicyGraph(tuple(range(len(shape))), shape, radii, "bounded")
        dense = np.asarray(graph.edges.T @ (graph.inverse @ graph.edges.toarray()))
        np.testing.assert_allclose(mechanism.threshold_l1(graph, radii),
                                   np.abs(dense).sum(axis=0).max(), rtol=1e-9)
        np.testing.assert_allclose(graph.sensitivity, np.linalg.norm(dense, axis=0).max(),
                                   rtol=1e-10)
        table = np.random.default_rng(109).poisson(4, shape)
        np.testing.assert_allclose(np.concatenate(list(edge_differences(table, radii))),
                                   graph.transform(table)[:-1], atol=1e-10)
    _, _, domain, age, _ = load()
    candidates = domain.one_way() + domain.two_way() + [
        clique for clique in domain.three_way()
        if domain.cells(clique) <= control.SETTINGS["max_three_cells"]
    ]
    plans = mechanism.query_plans(domain, candidates, {age: THETA})
    assert all((plan.graph is not None) == (age in clique) for clique, plan in plans.items())
    assert all(0 < plan.l2 <= 1 for plan in plans.values() if plan.graph is not None)
    print("PASS theta=4 graph queries and exhaustive L1/L2 edge calibration", flush=True)


def fit(rho, seeds):
    import jax

    from experiment.mechanism import transformed_adaptive_aim as mechanism
    from experiment.studies.archive.age_adaptive_sensitivity_discount.run import load, metadata
    from experiment.studies.archive.age_adaptive_transformed_workload.evaluation import score_tables

    reference, true, domain, age, bins = load()
    thresholds = {age: THETA}
    meta = metadata(reference, true, domain, age, bins)
    meta.update(thresholds=thresholds, rhos=RHOS, seeds=SEEDS)
    for path in (
        "experiment/mechanism/transformed_adaptive_aim.py",
        "experiment/mechanism/transformed_select_aim.py",
        "experiment/studies/archive/age_adaptive_transformed_workload/evaluation.py",
        "experiment/studies/archive/age_adaptive_transformed_workload/run.py", ROOT / "run.py",
    ):
        meta["source_sha256"][Path(path).as_posix()] = control.digest(path)
    # Round-trip tuples so checkpoint metadata compares exactly on resume.
    meta = json.loads(json.dumps(meta))
    for seed in seeds:
        for arm in ARMS:
            case = dict(rho=rho, seed=seed, arm=arm)
            path = case_path(rho, seed, arm)
            if path.exists():
                old = json.loads(path.read_text(encoding="utf-8"))
                if old["case"] != case or old["metadata"] != meta:
                    raise RuntimeError(f"saved case provenance differs: {path}")
                verify(old["ledger"], rho, arm, age, len(domain.names))
                continue
            print(f"START {arm} rho={rho:g} seed={seed}", flush=True)
            start = time.perf_counter()

            def progress(row):
                if row["round"] % 10 == 0 or row["final_round"]:
                    print(f"{arm} rho={rho:g} seed={seed} round={row['round']} "
                          f"spent={row['rho_spent'] / rho:.1%}", flush=True)

            model, ledger = mechanism.run(
                true, domain, None if arm == "standard_dp" else thresholds, rho, seed,
                proportional=arm == "proportional", progress=progress, **control.SETTINGS,
            )
            verify(ledger, rho, arm, age, len(domain.names))
            metrics, tables = score_tables(true, model, domain, thresholds)
            assert len(tables) == 364 and sum(row["transformed"] for row in tables) == 78
            seconds = time.perf_counter() - start
            control.save(path, dict(case=case, metadata=meta, metrics=metrics, tables=tables,
                                    ledger=ledger, elapsed_seconds=seconds,
                                    peak_working_set_mib=control.peak_working_set_mib()))
            print(f"DONE {arm} rho={rho:g} seed={seed} modified={metrics['modified_all']:.8g} "
                  f"age={metrics['modified_age']:.8g} seconds={seconds:.1f}", flush=True)
            del model
            jax.clear_caches()


def launch(*args, cache):
    env = os.environ | {
        "BLOWFISH_JAX_CACHE": f".jaxcache-strategy-adaptive-theta4-{cache}",
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    }
    subprocess.run([sys.executable, "-B", "-m", MODULE, *args], check=True, env=env)


def sweep(workers):
    launch("--check", cache="checks")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        tasks = [executor.submit(launch, "--budget-index", str(i), cache=str(i))
                 for i in range(len(RHOS))]
        for task in tasks:
            task.result()
    subprocess.run([sys.executable, "-B", "-m",
                    "experiment.studies.archive.age_adaptive_transformed_theta4.analyze"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--budget-index", type=int, choices=range(len(RHOS)))
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 4))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.check:
        check()
    elif args.budget_index is not None:
        fit(RHOS[args.budget_index], SEEDS if args.seed is None else (args.seed,))
    else:
        sweep(args.workers)


if __name__ == "__main__":
    main()
