"""Run the Adult sensitivity-discount Blowfish arm of adaptive AIM (resumable)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from experiment.studies.archive.age_adaptive_aim import run as control


ROOT = Path("experiment/studies/archive/age_adaptive_sensitivity_discount")
MODULE = "experiment.studies.archive.age_adaptive_sensitivity_discount.run"
ARM = "threshold_graph_sensitivity_discount"
DISCOUNT = 1.0
RHOS, SEEDS, SETTINGS, METRICS = control.RHOS, control.SEEDS, control.SETTINGS, control.METRICS
CONTROL_CASE = (.0025, 11)


def case_path(rho, seed, arm=ARM):
    return ROOT / "results" / "cases" / f"{arm}-{rho:g}-{seed}.json"


def load():
    from experiment.studies.archive.age_threshold_graph_only import run as reference

    true, domain, age, _, bins = reference.matched.load("adult")
    return reference, true, domain, age, bins


def check():
    import numpy as np

    from experiment.mechanism import policy, sensitivity_discount_aim as arm

    _, _, domain, age, _ = load()
    thresholds = {age: 1}
    one = policy.graph((age,), domain, thresholds, "bounded")
    for discount, expected in ((1., .5), (.5, .75), (0., 1.)):
        priced = arm.price((age,), one.sensitivity, thresholds, discount)
        np.testing.assert_allclose(priced["applied_fraction"], expected, rtol=1e-12)
    other = next(name for name in domain.names if name != age)
    plain = policy.graph((other,), domain, thresholds, "bounded")
    assert arm.price((other,), plain.sensitivity, thresholds, 1.)["applied_fraction"] == 1
    capped = arm.price((age,), 2., thresholds, 1.)
    assert capped["squared_sensitivity_ratio"] > 1.99 and capped["applied_fraction"] == 1
    try:
        arm.price((age,), 0., thresholds, 1.)
        raise AssertionError("zero sensitivity must be rejected")
    except ValueError:
        pass
    fractions = {}
    for clique in domain.two_way():
        if age in clique:
            graph = policy.graph(clique, domain, thresholds, "bounded")
            priced = arm.price(clique, graph.sensitivity, thresholds, 1.)
            fractions[clique] = priced["applied_fraction"]
            np.testing.assert_allclose(priced["applied_fraction"],
                                       min(1, graph.sensitivity**2 / 2), rtol=1e-12)
            if priced["squared_sensitivity_ratio"] <= 1:
                b = .001
                variance = graph.sensitivity**2 / (2 * b * priced["applied_fraction"])
                np.testing.assert_allclose(variance, 2 / (2 * b), rtol=1e-12)
    print(f"PASS pricing; age one-way fraction 0.5; age two-way fractions span "
          f"{min(fractions.values()):.4f}-{max(fractions.values()):.4f}", flush=True)
    leaked = [path for path in Path("experiment/mechanism").glob("*.py")
              if "experiment.evaluation" in path.read_text(encoding="utf-8")]
    assert not leaked, leaked
    print("PASS mechanism does not import evaluation", flush=True)


def verify_ledger(row, rho, n_attributes, discount):
    """Recompute every charge of one saved run from its own public schedule."""
    import math
    import numpy as np

    horizon = 16 * n_attributes
    select, measure = .1 * rho / horizon, .9 * rho / horizon
    assert row["initial_horizon"] == horizon and len(row["warm"]) == n_attributes
    spent_parts = []

    def priced(event, nominal, terminal):
        ratio = event["bf_sensitivity"] ** 2 / event["dp_sensitivity"] ** 2
        capped = min(1, ratio) if event["discount_eligible"] else 1
        applied = 1 if terminal else 1 - discount * (1 - capped)
        np.testing.assert_allclose(event["rho_measure"], nominal * applied, rtol=1e-10)
        saved = nominal - event["rho_measure"]
        np.testing.assert_allclose(event["saved_against_nominal"], 0 if terminal else saved,
                                   rtol=1e-9, atol=1e-18)
        assert event["discount_applied"] == (event["saved_against_nominal"] > 0)
        stddev = event["bf_sensitivity"] / math.sqrt(2 * event["rho_measure"])
        assert math.isclose(event["measurement_stddev"], stddev, rel_tol=1e-12)
        if event["discount_applied"] and discount == 1:
            # Matched to DP's direct-count coordinate variance at the nominal budget.
            assert math.isclose(stddev**2, 2 / (2 * nominal), rel_tol=1e-9)

    for event in row["warm"]:
        assert event["discount_eligible"] == (event["clique"] == ["age"])
        priced(event, measure, False)
        spent_parts.append(event["rho_measure"])
    spent = math.fsum(spent_parts)
    assert math.isclose(row["rho_warm"], spent, rel_tol=1e-12)
    for number, event in enumerate(row["rounds"], 1):
        remaining = rho - spent
        terminal = remaining <= 2 * (select + measure) + 1e-12 * rho
        assert event["round"] == number and event["candidate_count"] > 0
        assert event["final_round"] == terminal == (number == len(row["rounds"]))
        assert event["discount_eligible"] == ("age" in event["clique"])
        if terminal:
            np.testing.assert_allclose(event["rho_select"], .1 * remaining, rtol=1e-9)
            priced(event, .9 * remaining, True)
        else:
            np.testing.assert_allclose(event["rho_select"], select, rtol=1e-10)
            priced(event, measure, False)
            assert event["annealed"] == (event["model_change_l1"] <= event["expected_cell_l1"])
        spent = math.fsum((spent, event["rho_select"], event["rho_measure"]))
        assert spent <= rho + 1e-12 * rho
        assert math.isclose(event["rho_spent"], spent, rel_tol=1e-12)
        if event["annealed"]:
            select *= 4
            measure *= 4
    assert math.isclose(spent, rho, rel_tol=1e-12)
    assert math.isclose(row["rho_used"], rho, rel_tol=1e-12)


def metadata(reference, true, domain, age, bins):
    import jax
    import numpy as np
    import pandas as pd

    from experiment.mechanism import adaptive_aim

    sources = (*reference.matched.SOURCES,
               "experiment/mechanism/adaptive_aim.py",
               "experiment/mechanism/sensitivity_discount_aim.py",
               str(reference.matched.ROOT / "run.py"), str(reference.ROOT / "run.py"),
               str(reference.ROOT / "evaluation.py"), str(control.ROOT / "run.py"),
               str(ROOT / "run.py"))
    return dict(dataset="adult", age_bins=bins, thresholds={age: 1},
                domain=dict(zip(domain.names, domain.sizes)), rows=int(true.total),
                settings=SETTINGS, measurement_share=adaptive_aim.MEASURE_SHARE,
                dp_reference_sensitivity=2**.5,
                source_sha256={source: control.digest(source) for source in sources},
                dataset_sha256=control.digest("dataset/adult.csv"),
                environment=dict(python=platform.python_version(), jax=jax.__version__,
                                 numpy=np.__version__, pandas=pd.__version__))


def fit_cases(grid):
    """Fit (rho, seed, arm, discount) cases; arm names the saved file."""
    import jax

    from experiment.mechanism import sensitivity_discount_aim

    reference, true, domain, age, bins = load()
    meta = metadata(reference, true, domain, age, bins)
    for rho, seed, arm, discount in grid:
        path = case_path(rho, seed, arm)
        case = dict(rho=rho, seed=seed, arm=arm, discount=discount)
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["metadata"] != meta or saved["case"] != case:
                raise ValueError(f"resume metadata changed for {path}")
            continue
        print(f"START {arm} rho={rho:g} seed={seed}", flush=True)
        started = time.perf_counter()

        def progress(event):
            if event["annealed"] or event["final_round"] or event["round"] % 10 == 0:
                print(f"  rho={rho:g} seed={seed} round={event['round']} "
                      f"spent={event['rho_spent'] / rho:.1%} "
                      f"anneal={event['annealed']} final={event['final_round']}", flush=True)

        model, diagnostics = sensitivity_discount_aim.run(
            true, domain, {age: 1}, rho, seed, discount=discount, progress=progress, **SETTINGS)
        verify_ledger(diagnostics, rho, len(domain.names), discount)
        evaluated = reference.evaluate(true, model, domain, age, bins)
        row = dict(metrics={metric: evaluated[metric] for metric in METRICS},
                   seconds=time.perf_counter() - started,
                   peak_working_set_mib=control.peak_working_set_mib(), **diagnostics)
        control.save(path, dict(metadata=meta, case=case, outcome=row))
        print(f"DONE {arm} rho={rho:g} seed={seed} rounds={len(row['rounds'])} "
              f"seconds={row['seconds']:.1f} peak_MiB={row['peak_working_set_mib']}", flush=True)
        del model
        jax.clear_caches()


def zero_discount_control():
    """discount=0 must reproduce the saved ordinary-Blowfish run."""
    import numpy as np

    rho, seed = CONTROL_CASE
    fit_cases([(rho, seed, "validation_zero_discount", 0.)])
    new = json.loads(case_path(rho, seed, "validation_zero_discount").read_text("utf-8"))["outcome"]
    old = json.loads(control.case_path(rho, seed, "threshold_graph").read_text("utf-8"))["outcome"]
    assert [e["clique"] for e in new["rounds"]] == [e["clique"] for e in old["rounds"]]
    for key in ("rho_select", "rho_measure", "rho_spent", "measurement_stddev",
                "model_limit_mib"):
        np.testing.assert_allclose([e[key] for e in new["rounds"]],
                                   [e[key] for e in old["rounds"]], rtol=1e-12)
    assert [e["annealed"] for e in new["rounds"]] == [e["annealed"] for e in old["rounds"]]
    worst = max(abs(new["metrics"][m] / old["metrics"][m] - 1) for m in METRICS)
    assert worst < 1e-3, worst
    print(f"PASS discount=0 reproduces ordinary Blowfish rho={rho:g} seed={seed}: "
          f"{len(new['rounds'])} identical selections, max metric deviation {worst:.2e}",
          flush=True)


def launch(*args, cache):
    env = os.environ.copy()
    env.update(BLOWFISH_JAX_CACHE=f".jaxcache-strategy-sensitivity-discount-{cache}",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run([sys.executable, "-B", "-m", MODULE, *args], env=env, check=True)


def sweep():
    launch("--check", cache="checks")
    launch("--control", cache="budget-0")
    launch("--pilot", cache="budget-1")
    peak = json.loads(case_path(.01, 10).read_text("utf-8"))["outcome"]["peak_working_set_mib"]
    available = control.available_memory_mib()
    workers = 1
    if available and peak and (os.cpu_count() or 1) >= 8:
        workers = max(1, min(3, int(max(0, available - 2048) / (2.5 * peak))))
    print(f"Pilot complete. Starting {workers} worker(s) in separate JAX caches.", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(launch, "--budget-index", str(i), cache=f"budget-{i}")
                   for i in range(len(RHOS))]
        for future in futures:
            future.result()
    subprocess.run([sys.executable, "-B", "-m",
                    "experiment.studies.archive.age_adaptive_sensitivity_discount.analyze"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--control", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--budget-index", type=int, choices=range(len(RHOS)))
    args = parser.parse_args()
    if args.check:
        check()
    elif args.control:
        zero_discount_control()
    elif args.pilot:
        fit_cases([(.01, 10, ARM, DISCOUNT)])
    elif args.budget_index is not None:
        fit_cases([(RHOS[args.budget_index], seed, ARM, DISCOUNT) for seed in SEEDS])
    else:
        sweep()


if __name__ == "__main__":
    main()
