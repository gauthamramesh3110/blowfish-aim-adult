"""Replay the saved standard-DP selections for the two Adult Blowfish arms."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from experiment.studies.archive.age_adaptive_aim import run as control
from experiment.studies.archive.age_adaptive_transformed_theta4 import run as reference
from experiment.studies.archive.age_adaptive_transformed_workload.run import verify as verify_reference


ROOT = Path("experiment/studies/archive/age_adaptive_theta4_replay")
MODULE = "experiment.studies.archive.age_adaptive_theta4_replay.run"
ARMS, RHOS, SEEDS, THETA = reference.ARMS, reference.RHOS, reference.SEEDS, reference.THETA
SOURCES = (
    "experiment/mechanism/fixed_schedule_aim.py",
    "experiment/mechanism/transformed_adaptive_aim.py",
    "experiment/studies/archive/age_adaptive_transformed_workload/evaluation.py",
    (ROOT / "run.py").as_posix(),
)


def case_path(rho, seed, arm):
    return ROOT / "results" / f"{arm}-{rho:g}-{seed}.json"


def read_reference(rho, seed):
    path = reference.case_path(rho, seed, "standard_dp")
    doc = json.loads(path.read_text(encoding="utf-8"))
    meta = doc["metadata"]
    assert doc["case"] == dict(rho=rho, seed=seed, arm="standard_dp")
    assert meta["dataset"] == "adult" and meta["thresholds"] == {"age": THETA}
    verify_reference(doc["ledger"], rho, "standard_dp", "age", len(meta["domain"]))
    return doc


def verify_provenance(meta):
    if meta["dataset_sha256"] != control.digest("dataset/adult.csv"):
        raise RuntimeError("reference dataset hash differs")
    for path, expected in meta["source_sha256"].items():
        if control.digest(path) != expected:
            raise RuntimeError(f"reference source hash differs: {path}")


def schedule_for(doc):
    ledger = doc["ledger"]
    return [{**row, "phase": "warm"} for row in ledger["warm"]] + [
        {**row, "phase": "adaptive"} for row in ledger["rounds"]
    ]


def verify_replay(doc, baseline):
    allocations, schedule = doc["allocations"], schedule_for(baseline)
    rho = baseline["case"]["rho"]
    assert doc["case"]["rho"] == rho and doc["case"]["seed"] == baseline["case"]["seed"]
    assert doc["case"]["arm"] in ARMS[1:]
    assert len(allocations) == len(schedule)
    savings = 0.0

    def close(left, right):
        assert math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-15), (left, right)

    for i, (row, expected) in enumerate(zip(allocations, schedule)):
        assert row["clique"] == expected["clique"]
        assert row["phase"] == expected["phase"] and row["round"] == expected.get("round")
        nominal = expected["rho_measure"]
        close(row["nominal_measure_rho"], nominal)
        close(row["reference_select_rho"], expected.get("rho_select", 0.0))
        transformed = "age" in row["clique"]
        assert row["transformed"] == transformed
        if not transformed:
            close(row["sensitivity"], math.sqrt(2))
        final = i == len(allocations) - 1
        base = (nominal * row["sensitivity"]**2 / 2 if
                doc["case"]["arm"] == "proportional" and transformed and not final else nominal)
        close(row["saved_against_nominal"], nominal - base)
        close(row["reinvested_rho"], savings if final else 0)
        close(row["rho_measure"], base + (savings if final else 0))
        close(row["measurement_stddev"], row["sensitivity"] / math.sqrt(2 * row["rho_measure"]))
        savings = math.fsum((savings, row["saved_against_nominal"]))
    measurement = math.fsum(row["rho_measure"] for row in allocations)
    reference_select = math.fsum(row["reference_select_rho"] for row in allocations)
    close(doc["reference_select_allowance"], reference_select)
    close(doc["measurement_rho"], measurement)
    close(measurement + reference_select, rho)
    assert len(doc["tables"]) == 364 and sum(row["transformed"] for row in doc["tables"]) == 78
    for metric, value in doc["metrics"].items():
        assert math.isfinite(value) and value >= 0, metric


def fit(pairs):
    import jax

    from experiment.mechanism import fixed_schedule_aim, transformed_adaptive_aim
    from experiment.studies.archive.age_adaptive_sensitivity_discount.run import load
    from experiment.studies.archive.age_adaptive_transformed_workload.evaluation import score_tables

    _, true, domain, age, _ = load()
    source_hashes = {path: control.digest(path) for path in SOURCES}
    for rho, seed in pairs:
        baseline = read_reference(rho, seed)
        if (rho, seed) == pairs[0]:
            verify_provenance(baseline["metadata"])
        schedule = schedule_for(baseline)
        thresholds = baseline["metadata"]["thresholds"]
        assert domain.names == tuple(baseline["metadata"]["domain"]) and thresholds == {age: THETA}
        plans = transformed_adaptive_aim.query_plans(
            domain, dict.fromkeys(tuple(row["clique"]) for row in schedule), thresholds
        )
        provenance = dict(
            baseline_sha256=control.digest(reference.case_path(rho, seed, "standard_dp")),
            thresholds=thresholds, source_sha256=source_hashes,
        )
        for arm in ARMS[1:]:
            path = case_path(rho, seed, arm)
            case = dict(rho=rho, seed=seed, arm=arm)
            if path.exists():
                doc = json.loads(path.read_text(encoding="utf-8"))
                if doc["case"] != case or doc["provenance"] != provenance:
                    raise RuntimeError(f"replay checkpoint provenance differs: {path}")
                verify_replay(doc, baseline)
                continue
            print(f"START {arm} rho={rho:g} seed={seed}", flush=True)
            start = time.perf_counter()

            def progress(row):
                if row["round"] % 10 == 0 or row["round"] == len(baseline["ledger"]["rounds"]):
                    print(f"{arm} rho={rho:g} seed={seed} round={row['round']}", flush=True)

            model, allocations = fixed_schedule_aim.run(
                true, domain, schedule, plans, seed, proportional=arm == "proportional",
                iters=baseline["metadata"]["settings"]["iters"], progress=progress,
            )
            metrics, tables = score_tables(true, model, domain, thresholds)
            elapsed = time.perf_counter() - start
            doc = dict(
                case=case, provenance=provenance, metrics=metrics, tables=tables,
                reference_select_allowance=math.fsum(row["reference_select_rho"] for row in allocations),
                measurement_rho=math.fsum(row["rho_measure"] for row in allocations),
                allocations=allocations, elapsed_seconds=elapsed,
                peak_working_set_mib=control.peak_working_set_mib(),
            )
            verify_replay(doc, baseline)
            control.save(path, doc)
            print(f"DONE {arm} rho={rho:g} seed={seed} modified={metrics['modified_all']:.8g} "
                  f"age={metrics['modified_age']:.8g} seconds={elapsed:.1f}", flush=True)
            del model
        jax.clear_caches()


def check():
    from experiment.mechanism import fixed_schedule_aim
    from experiment.mechanism.transformed_adaptive_aim import Query

    baseline = read_reference(.01, 10)
    verify_provenance(baseline["metadata"])
    plans = {tuple(row["clique"]): Query(
        object() if "age" in row["clique"] else None, 1, 1, 1
    ) for row in schedule_for(baseline)}
    schedule = schedule_for(baseline)
    equal = fixed_schedule_aim.allocate(schedule, plans, False)
    proportional = fixed_schedule_aim.allocate(schedule, plans, True)
    assert [row["clique"] for row in equal] == [row["clique"] for row in proportional]
    assert proportional[-1]["reinvested_rho"] > 0
    assert math.isclose(sum(row["rho_measure"] for row in equal),
                        sum(row["rho_measure"] for row in proportional))
    print("PASS reference provenance, fixed selections and reinvestment accounting", flush=True)


def launch(worker, pairs):
    env = os.environ | {
        "BLOWFISH_JAX_CACHE": f".jaxcache-strategy-adaptive-theta4-replay-{worker}",
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    }
    args = [f"{rho:g}:{seed}" for rho, seed in pairs]
    subprocess.run([sys.executable, "-B", "-m", MODULE, "--pairs", *args], check=True, env=env)


def sweep(workers):
    check()
    pending = []
    for rho in RHOS:
        for seed in SEEDS:
            if not all(case_path(rho, seed, arm).exists() for arm in ARMS[1:]):
                pending.append((read_reference(rho, seed)["elapsed_seconds"], rho, seed))
    loads = [0.] * workers
    batches = [[] for _ in loads]
    for cost, rho, seed in sorted(pending, reverse=True):
        worker = min(range(workers), key=loads.__getitem__)
        loads[worker] += cost
        batches[worker].append((rho, seed))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        tasks = [executor.submit(launch, worker, sorted(batch))
                 for worker, batch in enumerate(batches) if batch]
        for task in tasks:
            task.result()
    subprocess.run([sys.executable, "-B", "-m",
                    "experiment.studies.archive.age_adaptive_theta4_replay.analyze"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--pairs", nargs="+", metavar="RHO:SEED")
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args()
    if args.check:
        check()
    elif args.pairs:
        pairs = [(float(rho), int(seed)) for rho, seed in (arg.split(":") for arg in args.pairs)]
        if any(rho not in RHOS or seed not in SEEDS for rho, seed in pairs):
            parser.error("pairs must use the existing theta=4 budget and seed grid")
        fit(pairs)
    else:
        sweep(args.workers)


if __name__ == "__main__":
    main()
