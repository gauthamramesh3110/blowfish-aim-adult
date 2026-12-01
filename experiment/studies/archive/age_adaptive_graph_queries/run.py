"""Run resumable, paired Adult graph-query AIM fits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from experiment.studies.archive.age_adaptive_aim.run import SETTINGS, digest, peak_working_set_mib, save


ROOT = Path("experiment/studies/archive/age_adaptive_graph_queries")
ARMS = ("dp_mixed", "blowfish_mixed", "blowfish_marginals")
RHOS = (.0025, .01, .04)
SEEDS = (10, 11, 12, 13, 14)
BONUS_GRID = (0., .005, .02, .05)
ARCHIVED_SOURCES = {
    "experiment/mechanism/graph_query_aim.py": ROOT / "provenance/ratio_v1/graph_query_aim.py",
    (ROOT / "run.py").as_posix(): ROOT / "provenance/ratio_v1/run.py",
}


def peak_mib():
    if platform.system() == "Linux":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return peak_working_set_mib()


def case_path(theta, rho, seed, arm, selection_bonus=None):
    folder = ROOT / "results" / f"theta-{theta}"
    if selection_bonus is not None:
        folder /= f"selection_bonus/lambda-{selection_bonus:g}"
    return folder / f"{arm}-{rho:g}-{seed}.json"


def sources_match(expected):
    for path, sha in expected.items():
        if digest(path) == sha:
            continue
        archived = ARCHIVED_SOURCES.get(path)
        if archived is None or digest(archived) != sha:
            return False
    return True


def matching_metadata(saved, current, *, allow_archive):
    if saved == current:
        return True
    if not allow_archive or not sources_match(saved["source_sha256"]):
        return False
    if saved["source_sha256"].keys() != current["source_sha256"].keys():
        return False
    current = {**current, "source_sha256": saved["source_sha256"]}
    return saved == current


def verify(doc):
    case, ledger, metadata = doc["case"], doc["ledger"], doc["metadata"]
    rho = case["rho"]
    bank = {query["id"]: query for query in metadata["bank"]}
    mode = "dp" if case["arm"] == "dp_mixed" else "blowfish"
    warm = ledger["warm"]
    rounds = ledger["rounds"]
    assert len(warm) == len(metadata["domain"])
    assert all(event["query_type"] == "histogram" and len(event["clique"]) == 1
               for event in warm)
    assert math.isclose(sum(event["rho_measure"] for event in warm), ledger["rho_warm"])
    spent = ledger["rho_warm"]
    repeats = {}
    for event in warm + rounds:
        query_id = event["query_id"]
        query = bank[query_id]
        repeats[query_id] = repeats.get(query_id, 0) + 1
        assert event["repeats"] == repeats[query_id]
        assert event["clique"] == query["scope"]
        assert event["sensitivity"] == query[mode]
        assert math.isclose(event["sensitivity"]**2 / (2 * event["stddev"]**2),
                            event["rho_measure"], rel_tol=1e-12)
        assert math.isclose(query["dp"]**2 / (2 * event["stddev"]**2),
                            event["same_query_dp_rho"], rel_tol=1e-12)
        if case["arm"] == "blowfish_marginals":
            assert event["query_type"] == "histogram"
        if "round" in event:
            spent = math.fsum((spent, event["rho_measure"], event["rho_select"]))
            assert math.isclose(spent, event["rho_spent"], rel_tol=1e-12)
            assert spent <= rho * (1 + 1e-12)
            assert 0 <= event["selected_score_bound"] <= event["select_sensitivity"]
            assert event["model_size_mib"] <= metadata["settings"]["max_model_mb"]
            if "selection_bonus" in case:
                reference = event["rho_measure_reference"]
                assert reference > 0 and event["rho_measure"] <= reference * (1 + 1e-12)
                expected = case["selection_bonus"] * (1 - event["rho_measure"] / reference)
                assert math.isclose(event["public_score_bonus"], expected, abs_tol=1e-15)
                if event["final_round"]:
                    assert event["public_score_bonus"] == 0
    assert rounds[-1]["final_round"] and not any(r["final_round"] for r in rounds[:-1])
    assert math.isclose(spent, ledger["rho_used"], rel_tol=1e-12)
    assert math.isclose(spent, rho, rel_tol=1e-12)
    if doc["tables"]:
        for subset, expected in (("all", 364), ("age", 78), ("non_age", 286)):
            values = [row["cell_l1"] for row in doc["tables"]
                      if subset == "all" or (metadata["age"] in row["scope"]) == (subset == "age")]
            assert len(values) == expected
            assert math.isclose(doc["metrics"][subset], math.fsum(values) / expected)


def fit_cases(theta, rhos, seeds, arms, selection_bonus=None):
    import jax
    import numpy as np
    import pandas as pd

    from experiment.mechanism import graph_queries, graph_query_aim, projection
    from experiment.studies.archive.age_partition_graph_only.run import ROOT as encoding_root, load

    true, domain, age, _, bins = load("adult")
    queries = graph_queries.bank(domain, SETTINGS["max_three_cells"], age, theta)
    histograms = tuple(query for query in queries if query.graph is None)
    tables = domain.three_way()
    target = graph_query_aim.Workload(domain, queries)
    sources = [
        "experiment/mechanism/" + name + ".py"
        for name in ("adaptive_aim", "aim", "data", "graph_queries", "graph_query_aim",
                     "model_guard", "pgm", "policy", "projection")
    ]
    sources.extend((ROOT / "run.py", encoding_root / "run.py",
                    "experiment/studies/policy_comparison/adult/encoding.py"))
    meta = dict(
        dataset="adult", domain=dict(zip(domain.names, domain.sizes)), age=age, age_bins=bins,
        thresholds={age: theta}, rows=int(true.total), settings=SETTINGS, bank_version=1,
        bank=[dict(id=q.id, scope=list(q.scope), dp=q.dp, blowfish=q.bf,
                   weights=None if q.graph is None else q.graph.matrix[0].tolist())
              for q in queries],
        dataset_sha256=digest("dataset/adult.csv"),
        source_sha256={Path(source).as_posix(): digest(source) for source in sources},
        environment=dict(platform=platform.system(), python=platform.python_version(),
                         jax=jax.__version__, jaxlib=version("jaxlib"), mbi=version("mbi"),
                         numpy=np.__version__, pandas=pd.__version__, scipy=version("scipy")),
    )

    def errors(projector):
        return [float(np.abs(true.marginal(table) - projector(table)).sum()) / true.total
                for table in tables]

    for rho in rhos:
        for seed in seeds:
            for arm in arms:
                path = case_path(theta, rho, seed, arm, selection_bonus)
                case = dict(rho=rho, seed=seed, arm=arm)
                if selection_bonus is not None:
                    case["selection_bonus"] = selection_bonus
                if path.exists():
                    saved = json.loads(path.read_text(encoding="utf-8"))
                    if saved["case"] != case or not matching_metadata(
                        saved["metadata"], meta, allow_archive=selection_bonus is None
                    ):
                        raise RuntimeError(f"resume provenance differs for {path}")
                    verify(saved)
                    continue
                label = f"{arm} rho={rho:g} seed={seed}"
                if selection_bonus is not None:
                    label += f" lambda={selection_bonus:g}"
                print(f"START {label}", flush=True)
                started = time.perf_counter()
                diagnostics = []

                def progress(event):
                    if event["annealed"] or event["final_round"] or event["round"] % 10 == 0:
                        print(f"  {label} round={event['round']} "
                              f"spent={event['rho_spent'] / rho:.1%}", flush=True)

                def observe(event, query, before, after):
                    # Ground-truth diagnostics are local to the public Adult study.
                    if event["round"] != 1 and not event["final_round"]:
                        return
                    before = projection.Projector(before, domain)
                    after = projection.Projector(after, domain)
                    forecast = graph_query_aim.Lookahead(target, true, before)
                    diagnostics.append(dict(
                        round=event["round"], query_id=query.id,
                        predicted_gain=forecast.gain(query, event["stddev"]),
                        observed_gain=float(np.mean(errors(before)) - np.mean(errors(after))),
                    ))

                model, ledger = graph_query_aim.run(
                    true, domain, histograms if arm == "blowfish_marginals" else queries,
                    rho, seed, blowfish=arm != "dp_mixed", iters=SETTINGS["iters"],
                    max_model_mb=SETTINGS["max_model_mb"], progress=progress,
                    observe_refit=observe, selection_bonus=selection_bonus,
                )
                values = errors(projection.Projector(model, domain))
                doc = dict(
                    metadata=meta, case=case, ledger=ledger,
                    metrics=dict(all=float(np.mean(values)),
                                 age=float(np.mean([v for t, v in zip(tables, values) if age in t])),
                                 non_age=float(np.mean([v for t, v in zip(tables, values) if age not in t]))),
                    tables=[dict(scope=list(table), cell_l1=value)
                            for table, value in zip(tables, values)],
                    public_adult_diagnostics=diagnostics,
                    elapsed_seconds=time.perf_counter() - started,
                    peak_working_set_mib=peak_mib(),
                )
                verify(doc)
                save(path, doc)
                print(f"DONE {label} rounds={len(ledger['rounds'])} "
                      f"seconds={doc['elapsed_seconds']:.1f} peak_MiB={doc['peak_working_set_mib']}",
                      flush=True)
                del model
                jax.clear_caches()


def launch_workers(theta, rhos, seeds, arms, workers, selection_bonus=None):
    workers = min(workers, len(seeds))
    taskset = shutil.which("taskset") if hasattr(os, "sched_getaffinity") else None
    cpus = sorted(os.sched_getaffinity(0)) if taskset else []
    if cpus:
        workers = min(workers, len(cpus))

    def launch(group, assigned, cache):
        env = os.environ.copy()
        env.update(BLOWFISH_JAX_CACHE=str(cache), OPENBLAS_NUM_THREADS="1",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        command = [sys.executable, "-B", "-m", __spec__.name, "--theta", str(theta),
                   "--rho", *map(str, rhos), "--seed", *map(str, group), "--arm", *arms]
        if selection_bonus is not None:
            command += ["--selection-bonus", str(selection_bonus)]
        if assigned:
            command = [taskset, "--cpu-list", ",".join(map(str, assigned)), *command]
        subprocess.run(command, env=env, check=True)

    with TemporaryDirectory(prefix="graph-query-jax-") as cache:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            jobs = [executor.submit(launch, seeds[i::workers], cpus[i::workers],
                                    Path(cache) / str(i))
                    for i in range(workers)]
            for job in jobs:
                job.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--theta", type=int, default=4)
    parser.add_argument("--rho", type=float, nargs="+", default=[.01])
    parser.add_argument("--seed", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--arm", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--selection-bonus", type=float, nargs="+",
                        help="additive lambda in normalized L1 units; omission uses the ratio score")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    seeds, rhos, arms = (tuple(dict.fromkeys(values)) for values in
                         (args.seed, args.rho, args.arm))
    bonuses = (None,) if args.selection_bonus is None else tuple(dict.fromkeys(args.selection_bonus))
    if any(value is not None and (not math.isfinite(value) or value < 0) for value in bonuses):
        parser.error("--selection-bonus must be finite and nonnegative")
    for bonus in bonuses:
        if args.workers == 1 or len(seeds) == 1:
            fit_cases(args.theta, rhos, seeds, arms, bonus)
        else:
            launch_workers(args.theta, rhos, seeds, arms, args.workers, bonus)


if __name__ == "__main__":
    main()
