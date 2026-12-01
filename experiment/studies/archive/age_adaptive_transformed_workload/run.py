"""Run or resume the Adult adaptive transformed-workload comparison."""

import argparse
import json
import math
from pathlib import Path
import time

from experiment.studies.archive.age_adaptive_aim import run as control


ROOT = Path("experiment/studies/archive/age_adaptive_transformed_workload")
ARMS = ("standard_dp", "equal", "proportional")
RHO = .01
SEEDS = (10, 11, 12)


def case_path(seed, arm):
    return ROOT / "results" / f"{arm}-{seed}.json"


def verify(ledger, rho, arm, age, attributes):
    def close(x, y):
        assert math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-15), (x, y)

    select, nominal = rho * .1 / (16 * attributes), rho * .9 / (16 * attributes)
    spent = 0.
    assert len(ledger["warm"]) == attributes and ledger["rounds"]
    for row in ledger["warm"] + ledger["rounds"]:
        warm = "round" not in row
        terminal = not warm and (rho - spent <= 2 * (select + nominal))
        transformed = arm != "standard_dp" and age in row["clique"]
        assert row["transformed"] == transformed
        reference = .9 * (rho - spent) if terminal else nominal
        close(row["nominal_measure_rho"], reference)
        expected_cost = reference * row["sensitivity"]**2 / 2 if (
            arm == "proportional" and transformed and not terminal
        ) else reference
        if not transformed:
            close(row["sensitivity"], math.sqrt(2))
            close(row["selected_query_l1"], 2)
        close(row["rho_measure"], expected_cost)
        close(row["measurement_stddev"], row["sensitivity"] / math.sqrt(2 * expected_cost))
        close(row["saved_against_nominal"], reference - expected_cost)
        if warm:
            spent += expected_cost
            continue
        assert terminal == row["final_round"] == (row["round"] == len(ledger["rounds"]))
        assert row["select_sensitivity"] >= row["selected_score_sensitivity"]
        assert row["model_size_mib"] <= control.SETTINGS["max_model_mb"] + 1e-9
        expected_select = .1 * (rho - spent) if terminal else select
        close(row["rho_select"], expected_select)
        spent = math.fsum((spent, expected_select, expected_cost))
        close(row["rho_spent"], spent)
        assert spent <= rho + 1e-12
        assert row["annealed"] == (
            not terminal and row["model_change_query_l1"] <= row["expected_query_l1"]
        )
        if row["annealed"]:
            select *= 4
            nominal *= 4
    close(ledger["rho_warm"], math.fsum(row["rho_measure"] for row in ledger["warm"]))
    close(ledger["rho_used"], spent)
    close(spent, rho)


def check():
    import numpy as np

    from experiment.mechanism import policy, transformed_adaptive_aim as mechanism
    from experiment.studies.archive.age_adaptive_transformed_workload.evaluation import edge_differences

    rng = np.random.default_rng(204)
    for shape, radii in (((17,), (1,)), ((4, 3, 2), (1, None, None)),
                         ((3, 4, 2), (None, 1, None))):
        graph = policy.PolicyGraph(tuple(range(len(shape))), shape, radii, "bounded")
        table = rng.normal(size=shape) + 1.5
        np.testing.assert_allclose(np.concatenate(list(edge_differences(table, radii))),
                                   graph.transform(table)[:-1], atol=1e-10)
        query = mechanism.Query(mechanism.EdgeQuery(graph.inverse, graph.edges), table.size,
                                mechanism.score_sensitivity(graph, radii), graph.sensitivity)
        np.testing.assert_allclose(query.answers(table), graph.transform(table)[:-1], atol=1e-10)
        all_edges = np.asarray(graph.P_G.T @ (graph.inverse @ graph.edges.toarray()))[:-1]
        np.testing.assert_allclose(query.l1, np.abs(all_edges).sum(axis=0).max(), rtol=1e-9)
        np.testing.assert_allclose(query.l2, np.linalg.norm(all_edges, axis=0).max(), rtol=1e-9)
        np.testing.assert_allclose(query.l2**2 / (2 * query.budget(.01, True)), 100)
    print("PASS query parity, exact SELECT/MEASURE sensitivity, and proportional variance", flush=True)


def fit(seed, arms):
    import jax

    from experiment.mechanism import transformed_adaptive_aim as mechanism
    from experiment.studies.archive.age_adaptive_sensitivity_discount.run import load, metadata
    from experiment.studies.archive.age_adaptive_transformed_workload.evaluation import score_tables

    reference, true, domain, age, bins = load()
    thresholds = {age: 1}
    meta = metadata(reference, true, domain, age, bins)
    for path in (
        "experiment/mechanism/transformed_adaptive_aim.py",
        "experiment/mechanism/transformed_select_aim.py",
        ROOT / "run.py", ROOT / "evaluation.py", ROOT / "README.md",
    ):
        meta["source_sha256"][Path(path).as_posix()] = control.digest(path)
    for arm in arms:
        case = dict(rho=RHO, seed=seed, arm=arm)
        path = case_path(seed, arm)
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            if old["case"] != case or old["metadata"] != meta:
                raise RuntimeError(f"saved case provenance differs: {path}")
            verify(old["ledger"], RHO, arm, age, len(domain.names))
            continue
        print(f"START {arm} rho={RHO} seed={seed}", flush=True)
        started = time.perf_counter()

        def progress(row):
            if row["round"] % 5 == 0 or row["annealed"] or row["final_round"]:
                print(f"{arm} seed={seed} round={row['round']} "
                      f"spent={row['rho_spent'] / RHO:.1%}", flush=True)

        model, ledger = mechanism.run(
            true, domain, None if arm == "standard_dp" else thresholds, RHO, seed,
            proportional=arm == "proportional", progress=progress, **control.SETTINGS,
        )
        verify(ledger, RHO, arm, age, len(domain.names))
        metrics, tables = score_tables(true, model, domain, thresholds)
        assert len(tables) == 364 and sum(row["transformed"] for row in tables) == 78
        control.save(path, dict(case=case, metadata=meta, metrics=metrics, tables=tables,
                                ledger=ledger, elapsed_seconds=time.perf_counter() - started,
                                peak_working_set_mib=control.peak_working_set_mib()))
        print(f"DONE {arm} seed={seed} modified={metrics['modified_all']:.8g} "
              f"age={metrics['modified_age']:.8g}", flush=True)
        del model
        jax.clear_caches()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if args.check:
        check()
    else:
        for seed in SEEDS if args.seed is None else (args.seed,):
            fit(seed, ARMS if args.arm is None else (args.arm,))


if __name__ == "__main__":
    main()
