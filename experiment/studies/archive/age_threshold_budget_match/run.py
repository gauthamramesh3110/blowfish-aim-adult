"""Adult-only comparison of accuracy-matched theta=1 age measurements."""
import argparse
import json
import math
from pathlib import Path
import platform
import statistics
import time

import jax
import numpy as np
import pandas as pd

from experiment.mechanism import budget_matched_aim
from experiment.mechanism.data import Domain
from experiment.studies.archive.age_threshold_graph_only import run as original


ROOT = Path("experiment/studies/archive/age_threshold_budget_match")
BASELINE = original.ROOT / "results/adult.json"
SETTINGS = {key: value for key, value in original.SETTINGS.items()
            if key not in ("optimized", "three_way")}
METRICS = ("age_histogram_mae_records", "age_range_mae_records",
           "three_way_age_l1", "three_way_all_l1")
ARMS = ("standard_dp", "threshold_graph", "accuracy_matched")


def settings_and_controls():
    saved = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert saved["dataset"] == "adult" and saved["thresholds"] == {"age": 1}
    assert saved["settings"] == original.SETTINGS
    assert saved["rhos"] == original.RHOS and saved["seeds"] == original.SEEDS
    assert saved["dataset_sha256"] == original.digest("dataset/adult.csv")
    for source, digest in saved["source_sha256"].items():
        assert original.digest(source) == digest, f"saved controls have a different {source}"
    versions = dict(python=platform.python_version(), jax=jax.__version__,
                    numpy=np.__version__, pandas=pd.__version__)
    for package, version in versions.items():
        assert saved["environment"][package] == version, f"saved controls used different {package}"
    rows = {(row["rho"], row["seed"], row["arm"]): row for row in saved["runs"]}
    expected = {(rho, seed, arm) for rho in original.RHOS for seed in original.SEEDS
                for arm in ARMS[:2]}
    assert rows.keys() == expected and len(rows) == len(saved["runs"])
    return saved, rows, versions


def audit(domain, plans):
    """Bound the possible refund over any schedule, without reading row counts."""
    one_way = domain.one_way()
    candidates = budget_matched_aim.candidates(domain, SETTINGS["max_three_cells"])
    warm_fraction = SETTINGS["warm_share"] / len(one_way)
    select_fraction = SETTINGS["selection_share"] / SETTINGS["rounds"]
    measure_fraction = (1 - SETTINGS["warm_share"] - SETTINGS["selection_share"]) / SETTINGS["rounds"]
    warm_savings = warm_fraction * math.fsum(1 - plans[c].budget_fraction for c in one_way)
    min_candidate_fraction = min(plans[c].budget_fraction for c in candidates)
    upper_savings = warm_savings + SETTINGS["rounds"] * measure_fraction * (1 - min_candidate_fraction)
    min_extra = select_fraction + measure_fraction * min_candidate_fraction
    return dict(age_budget_fraction=plans[("age",)].budget_fraction,
                warm_savings_fraction=warm_savings,
                maximum_savings_fraction=upper_savings,
                minimum_extra_round_fraction=min_extra,
                extra_round_possible_under_bound=upper_savings >= min_extra,
                candidates=len(candidates),
                discounted_candidates=sum(plans[c].budget_fraction < 1 for c in candidates))


def summarize(document):
    for rho in document["rhos"]:
        rows = [row for row in document["runs"] if row["rho"] == rho]
        matched = [row for row in rows if row["arm"] == "accuracy_matched"]
        extras = sum(row["rounds"] > SETTINGS["rounds"] for row in matched)
        print(f"rho={rho:g}: {extras}/{len(matched)} accuracy-matched runs added a round")
        for arm in ARMS:
            arm_rows = [row for row in rows if row["arm"] == arm]
            if not arm_rows:
                continue
            means = {metric: statistics.mean(row["metrics"][metric] for row in arm_rows)
                     for metric in METRICS}
            print(f"  {arm} (n={len(arm_rows)}): " +
                  ", ".join(f"{metric}={value:.6f}" for metric, value in means.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="only audit public prices")
    mode.add_argument("--quick", action="store_true", help="fit one paired case at rho=0.01")
    args = parser.parse_args()

    saved, controls, versions = settings_and_controls()
    public_domain = Domain("adult", tuple(saved["domain"]), tuple(saved["domain"].values()))
    plans = budget_matched_aim.price_measurements(public_domain, {"age": 1}, SETTINGS["max_three_cells"])
    feasibility = audit(public_domain, plans)
    k = public_domain.size("age")
    expected_age_fraction = ((k - 2 + math.sqrt(2)) / (k * math.sqrt(1 - 1 / k)))**2
    np.testing.assert_allclose(feasibility["age_budget_fraction"], expected_age_fraction, atol=1e-12)
    print(json.dumps(feasibility, indent=2), flush=True)
    if args.check:
        return

    true, domain, age, _, bins = original.matched.load("adult")
    assert dict(zip(domain.names, domain.sizes)) == saved["domain"]
    assert bins == saved["age_bins"] and int(true.total) == saved["rows"]
    for row in controls.values():
        np.testing.assert_allclose(row["age_histogram_true"], true.marginal((age,)).ravel(), atol=1e-9)

    rhos = [0.01] if args.quick else original.RHOS
    seeds = [10] if args.quick else original.SEEDS
    path = ROOT / "results" / ("quick.json" if args.quick else "adult.json")
    sources = dict(saved["source_sha256"])
    for path_to_hash in ("experiment/mechanism/budget_matched_aim.py", str(ROOT / "run.py")):
        sources[path_to_hash] = original.digest(path_to_hash)
    document = dict(dataset="adult", thresholds={age: 1}, benchmark="reconstructed cell MAE",
                    settings=SETTINGS, rhos=rhos, seeds=seeds, arms=ARMS, environment=versions,
                    baseline_path=str(BASELINE), baseline_sha256=original.digest(BASELINE),
                    dataset_sha256=saved["dataset_sha256"], source_sha256=sources,
                    feasibility=feasibility,
                    quotes=[dict(clique=list(cl), strategy=plan.strategy,
                                 policy_to_dp_mae=plan.policy_to_dp_mae,
                                 budget_fraction=plan.budget_fraction)
                            for cl, plan in plans.items()], runs=[])
    # JSON round trips turn tuples into lists.
    document = json.loads(json.dumps(document))
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if {k: v for k, v in previous.items() if k != "runs"} != {
            k: v for k, v in document.items() if k != "runs"
        }:
            raise ValueError(f"resume metadata changed for {path}")
        document = previous
    else:
        for rho in rhos:
            for seed in seeds:
                for arm in ARMS[:2]:
                    row = controls[rho, seed, arm]
                    document["runs"].append(dict(rho=rho, seed=seed, arm=arm, rounds=SETTINGS["rounds"],
                                                 metrics={metric: row[metric] for metric in METRICS}))
        original.save(path, document)

    completed = {(row["rho"], row["seed"]) for row in document["runs"] if row["arm"] == "accuracy_matched"}
    for rho in rhos:
        for seed in seeds:
            if (rho, seed) in completed:
                continue
            print(f"START Adult rho={rho:g} seed={seed}", flush=True)
            started = time.perf_counter()
            models, accounting = budget_matched_aim.run(true, domain, plans, rho, seed, **SETTINGS)
            metrics_by_round = {}
            for round_number, model in models.items():
                evaluated = original.evaluate(true, model, domain, age, bins)
                metrics_by_round[round_number] = {metric: evaluated[metric] for metric in METRICS}
            last = max(metrics_by_round)
            if not feasibility["extra_round_possible_under_bound"]:
                assert last == SETTINGS["rounds"]
            assert accounting["rho_unused"] >= -1e-12 * rho
            document["runs"].append(dict(rho=rho, seed=seed, arm="accuracy_matched",
                                         rounds=last, metrics=metrics_by_round[last],
                                         metrics_by_round=metrics_by_round,
                                         seconds=time.perf_counter() - started, **accounting))
            original.save(path, document)
            print(f"DONE Adult rho={rho:g} seed={seed}, rounds={last}, "
                  f"saved={100 * accounting['rho_unused'] / rho:.4f}% of total", flush=True)
            del model, models
            jax.clear_caches()

    summarize(document)


if __name__ == "__main__":
    main()
