"""Run the matched 2 x 2 policy comparison."""
import argparse
from pathlib import Path

from experiment.evaluation import metrics
from experiment.mechanism import aim
from experiment.studies import sweep


RHOS = [0.000625, 0.0025, 0.01, 0.04, 0.16]
SEEDS = list(range(5))
RELATIONS = ["bounded", "unbounded"]
MEASUREMENTS = ["standard", "policy"]
STUDY = Path("experiment/studies/policy_comparison")


def default_out(dataset, quick):
    return str(STUDY / dataset / "results" / ("quick.json" if quick else "sweep.json"))


def evaluate(true, estimate, domain):
    return {
        "workload_error": metrics.workload_error(true, estimate, domain),
        "range_error": {
            attribute: metrics.range_by_stratum(true, estimate, attribute, domain)
            for attribute in domain.ordered
        },
    }


def main(dataset="adult", out=None, quick=False, resume=False):
    true, domain, thresholds = sweep.load_dataset(dataset, "policy_comparison")
    rhos = [max(RHOS)] if quick else RHOS
    seeds = [0] if quick else SEEDS
    out = out or default_out(dataset, quick)
    result = {
        "study": "policy_comparison",
        **sweep.metadata(domain, thresholds),
        "grid": {
            "rho": rhos,
            "seeds": seeds,
            "relations": RELATIONS,
            "measurements": MEASUREMENTS,
        },
        "runs": [],
    }
    result = sweep.start(out, result, resume)
    cases = [
        {"rho": rho, "seed": seed, "relation": relation,
         "measurement": measurement}
        for rho in rhos
        for relation in RELATIONS
        for measurement in MEASUREMENTS
        for seed in seeds
    ]

    def key(row):
        return row["rho"], row["seed"], row["relation"], row["measurement"]

    def execute(case):
        estimate, selected = aim.run(
            true, domain, thresholds, case["rho"], case["seed"],
            relation=case["relation"], measurement=case["measurement"])
        return {
            **case,
            **evaluate(true, estimate, domain),
            "selected": [list(clique) for clique in selected],
        }

    def describe(case, row):
        return (f"rho={case['rho']:<9} {case['relation']:<9} "
                f"{case['measurement']:<8} seed={case['seed']} "
                f"wl={row['workload_error']:.4f}")

    elapsed = sweep.run_cases(cases, result, out, key, execute, describe)
    print(f"done in {elapsed:.0f}s -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="adult")
    parser.add_argument("--out")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    main(args.dataset, args.out, args.quick, args.resume)
