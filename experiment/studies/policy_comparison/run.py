"""Run the matched 2 x 2 policy comparison."""
import argparse
import time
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
    true, domain, thresholds = sweep.load_dataset(dataset)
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
    complete = {(row["rho"], row["seed"], row["relation"], row["measurement"])
                for row in result["runs"]}
    total = len(rhos) * len(seeds) * len(RELATIONS) * len(MEASUREMENTS)
    started = time.time()

    for rho in rhos:
        for relation in RELATIONS:
            for measurement in MEASUREMENTS:
                for seed in seeds:
                    key = (rho, seed, relation, measurement)
                    if key in complete:
                        continue
                    estimate, selected = aim.run(
                        true, domain, thresholds, rho, seed,
                        relation=relation, measurement=measurement)
                    row = {
                        "rho": rho,
                        "seed": seed,
                        "relation": relation,
                        "measurement": measurement,
                        **evaluate(true, estimate, domain),
                        "selected": [list(clique) for clique in selected],
                    }
                    result["runs"].append(row)
                    sweep.save(out, result)
                    print(f"[{len(result['runs']):>3}/{total} "
                          f"{time.time()-started:6.0f}s] rho={rho:<9} "
                          f"{relation:<9} {measurement:<8} seed={seed} "
                          f"wl={row['workload_error']:.4f}", flush=True)
    print(f"done in {time.time()-started:.0f}s -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="adult")
    parser.add_argument("--out")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    main(args.dataset, args.out, args.quick, args.resume)
