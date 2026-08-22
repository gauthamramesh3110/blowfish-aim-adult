"""Sweep one attribute's threshold radius at a fixed privacy budget."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("BLOWFISH_JAX_CACHE", ".jaxcache-theta-sweep")

from experiment.evaluation import metrics                         # noqa: E402
from experiment.mechanism import aim                              # noqa: E402
from experiment.studies import sweep                              # noqa: E402


DEFAULT_RHO = 0.16
DEFAULT_SEEDS = list(range(5))
STUDY = Path("experiment/studies/theta_sweep")


def default_thetas(domain, thresholds, attribute):
    current = thresholds[attribute]
    candidates = {1, 2, 3, 5, 8, 12, current, domain.size(attribute) - 1}
    return sorted(theta for theta in candidates if 1 <= theta < domain.size(attribute))


def default_out(dataset, attribute, quick=False):
    name = "quick.json" if quick else "sweep.json"
    return str(STUDY / dataset / attribute / "results" / name)


def main(dataset="adult", attribute="age", rho=DEFAULT_RHO, thetas=None,
         seeds=None, relations=None, out=None, quick=False, resume=False):
    true, domain, base_thresholds = sweep.load_dataset(
        dataset, "policy_comparison")
    attribute = domain.canonical(attribute)
    if attribute not in base_thresholds:
        raise ValueError(f"{attribute} does not have a threshold policy")

    thetas = default_thetas(domain, base_thresholds, attribute) if thetas is None else thetas
    seeds = DEFAULT_SEEDS if seeds is None else seeds
    relations = ["bounded", "unbounded"] if relations is None else relations
    if quick:
        thetas = sorted({1, base_thresholds[attribute], domain.size(attribute) - 1})
        seeds, relations = [0], ["bounded"]
    if rho <= 0 or len(thetas) != len(set(thetas)) or len(seeds) != len(set(seeds)):
        raise ValueError("rho must be positive; theta and seed values must be unique")
    if any(not 1 <= theta < domain.size(attribute) for theta in thetas):
        raise ValueError(f"theta must be in 1..{domain.size(attribute) - 1}")

    out = out or default_out(dataset, attribute, quick)
    result = {
        "study": "theta_sweep",
        **sweep.metadata(domain, base_thresholds),
        "grid": {
            "rho": [rho],
            "seeds": seeds,
            "relations": relations,
            "measurements": ["standard", "policy"],
        },
        "sweep": {
            "parameter": "theta",
            "attribute": attribute,
            "values": thetas,
            "units": f"fixed-width bins (width {domain.bin(attribute)[2]:g})",
        },
        "runs": [],
    }
    result = sweep.start(out, result, resume)
    arms = [("standard", None, base_thresholds)]
    arms += [("policy", theta, {**base_thresholds, attribute: theta})
             for theta in thetas]
    cases = [
        {"rho": rho, "seed": seed, "relation": relation,
         "measurement": measurement, "theta": theta,
         "thresholds": thresholds}
        for measurement, theta, thresholds in arms
        for relation in relations
        for seed in seeds
    ]

    def key(row):
        return row["seed"], row["relation"], row["measurement"], row["theta"]

    def execute(case):
        estimate, selected = aim.run(
            true, domain, case["thresholds"], case["rho"], case["seed"],
            relation=case["relation"], measurement=case["measurement"])
        return {
            "rho": case["rho"],
            "seed": case["seed"],
            "relation": case["relation"],
            "measurement": case["measurement"],
            "theta": case["theta"],
            "range_error": {
                attribute: metrics.range_by_stratum(
                    true, estimate, attribute, domain)
            },
            "selected": [list(clique) for clique in selected],
        }

    def describe(case, row):
        widest = next(reversed(row["range_error"][attribute]))
        return (f"{case['relation']:<9} theta={str(case['theta']):<8} "
                f"seed={case['seed']} "
                f"{widest}={row['range_error'][attribute][widest]:.1f}")

    elapsed = sweep.run_cases(cases, result, out, key, execute, describe)
    print(f"done in {elapsed:.0f}s -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="adult")
    parser.add_argument("--attribute", default="age")
    parser.add_argument("--rho", type=float, default=DEFAULT_RHO)
    parser.add_argument("--thetas", type=int, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--relations", choices=("bounded", "unbounded"), nargs="+")
    parser.add_argument("--out")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    main(args.dataset, args.attribute, args.rho, args.thetas, args.seeds,
         args.relations, args.out, args.quick, args.resume)
