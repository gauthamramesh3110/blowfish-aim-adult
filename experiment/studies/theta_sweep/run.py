"""Sweep one attribute's threshold radius at a fixed privacy budget."""
import argparse
import os
import time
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
    true, domain, base_thresholds = sweep.load_dataset(dataset)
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
    complete = {(row["seed"], row["relation"], row["measurement"], row["theta"])
                for row in result["runs"]}
    total = len(relations) * len(seeds) * (1 + len(thetas))
    started = time.time()

    cases = [("standard", None, base_thresholds)]
    cases += [("policy", theta, {**base_thresholds, attribute: theta})
              for theta in thetas]
    for measurement, theta, thresholds in cases:
        for relation in relations:
            for seed in seeds:
                key = (seed, relation, measurement, theta)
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
                    "theta": theta,
                    "range_error": {
                        attribute: metrics.range_by_stratum(
                            true, estimate, attribute, domain)
                    },
                    "selected": [list(clique) for clique in selected],
                }
                result["runs"].append(row)
                sweep.save(out, result)
                widest = next(reversed(row["range_error"][attribute]))
                print(f"[{len(result['runs']):>3}/{total} "
                      f"{time.time()-started:6.0f}s] {relation:<9} "
                      f"theta={str(theta):<8} seed={seed} "
                      f"{widest}={row['range_error'][attribute][widest]:.1f}", flush=True)
    print(f"done in {time.time()-started:.0f}s -> {out}")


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
