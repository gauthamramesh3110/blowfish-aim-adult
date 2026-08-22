"""Sweep one attribute's threshold radius at a fixed privacy budget."""
import argparse
import importlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("BLOWFISH_JAX_CACHE", ".jaxcache-theta-sweep")

import aim
import metrics
import pgm
from data import encode
from policy import make_policy


DEFAULT_RHO = 0.16
DEFAULT_SEEDS = list(range(5))
STUDY = Path("experiment/studies/theta_sweep")


def study_modules(dataset):
    root = f"policy_comparison.{dataset}"
    return (importlib.import_module(f"{root}.encoding"),
            importlib.import_module(f"{root}.policy_spec"))


def default_thetas(domain, policy, axis):
    current = policy.thresholds[axis]
    candidates = {1, 2, 3, 5, 8, 12, current, domain.sizes[axis] - 1}
    return sorted(theta for theta in candidates
                  if theta is not None and 1 <= theta < domain.sizes[axis])


def default_out(dataset, attribute, quick=False):
    name = "quick.json" if quick else "sweep.json"
    return str(STUDY / dataset / attribute / "results" / name)


def theta_units(domain, axis):
    bins = domain.bins[axis]
    return (f"fixed-width bins (width {bins[2]:g})" if bins
            else "encoded domain steps")


def relation_values(name):
    if name == "bounded":
        return [(True, "bounded")]
    if name == "unbounded":
        return [(False, "unbounded")]
    return [(True, "bounded"), (False, "unbounded")]


def validate(rho, thetas, seeds, domain, axis):
    if rho <= 0:
        raise ValueError(f"rho must be positive, got {rho}")
    if len(thetas) != len(set(thetas)):
        raise ValueError("theta values must be unique")
    if len(seeds) != len(set(seeds)) or any(seed < 0 for seed in seeds):
        raise ValueError("seeds must be unique non-negative integers")
    for theta in thetas:
        if not 1 <= theta < domain.sizes[axis]:
            raise ValueError(
                f"{domain.names[axis]} theta must be in "
                f"1..{domain.sizes[axis] - 1}, got {theta}")


def checkpoint(path, payload):
    """Atomically save progress after every completed AIM run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    tmp.replace(path)


def resume_payload(path, expected):
    """Load a compatible partial result and reject ambiguous checkpoints."""
    with Path(path).open(encoding="utf-8") as f:
        saved = json.load(f)
    for key in ("experiment", "dataset", "attribute", "base_schema", "axis",
                "rho", "thetas", "seeds", "relations"):
        if saved.get(key) != expected.get(key):
            raise ValueError(f"cannot resume: checkpoint {key!r} differs")
    keys = [(row["policy"], row["bounded"], row["seed"], row["theta"])
            for row in saved["rows"]]
    if len(keys) != len(set(keys)):
        raise ValueError("cannot resume: checkpoint contains duplicate rows")
    return saved


def run_one(true, domain, policy, rho, seed, bounded, axis, use_policy):
    estimate, picked = aim.run(
        true, domain, policy, rho, seed,
        use_policy=use_policy, bounded=bounded)
    return {
        "theta": policy.thresholds[axis] if use_policy else None,
        "rho": rho,
        "seed": seed,
        "bounded": bounded,
        "relation": "bounded" if bounded else "unbounded",
        "policy": use_policy,
        "range": metrics.range_by_stratum(true, estimate, axis, domain),
        "axis_picks": sum(axis in S for S in picked),
        "distinct": len(set(picked)),
        "picked": [list(S) for S in picked],
    }


def main(dataset="adult", attribute="age", rho=DEFAULT_RHO, thetas=None,
         seeds=None, relation="both", out=None, quick=False, resume=False):
    encoding, policy_spec = study_modules(dataset)
    records, domain = encode(encoding)
    base_policy = make_policy(domain, policy_spec.THRESHOLDS)
    axis = domain.axis(attribute)
    current = base_policy.thresholds[axis]
    if current is None:
        raise ValueError(f"{attribute} does not have a threshold policy")

    thetas = (default_thetas(domain, base_policy, axis)
              if thetas is None else thetas)
    seeds = DEFAULT_SEEDS if seeds is None else seeds
    if quick:
        thetas = sorted({1, current, domain.sizes[axis] - 1})
        seeds = [0]
        relation = "bounded"
    validate(rho, thetas, seeds, domain, axis)

    out = out or default_out(dataset, attribute, quick)
    relations = relation_values(relation)
    total = len(relations) * len(seeds) * (1 + len(thetas))
    payload = {
        "experiment": "theta-sweep",
        "dataset": encoding.NAME,
        "attribute": attribute,
        "base_schema": base_policy.describe(domain),
        "axis": {
            "index": axis,
            "name": domain.names[axis],
            "size": domain.sizes[axis],
            "base_theta": current,
            "theta_units": theta_units(domain, axis),
        },
        "rho": rho,
        "thetas": thetas,
        "seeds": seeds,
        "relations": [name for _, name in relations],
        "rows": [],
    }
    if resume:
        if not Path(out).exists():
            raise FileNotFoundError(f"cannot resume missing checkpoint: {out}")
        payload = resume_payload(out, payload)
        print(f"resuming {len(payload['rows'])}/{total} completed runs from {out}",
              flush=True)
    else:
        checkpoint(out, payload)

    completed = {
        (row["policy"], row["bounded"], row["seed"], row["theta"])
        for row in payload["rows"]
    }
    started = time.time()

    def record(row):
        payload["rows"].append(row)
        checkpoint(out, payload)
        theta = "standard" if row["theta"] is None else row["theta"]
        widest_band = next(
            band for band, _, _ in reversed(metrics.BANDS)
            if band in row["range"])
        print(f"[{len(payload['rows']):>3}/{total} "
              f"{time.time()-started:6.0f}s] {row['relation']:<9} "
              f"theta={str(theta):<8} seed={row['seed']} {attribute} "
              f"{widest_band}={row['range'][widest_band]:.1f}", flush=True)

    true = pgm.dataset(records, domain)
    for bounded, _ in relations:
        for seed in seeds:
            if (False, bounded, seed, None) not in completed:
                record(run_one(true, domain, base_policy, rho, seed, bounded,
                               axis, use_policy=False))

    for theta in thetas:
        policy = base_policy.with_threshold(axis, theta)
        for bounded, _ in relations:
            for seed in seeds:
                if (True, bounded, seed, theta) not in completed:
                    record(run_one(true, domain, policy, rho, seed, bounded,
                                   axis, use_policy=True))

    print(f"done in {time.time()-started:.0f}s -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="adult")
    parser.add_argument("--attribute", default="age")
    parser.add_argument("--rho", type=float, default=DEFAULT_RHO)
    parser.add_argument("--thetas", type=int, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--relations", choices=("both", "bounded", "unbounded"),
                        default="both")
    parser.add_argument("--out")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    main(args.dataset, args.attribute, args.rho, args.thetas, args.seeds,
         args.relations, args.out, args.quick, args.resume)
