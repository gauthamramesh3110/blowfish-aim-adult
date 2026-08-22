"""Sweep one attribute's threshold-policy radius at a fixed privacy budget.

This is orchestration code: it may use both the private mechanism and
evaluation metrics. The dataset and attribute are arguments, so the same study
runner can sweep any ordered attribute declared by a policy-comparison dataset.
"""
import argparse
import importlib
import json
import os
import time
from dataclasses import replace
from pathlib import Path

# Do not contend with the primary sweep's compilation cache. A caller can
# still select another location explicitly.
os.environ.setdefault("BLOWFISH_JAX_CACHE", ".jaxcache-theta-sweep")

import aim
import metrics
import pgm
from data import load
from schema import Threshold, threshold


DEFAULT_RHO = 0.16
DEFAULT_SEEDS = list(range(5))
RESULTS = Path("experiment/results/theta_sweep")


def dataset_module(name):
    """Import a dataset declaration from the policy-comparison study."""
    return importlib.import_module(f"policy_comparison.{name}.dataset")


def default_thetas(attr):
    """A compact logarithmic-ish grid including the declared policy."""
    candidates = {1, 2, 3, 5, 8, 12, attr.policy.theta, attr.size - 1}
    return sorted(theta for theta in candidates if 1 <= theta < attr.size)


def default_out(dataset, attribute, quick=False):
    name = "quick.json" if quick else "sweep.json"
    return str(RESULTS / dataset / attribute / name)


def axis_index(schema, attribute):
    try:
        return schema.names.index(attribute)
    except ValueError as exc:
        raise ValueError(
            f"unknown attribute {attribute!r}; choose from {schema.names}") from exc


def theta_schema(base, axis, theta):
    """Return ``base`` with one attribute's threshold policy replaced."""
    attr = base.attrs[axis]
    if not isinstance(attr.policy, Threshold):
        raise ValueError(f"{attr.name} does not have a threshold policy")
    if not 1 <= theta < attr.size:
        raise ValueError(
            f"{attr.name} theta must be in 1..{attr.size - 1}, got {theta}")

    attrs = list(base.attrs)
    attrs[axis] = replace(attr, policy=threshold(theta))
    return replace(base, name=f"{base.name}-{attr.name}-theta-{theta}",
                   attrs=tuple(attrs))


def theta_units(attr):
    if not attr.encoding:
        return "encoded domain steps"
    _, _, width = attr.encoding
    return f"fixed-width bins (width {width:g})"


def relation_values(name):
    if name == "bounded":
        return [(True, "bounded")]
    if name == "unbounded":
        return [(False, "unbounded")]
    return [(True, "bounded"), (False, "unbounded")]


def validate(rho, thetas, seeds, attr):
    if rho <= 0:
        raise ValueError(f"rho must be positive, got {rho}")
    if len(thetas) != len(set(thetas)):
        raise ValueError("theta values must be unique")
    if len(seeds) != len(set(seeds)) or any(seed < 0 for seed in seeds):
        raise ValueError("seeds must be unique non-negative integers")
    for theta in thetas:
        if not 1 <= theta < attr.size:
            raise ValueError(
                f"{attr.name} theta must be in 1..{attr.size - 1}, got {theta}")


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

    keys = [(r["policy"], r["bounded"], r["seed"], r["theta"])
            for r in saved["rows"]]
    if len(keys) != len(set(keys)):
        raise ValueError("cannot resume: checkpoint contains duplicate rows")
    return saved


def run_one(true, sch, rho, seed, bounded, axis, policy):
    est, picked = aim.run(true, sch, rho, seed,
                          use_policy=policy, bounded=bounded)
    return {
        "theta": sch.attrs[axis].policy.theta if policy else None,
        "rho": rho,
        "seed": seed,
        "bounded": bounded,
        "relation": "bounded" if bounded else "unbounded",
        "policy": policy,
        "range": metrics.range_by_stratum(true, est, axis, sch),
        "axis_picks": sum(axis in S for S in picked),
        "distinct": len(set(picked)),
        "picked": [list(S) for S in picked],
    }


def main(dataset="adult", attribute="age", rho=DEFAULT_RHO, thetas=None,
         seeds=None, relation="both", out=None, quick=False, resume=False):
    spec = dataset_module(dataset)
    recs, base = load(spec)
    axis = axis_index(base, attribute)
    attr = base.attrs[axis]
    if not isinstance(attr.policy, Threshold):
        raise ValueError(f"{attribute} does not have a threshold policy")

    thetas = default_thetas(attr) if thetas is None else thetas
    seeds = DEFAULT_SEEDS if seeds is None else seeds
    if quick:
        thetas = sorted({1, attr.policy.theta, attr.size - 1})
        seeds = [0]
        relation = "bounded"
    validate(rho, thetas, seeds, attr)

    out = out or default_out(dataset, attribute, quick)
    relations = relation_values(relation)
    total = len(relations) * len(seeds) * (1 + len(thetas))
    payload = {
        "experiment": "theta-sweep",
        "dataset": spec.NAME,
        "attribute": attribute,
        "base_schema": base.describe(),
        "axis": {
            "index": axis,
            "name": attr.name,
            "size": attr.size,
            "base_theta": attr.policy.theta,
            "theta_units": theta_units(attr),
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
        (r["policy"], r["bounded"], r["seed"], r["theta"])
        for r in payload["rows"]
    }
    started = time.time()

    def record(row):
        payload["rows"].append(row)
        checkpoint(out, payload)
        done = len(payload["rows"])
        theta = "standard" if row["theta"] is None else row["theta"]
        widest_band = next(
            band for band in reversed(metrics.BANDS) if band[0] in row["range"])[0]
        widest = row["range"][widest_band]
        print(f"[{done:>3}/{total} {time.time()-started:6.0f}s] "
              f"{row['relation']:<9} theta={str(theta):<8} "
              f"seed={row['seed']} {attribute} {widest_band}={widest:.1f}",
              flush=True)

    # Standard-DP AIM does not inspect policy graphs, so it is one shared
    # baseline per relation and seed rather than one redundant run per theta.
    base_true = pgm.dataset(recs, base)
    for bounded, _ in relations:
        for seed in seeds:
            if (False, bounded, seed, None) not in completed:
                record(run_one(base_true, base, rho, seed, bounded, axis,
                               policy=False))

    for theta in thetas:
        sch = theta_schema(base, axis, theta)
        true = pgm.dataset(recs, sch)
        for bounded, _ in relations:
            for seed in seeds:
                if (True, bounded, seed, theta) not in completed:
                    record(run_one(true, sch, rho, seed, bounded, axis,
                                   policy=True))

    print(f"done in {time.time()-started:.0f}s -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="adult",
                    help="dataset under policy_comparison/ (default: adult)")
    ap.add_argument("--attribute", default="age",
                    help="ordered attribute to sweep (default: age)")
    ap.add_argument("--rho", type=float, default=DEFAULT_RHO,
                    help=f"fixed zCDP budget (default: {DEFAULT_RHO})")
    ap.add_argument("--thetas", type=int, nargs="+",
                    help="threshold radii (default: grid derived from domain)")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--relations", choices=("both", "bounded", "unbounded"),
                    default="both")
    ap.add_argument("--out", help="result JSON path")
    ap.add_argument("--quick", action="store_true",
                    help="seed 0, bounded DP, theta 1/current/complete")
    ap.add_argument("--resume", action="store_true",
                    help="continue a compatible partial output without reruns")
    args = ap.parse_args()
    main(args.dataset, args.attribute, args.rho, args.thetas, args.seeds,
         args.relations, args.out, args.quick, args.resume)
