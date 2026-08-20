"""Sweep age's threshold-policy radius at one fixed privacy budget.

This is orchestration code: like the policy-comparison runner beside this
study, it may use both the private mechanism and evaluation metrics. The
mechanism itself remains independent of evaluation and unchanged by this study.
"""
import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path

# Keep this study's compilation cache independent of the primary sweep. The
# environment variable still wins when a caller wants an explicit location.
os.environ.setdefault("BLOWFISH_JAX_CACHE", ".jaxcache-age-theta")

import aim
import metrics
import pgm
from data import load
from datasets import adult
from schema import Threshold, threshold


DEFAULT_RHO = 0.16
DEFAULT_THETAS = [1, 2, 4, 7, 10, 20, 40, 72]
DEFAULT_SEEDS = list(range(5))
OUT = "experiment/results/age_theta/sweep.json"
QUICK_OUT = "experiment/results/age_theta/quick.json"


def age_schema(base, theta):
    """Return ``base`` with only age's immutable policy graph replaced."""
    axis = base.names.index("age")
    attr = base.attrs[axis]
    assert attr.ordinal and isinstance(attr.graph, Threshold)
    if not 1 <= theta < attr.size:
        raise ValueError(f"age theta must be in 1..{attr.size - 1}, got {theta}")

    attrs = list(base.attrs)
    attrs[axis] = replace(attr, graph=threshold(theta))
    return replace(base, name=f"{base.name}-age-theta-{theta}",
                   attrs=tuple(attrs))


def relation_values(name):
    if name == "bounded":
        return [(True, "bounded")]
    if name == "unbounded":
        return [(False, "unbounded")]
    return [(True, "bounded"), (False, "unbounded")]


def validate(rho, thetas, seeds, age_size):
    if rho <= 0:
        raise ValueError(f"rho must be positive, got {rho}")
    if len(thetas) != len(set(thetas)):
        raise ValueError("theta values must be unique")
    if len(seeds) != len(set(seeds)) or any(seed < 0 for seed in seeds):
        raise ValueError("seeds must be unique non-negative integers")
    for theta in thetas:
        if not 1 <= theta < age_size:
            raise ValueError(
                f"age theta must be in 1..{age_size - 1}, got {theta}")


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
    for key in ("experiment", "dataset", "base_schema", "axis", "rho",
                "thetas", "seeds", "relations"):
        if saved.get(key) != expected.get(key):
            raise ValueError(f"cannot resume: checkpoint {key!r} differs")

    keys = [(r["policy"], r["bounded"], r["seed"], r["theta"])
            for r in saved["rows"]]
    if len(keys) != len(set(keys)):
        raise ValueError("cannot resume: checkpoint contains duplicate rows")
    return saved


def run_one(true, sch, rho, seed, bounded, age_axis, policy):
    est, picked = aim.run(true, sch, rho, seed,
                          use_policy=policy, bounded=bounded)
    return {
        "theta": sch.attrs[age_axis].graph.theta if policy else None,
        "rho": rho,
        "seed": seed,
        "bounded": bounded,
        "relation": "bounded" if bounded else "unbounded",
        "policy": policy,
        "age_range": metrics.range_by_stratum(true, est, age_axis, sch),
        "age_picks": sum(age_axis in S for S in picked),
        "distinct": len(set(picked)),
        "picked": [list(S) for S in picked],
    }


def main(rho, thetas, seeds, relation, out, quick=False, resume=False):
    recs, base = load(adult)
    age_axis = base.names.index("age")
    age_attr = base.attrs[age_axis]

    if quick:
        thetas = sorted({1, age_attr.graph.theta, age_attr.size - 1})
        seeds = [0]
        relation = "bounded"

    validate(rho, thetas, seeds, age_attr.size)
    relations = relation_values(relation)
    total = len(relations) * len(seeds) * (1 + len(thetas))
    payload = {
        "experiment": "age-theta",
        "dataset": adult.NAME,
        "base_schema": base.describe(),
        "axis": {
            "index": age_axis,
            "name": age_attr.name,
            "size": age_attr.size,
            "base_theta": age_attr.graph.theta,
            "theta_units": "observed-value rank steps",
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
        widest = row["age_range"].get(">20", float("nan"))
        print(f"[{done:>3}/{total} {time.time()-started:6.0f}s] "
              f"{row['relation']:<9} theta={str(theta):<5} "
              f"seed={row['seed']} age>20={widest:.1f}", flush=True)

    # Standard-DP AIM does not inspect policy graphs, so it is one shared baseline
    # per relation and seed rather than being redundantly rerun for each theta.
    base_true = pgm.dataset(recs, base)
    for bounded, _ in relations:
        for seed in seeds:
            if (False, bounded, seed, None) in completed:
                continue
            record(run_one(base_true, base, rho, seed, bounded, age_axis,
                           policy=False))

    for theta in thetas:
        sch = age_schema(base, theta)
        true = pgm.dataset(recs, sch)
        for bounded, _ in relations:
            for seed in seeds:
                if (True, bounded, seed, theta) in completed:
                    continue
                record(run_one(true, sch, rho, seed, bounded, age_axis,
                               policy=True))

    print(f"done in {time.time()-started:.0f}s -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rho", type=float, default=DEFAULT_RHO,
                    help=f"fixed zCDP budget (default: {DEFAULT_RHO})")
    ap.add_argument("--thetas", type=int, nargs="+", default=DEFAULT_THETAS,
                    help="age threshold radii in observed-rank steps")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--relations", choices=("both", "bounded", "unbounded"),
                    default="both")
    ap.add_argument("--out", help="result JSON path")
    ap.add_argument("--quick", action="store_true",
                    help="seed 0, bounded DP, theta 1/current/complete")
    ap.add_argument("--resume", action="store_true",
                    help="continue a compatible partial output without reruns")
    args = ap.parse_args()
    output = args.out or (QUICK_OUT if args.quick else OUT)
    main(args.rho, args.thetas, args.seeds, args.relations, output, args.quick,
         args.resume)
