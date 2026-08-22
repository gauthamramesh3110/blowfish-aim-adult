"""Run the 2 x 2 policy comparison and save its study-local result JSON.

The two choices are the neighbour rule (bounded or unbounded) and the
measurement (standard marginal counts or the Blowfish graph transform). Five
privacy budgets x four configurations x five seeds gives 100 runs.

This is orchestration code, so it may import both the private mechanism and
evaluation metrics. The mechanism itself remains independent of evaluation.
"""
import argparse
import importlib
import json
import time
from pathlib import Path

import aim
import metrics
import pgm
from data import encode
from policy import make_policy

RHOS = [0.000625, 0.0025, 0.01, 0.04, 0.16]
SEEDS = list(range(5))
# (bounded, use_policy), in the same order used by the results tables.
ARMS = [
    (True, False),    # bounded-standard
    (True, True),     # bounded-policy
    (False, False),   # unbounded-standard
    (False, True),    # unbounded-policy
]
STUDY = Path("experiment/studies/policy_comparison")


def label(bounded, policy):
    return f"{'bounded' if bounded else 'unbounded'}-{'policy' if policy else 'standard'}"


def default_out(dataset, quick):
    """Keep each dataset's artifacts in a sibling result directory."""
    name = "quick.json" if quick else "sweep.json"
    return str(STUDY / dataset / "results" / name)


def evaluate(true, est, domain):
    """Both metrics for one fitted model, against the true data."""
    return {
        "wl_mean": metrics.workload_error(true, est, domain),
        "range": {str(axis): metrics.range_by_stratum(true, est, axis, domain)
                  for axis in domain.ordinal_axes},
    }


def main(dataset="adult", out=None, quick=False):
    encoding = importlib.import_module(
        f"policy_comparison.{dataset}.encoding")
    policy_spec = importlib.import_module(
        f"policy_comparison.{dataset}.policy_spec")

    recs, domain = encode(encoding)
    policy = make_policy(domain, policy_spec.THRESHOLDS)
    out = out or default_out(dataset, quick)
    true = pgm.dataset(recs, domain)
    rhos = [max(RHOS)] if quick else RHOS
    seeds = [SEEDS[0]] if quick else SEEDS
    print(f"{domain}: {len(domain.candidates())} candidates, "
          f"{len(domain.three_way())} 3-way workload", flush=True)
    if quick:
        print(f"quick run: rho={rhos[0]}, seed={seeds[0]}, four configurations",
              flush=True)
    rows = []
    t0 = time.time()

    for rho in rhos:
        for bounded, use_policy in ARMS:
            for seed in seeds:
                est, picked = aim.run(true, domain, policy, rho, seed,
                                      use_policy=use_policy, bounded=bounded)
                row = evaluate(true, est, domain)
                row.update(rho=rho, seed=seed, policy=use_policy,
                           bounded=bounded, arm=label(bounded, use_policy),
                           distinct=len(set(picked)),
                           picked=[list(S) for S in picked])
                rows.append(row)
                print(f"[{time.time()-t0:6.0f}s] rho={rho:<9} "
                      f"{label(bounded, use_policy):<18} seed={seed} "
                      f"wl={row['wl_mean']:.4f}", flush=True)
        # The schema travels with the results.  It is what lets `analyze.py` and
        # `figures.py` stay JSON-only across more than one dataset -- they read
        # the attribute names, the thetas and which axes are ordinal from here
        # instead of holding a literal -- and it makes a saved sweep
        # self-describing.
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"schema": policy.describe(domain), "rows": rows}, f)

    print(f"done in {time.time()-t0:.0f}s -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="adult",
                    help="dataset under policy_comparison/ (default: adult)")
    ap.add_argument("--out", help="result JSON path")
    ap.add_argument("--quick", action="store_true",
                    help="run rho=0.16, seed=0 for all four configurations")
    a = ap.parse_args()
    main(a.dataset, a.out, a.quick)
