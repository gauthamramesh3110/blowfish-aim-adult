"""Run the 2 x 2 experiment and write ``experiment/results/sweep.json``.

The two choices are the neighbour rule (bounded or unbounded) and the
measurement (standard marginal counts or the Blowfish graph transform). Five
privacy budgets x four configurations x five seeds gives 100 runs.

This is the only module that imports both the private mechanism and the
evaluation code. See the project README for the experiment in plain language.
"""
import argparse
import importlib
import json
import resource
import time

import jax

import aim
import metrics
import pgm
from data import load

RHOS = [0.000625, 0.0025, 0.01, 0.04, 0.16]
SEEDS = list(range(5))
# (bounded, use_policy), in the same order used by the results tables.
ARMS = [
    (True, False),    # bounded-stock
    (True, True),     # bounded-policy
    (False, False),   # unbounded-stock
    (False, True),    # unbounded-policy
]
OUT = "experiment/results/sweep.json"

# JAX keeps every compiled program it has ever seen.  Across 100 runs that is
# the largest thing in the process, and it plateaus around 5 GB -- close enough
# to this machine's headroom to be worth bounding.  Dropping the in-memory cache
# is nearly free because `pgm` writes a persistent one to disk: what is thrown
# away here is re-read rather than recompiled.
RSS_LIMIT_GB = 6.0


def rss_gb():
    """Resident set *now*, in GB.

    Not `ru_maxrss`, which is a high-water mark: it never falls, so a guard
    reading it would latch on and clear the cache every round thereafter.
    """
    with open("/proc/self/statm") as f:
        pages = int(f.read().split()[1])
    return pages * resource.getpagesize() / 1e9


def label(bounded, policy):
    return f"{'bounded' if bounded else 'unbounded'}-{'policy' if policy else 'stock'}"


def evaluate(true, est, sch):
    """Both metrics for one fitted model, against the true data."""
    return {
        "wl_mean": metrics.workload_error(true, est, sch),
        "range": {str(a): metrics.range_by_stratum(true, est, a, sch)
                  for a in sch.ordinal_axes},
    }


def main(dataset="adult", out=OUT):
    spec = importlib.import_module(f"datasets.{dataset}")
    recs, sch = load(spec)
    true = pgm.dataset(recs, sch)
    print(f"{sch}: {len(sch.candidates())} candidates, "
          f"{len(sch.three_way())} 3-way workload", flush=True)
    rows = []
    t0 = time.time()

    for rho in RHOS:
        for bounded, pol in ARMS:
            for seed in SEEDS:
                est, picked = aim.run(true, sch, rho, seed,
                                      use_policy=pol, bounded=bounded)
                row = evaluate(true, est, sch)
                row.update(rho=rho, seed=seed, policy=pol, bounded=bounded,
                           arm=label(bounded, pol),
                           distinct=len(set(picked)),
                           picked=[list(S) for S in picked])
                rows.append(row)
                print(f"[{time.time()-t0:6.0f}s] rho={rho:<9} "
                      f"{label(bounded, pol):<18} seed={seed} "
                      f"wl={row['wl_mean']:.4f} rss={rss_gb():.1f}G", flush=True)
                if rss_gb() > RSS_LIMIT_GB:
                    jax.clear_caches()
        # The schema travels with the results.  It is what lets `analyze.py` and
        # `figures.py` stay JSON-only across more than one dataset -- they read
        # the attribute names, the thetas and which axes are ordinal from here
        # instead of holding a literal -- and it makes an archived sweep
        # self-describing.
        json.dump({"schema": sch.describe(), "rows": rows}, open(out, "w"))

    print(f"done in {time.time()-t0:.0f}s -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="adult",
                    help="module in mechanism/datasets/ (default: adult)")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    main(a.dataset, a.out)
