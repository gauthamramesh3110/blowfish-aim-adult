"""Run the sweep.  Writes experiment/results/sweep.json.

The harness, and the only module that imports from both sides:

    mechanism/   the DP algorithm.  Sees the real data, spends the budget.
    evaluation/  scores its output against ground truth.  Post-processing
                 only, and something you could not do in a real deployment.

Four arms at every budget -- a 2x2 over the two things the experiment varies:

                     |  stock (release the marginal)  |  policy (release x_G)
    -----------------+--------------------------------+----------------------
    bounded DP       |  bounded-stock                 |  bounded-policy
    unbounded DP     |  unbounded-stock               |  unbounded-policy

The columns isolate the **mechanism**: what the P_G transform does, holding the
privacy definition fixed.  The rows isolate the **relaxation**: what a Blowfish
policy is worth, and that depends entirely on the baseline.  Bounded DP must
protect every substitution in one step, so a threshold policy excuses it from
most of them.  Unbounded DP never protected substitutions cheaply to begin
with, so there is nothing there to relax.

Five zCDP budgets x four arms x five seeds = 100 runs, all on the same seeds so
every comparison is paired.

All fourteen attributes are in play, so SELECT chooses from 91 candidate 2-way
marginals and the workload is 364 3-way marginals.  The round count stays at 10,
as it was on five attributes: budget is not annealed here, so more rounds would
divide the same rho more ways rather than buy coverage.  What that means -- 10
of 91 candidates ever measured -- is a property of the experiment worth reading
off the `distinct` column, not a bug.

    python experiment/run.py            # from the project root
"""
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
ARMS = [(b, p) for b in (True, False) for p in (False, True)]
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


def evaluate(true, est):
    """Both metrics for one fitted model, against the true data."""
    return {
        "wl_mean": metrics.workload_error(true, est),
        "range": {str(a): metrics.range_by_stratum(true, est, a)
                  for a in metrics.ORDINAL},
    }


def main():
    true = pgm.dataset(load())
    rows = []
    t0 = time.time()

    for rho in RHOS:
        for bounded, pol in ARMS:
            for seed in SEEDS:
                est, picked = aim.run(true, rho, seed,
                                      use_policy=pol, bounded=bounded)
                row = evaluate(true, est)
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
        json.dump(rows, open(OUT, "w"))

    print(f"done in {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
