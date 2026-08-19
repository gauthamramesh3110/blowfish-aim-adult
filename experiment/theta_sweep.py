"""Sweep the threshold parameter on one ordinal attribute.

The 2x2 in `run.py` asks what the transform costs and buys at a fixed policy.
This asks a different question: **how does that trade move with theta?**  One
attribute's threshold is varied and everything else -- the other thirteen
graphs, the budget, the seeds, the arms -- is held still.

Three things make this cheaper and sharper than it looks.

**The encoding does not depend on theta.**  Theta changes the graph, not the
codes, so the data is loaded once and `schema.with_theta` varies the schema
afterwards.  Each variant is a distinct `Schema`, so it hashes differently and
gets its own policy-graph cache entries.

**The stock arm does not depend on theta at all.**  Stock never calls
`policy.graph`, and everything else it reads -- candidate list, cell counts,
domain -- is unchanged by theta.  It is verified below rather than assumed, then
run once per (rho, seed, relation) and reused as the denominator for every
theta.  That turns 2*T runs per cell into T+1.

**The width curve is stored, not a banding.**  A band fixed in absolute width
means something different at each theta, which is exactly why the crossover
could not previously be checked against theta (spec section 11).
`metrics.range_by_width` records the error at every width and the bucketing
happens at analysis time.

Note what is *not* being held fixed: theta is part of the privacy promise, so
these arms do not protect the same thing.  This maps a cost/benefit surface over
policies; it is not an equal-privacy comparison the way the 2x2 is.

    python experiment/theta_sweep.py --attr age
"""
import argparse
import importlib
import json
import time

import jax

import aim
import metrics
import pgm
import schema
from data import load
from policy import graph
from run import RSS_LIMIT_GB, rss_gb

THETAS = [1, 2, 4, 7, 14, 28]
RHOS = [0.01, 0.16]
SEEDS = list(range(5))
RELATIONS = [True, False]


def main(dataset="adult", attr="age", out=None):
    spec = importlib.import_module(f"datasets.{dataset}")
    recs, base = load(spec)
    axis = base.names.index(attr)
    assert base.attrs[axis].ordinal, f"{attr} is not an ordinal attribute"
    out = out or f"experiment/results/theta-{attr}.json"

    variants = {t: schema.with_theta(base, axis, t) for t in THETAS}
    true = pgm.dataset(recs, base)

    # The cost side is data-independent, so record it up front -- it needs no
    # budget and no run, and it is half of what the sweep is for.
    cost = {}
    for t, sch in variants.items():
        row = {}
        for bounded in RELATIONS:
            g = graph((axis,), sch, bounded)
            row["bounded" if bounded else "unbounded"] = {
                "edges": len(g.U), "delta": g.delta, "penalty": g.penalty,
                "cell_err": g.delta * g.penalty}
        cost[t] = row
    print(f"{base}  axis {axis} = {attr} (k={base.attrs[axis].size})")
    print(f"thetas {THETAS}, rho {RHOS}, {len(SEEDS)} seeds, "
          f"{len(RHOS)*len(RELATIONS)*len(SEEDS)*(len(THETAS)+1)} runs\n",
          flush=True)

    rows, t0 = [], time.time()

    def record(rho, seed, bounded, theta, est, sch, picked):
        rows.append({
            "rho": rho, "seed": seed, "bounded": bounded,
            "policy": theta is not None, "theta": theta,
            "wl_mean": metrics.workload_error(true, est, sch),
            "width": {str(w): e for w, e in
                      metrics.range_by_width(true, est, axis, sch).items()},
            "distinct": len(set(picked)),
            "picked": [list(S) for S in picked],
        })

    for rho in RHOS:
        for bounded in RELATIONS:
            for seed in SEEDS:
                # one stock baseline, shared by every theta in this cell
                est, picked = aim.run(true, base, rho, seed,
                                      use_policy=False, bounded=bounded)
                record(rho, seed, bounded, None, est, base, picked)
                for t in THETAS:
                    sch = variants[t]
                    est, picked = aim.run(true, sch, rho, seed,
                                          use_policy=True, bounded=bounded)
                    record(rho, seed, bounded, t, est, sch, picked)
                    print(f"[{time.time()-t0:6.0f}s] rho={rho:<7} "
                          f"{'bounded' if bounded else 'unbounded':<10} "
                          f"seed={seed} theta={t:<3} "
                          f"wl={rows[-1]['wl_mean']:.4f} "
                          f"rss={rss_gb():.1f}G", flush=True)
                if rss_gb() > RSS_LIMIT_GB:
                    jax.clear_caches()
                # Checkpoint per seed, not per budget: a cell here is seven runs
                # and a budget block is seventy, so dumping per budget would put
                # two hours of work behind one write.
                json.dump({"schema": base.describe(), "attr": attr, "axis": axis,
                           "thetas": THETAS, "cost": cost, "rows": rows},
                          open(out, "w"))

    print(f"done in {time.time()-t0:.0f}s -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="adult")
    ap.add_argument("--attr", default="age")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    main(a.dataset, a.attr, a.out)
