"""Aggregate a theta sweep into tables.  Reads JSON only.

Three questions, and they are not the same question:

  1. **What does theta cost?**  Data-independent, so it is in the file's `cost`
     block and needed no run at all: Delta_2 falls with theta while the penalty
     rises, so the product has a maximum somewhere in the middle.

  2. **Does the crossover track theta?**  Bucketed in units of each theta's own
     protection width.  If the transform starts winning at intervals wider than
     roughly theta, the crossover sits in the same relative band at every theta
     and the answer is yes.

  3. **Which theta is best for a query of a given width?**  Bucketed in absolute
     width, which is the question a person with a workload actually has.  The
     two views disagree whenever theta changes what "wide" means, which is why
     the sweep stores the width curve rather than a banding.

    python experiment/evaluation/theta_analyze.py [path]
"""
import json
import sys

import numpy as np

import results

PATH = sys.argv[1] if len(sys.argv) > 1 else "experiment/results/theta-age.json"
B = json.load(open(PATH))
ROWS, THETAS, ATTR = B["rows"], B["thetas"], B["attr"]
RHOS = sorted({r["rho"] for r in ROWS})
ABS_BANDS = [("1-2", 1, 2), ("3-5", 3, 5), ("6-10", 6, 10),
             ("11-20", 11, 20), (">20", 21, 10 ** 9)]
K = next(a["size"] for a in B["schema"]["attrs"] if a["name"] == ATTR)


def sel(rho, bounded, theta):
    return [r for r in ROWS if r["rho"] == rho and r["bounded"] == bounded
            and r["theta"] == theta]


def mean_curve(rho, bounded, theta):
    """Width -> error, averaged over seeds."""
    rs = sel(rho, bounded, theta)
    if not rs:
        return {}
    cs = [results.curve(r) for r in rs]
    return {w: float(np.mean([c[w] for c in cs])) for w in cs[0]}


def stat(rho, bounded, theta, key):
    v = [r[key] for r in sel(rho, bounded, theta)]
    return float(np.mean(v)) if v else float("nan")


print("=" * 100)
print(f"1. WHAT THETA COSTS   {ATTR}, k={K}.  Data-independent -- no run, no budget.")
print("=" * 100)
print(f"{'theta':>6}{'edges':>8}{'D2':>9}{'penalty':>10}{'cell err':>10}"
      f"{'vs stock':>10}   |{'D2':>9}{'penalty':>10}{'cell err':>10}{'vs stock':>10}")
print(f"{'':>6}{'':>8}{'UNBOUNDED':>29}{'':>10}   |{'BOUNDED':>29}{'':>10}")
for t in THETAS:
    c = B["cost"][str(t)]
    u, b = c["unbounded"], c["bounded"]
    print(f"{t:>6}{u['edges']:>8}{u['delta']:>9.4f}{u['penalty']:>10.1f}"
          f"{u['cell_err']:>10.1f}{u['cell_err']/K:>10.2f}   |"
          f"{b['delta']:>9.4f}{b['penalty']:>10.1f}{b['cell_err']:>10.1f}"
          f"{b['cell_err']/(np.sqrt(2)*K):>10.2f}")

print("\n" + "=" * 100)
print("   measured cell cost (3-way workload), policy / stock at the same rho and seed")
print("=" * 100)
print(f"{'rho':>9}{'relation':>11}" + "".join(f"{'t='+str(t):>9}" for t in THETAS))
for rho in RHOS:
    for bounded in (True, False):
        s = stat(rho, bounded, None, "wl_mean")
        row = f"{rho:>9}{'bounded' if bounded else 'unbounded':>11}"
        for t in THETAS:
            row += f"{stat(rho, bounded, t, 'wl_mean')/s:>9.2f}"
        print(row)

print("\n" + "=" * 100)
print("2. DOES THE CROSSOVER TRACK THETA?   ratio in bands of each theta's own width")
print("=" * 100)
for rho in RHOS:
    for bounded in (True, False):
        print(f"\n  rho={rho}, {'bounded' if bounded else 'unbounded'} DP")
        print(f"    {'theta':>6}" + "".join(f"{n:>9}" for n, _, _ in results.REL_BANDS))
        stock = mean_curve(rho, bounded, None)
        for t in THETAS:
            pc = mean_curve(rho, bounded, t)
            if not pc:
                continue
            sb = results.bucket_relative(stock, t)
            pb = results.bucket_relative(pc, t)
            line = f"    {t:>6}"
            for n, _, _ in results.REL_BANDS:
                line += f"{pb[n]/sb[n]:>9.2f}" if n in pb else f"{'-':>9}"
            print(line)

print("\n" + "=" * 100)
print("3. WHICH THETA IS BEST AT A GIVEN WIDTH?   ratio in absolute width bands")
print("=" * 100)
for rho in RHOS:
    for bounded in (True, False):
        print(f"\n  rho={rho}, {'bounded' if bounded else 'unbounded'} DP")
        print(f"    {'theta':>6}" + "".join(f"{n:>9}" for n, _, _ in ABS_BANDS))
        stock = mean_curve(rho, bounded, None)
        sb = results.bucket_absolute(stock, ABS_BANDS)
        best = {}
        for t in THETAS:
            pc = mean_curve(rho, bounded, t)
            if not pc:
                continue
            pb = results.bucket_absolute(pc, ABS_BANDS)
            line = f"    {t:>6}"
            for n, _, _ in ABS_BANDS:
                if n in pb:
                    r = pb[n] / sb[n]
                    line += f"{r:>9.2f}"
                    if n not in best or r < best[n][1]:
                        best[n] = (t, r)
                else:
                    line += f"{'-':>9}"
            print(line)
        print(f"    {'best':>6}" + "".join(
            f"{'t='+str(best[n][0]) if n in best else '-':>9}"
            for n, _, _ in ABS_BANDS))

print("\n" + "=" * 100)
print("SELECT diagnostic -- does theta change which marginals get picked?")
print("=" * 100)
print(f"{'rho':>9}{'relation':>11}{'stock':>9}" + "".join(f"{'t='+str(t):>9}" for t in THETAS))
for rho in RHOS:
    for bounded in (True, False):
        row = (f"{rho:>9}{'bounded' if bounded else 'unbounded':>11}"
               f"{stat(rho, bounded, None, 'distinct'):>9.1f}")
        for t in THETAS:
            row += f"{stat(rho, bounded, t, 'distinct'):>9.1f}"
        print(row)

print(f"\nread {PATH}: {len(ROWS)} rows, thetas {THETAS}, rho {RHOS}")
print("theta is part of the privacy promise -- these arms do not protect the")
print("same thing.  This is a cost/benefit surface over policies, not an")
print("equal-privacy comparison.")
