"""Summarise the saved 2 x 2 experiment.

The default output contains only the headline results. Pass ``--full`` for all
budget-by-attribute tables. Every number is an error, so lower is better.
This module reads the result JSON and never imports the private mechanism.
"""
import argparse

import numpy as np

from experiment.evaluation import results

AP = argparse.ArgumentParser(description=__doc__)
AP.add_argument("path", nargs="?",
                default="experiment/studies/policy_comparison/adult/results/sweep.json")
AP.add_argument("--full", action="store_true",
                help="print every budget-by-attribute table")
ARGS = AP.parse_args()

PATH = ARGS.path
RESULT = results.load(PATH, "policy_comparison")
RES = RESULT["runs"]
ORD = {name: (name, RESULT["thresholds"].get(name))
       for name in RESULT["encoding"]}
RHOS = sorted({r["rho"] for r in RES})
SEEDS = sorted({r["seed"] for r in RES})
BANDS = ["1-2", "3-5", "6-10", "11-20", ">20"]
RELATIONS = [(True, "bounded"), (False, "unbounded")]


def rows(rho, bounded, policy):
    return [r for r in RES
            if r["rho"] == rho
            and r["relation"] == ("bounded" if bounded else "unbounded")
            and r["measurement"] == ("policy" if policy else "standard")]


def stat(rho, bounded, policy, path):
    """Mean over seeds of one metric, for one cell of the 2x2."""
    vals = []
    for r in rows(rho, bounded, policy):
        v = results.value(r, path)
        if v is not None and v == v:
            vals.append(v)
    return float(np.mean(vals)) if vals else float("nan")


def wins(rho, bounded, path):
    """Paired seeds where the policy beats standard DP, same relation."""
    n = total = 0
    for seed in SEEDS:
        def get(pol):
            v = [r for r in rows(rho, bounded, pol) if r["seed"] == seed]
            if not v:
                return None
            v = v[0]
            return results.value(v, path)
        s, p = get(False), get(True)
        if s is not None and p is not None and p < s:
            n += 1
        if s is not None and p is not None:
            total += 1
    return n, total


def block(title, path, fmt="{:.4f}"):
    """One metric, both relations, with the policy/standard-DP ratio."""
    print(f"\n{title}")
    print(f"  {'':>9}{'BOUNDED':>34}  |{'UNBOUNDED':>34}")
    print(f"  {'rho':>9}{'standard':>10}{'policy':>10}{'ratio':>8}{'win':>6}  |"
          f"{'standard':>10}{'policy':>10}{'ratio':>8}{'win':>6}")
    for rho in RHOS:
        line = f"  {rho:>9}"
        for bounded, _ in RELATIONS:
            s = stat(rho, bounded, False, path)
            p = stat(rho, bounded, True, path)
            w, n = wins(rho, bounded, path)
            ratio = p / s if s == s and s else float("nan")
            line += (f"{fmt.format(s):>10}{fmt.format(p):>10}"
                     f"{ratio:>8.2f}{w:>4}/{n:<1}")
            if bounded:
                line += "  |"
        print(line)


def range_score(bounded):
    """Number of attribute/budget/width cells where policy has lower error."""
    won = total = 0
    for rho in RHOS:
        for ax in ORD:
            for band in BANDS:
                s = stat(rho, bounded, False, ["range_error", ax, band])
                p = stat(rho, bounded, True, ["range_error", ax, band])
                if s == s and p == p:  # skip missing width bands (NaN)
                    won += p < s
                    total += 1
    return won, total


def summary():
    """A short output suitable for a first reading or presentation."""
    print("2 x 2 EXPERIMENT SUMMARY (lower error is better)\n")
    print("General 3-way marginal error, average policy/standard-DP ratio:")
    for bounded, name in RELATIONS:
        ratios = [stat(rho, bounded, True, ["workload_error"])
                  / stat(rho, bounded, False, ["workload_error"])
                  for rho in RHOS]
        ratio = float(np.mean(ratios))
        change = (ratio - 1) * 100
        direction = "less" if change < 0 else "more"
        print(f"  {name:<9} {ratio:.2f}x  "
              f"({abs(change):.0f}% {direction} error)")

    print("\nRange-query comparisons where policy is better:")
    for bounded, name in RELATIONS:
        won, total = range_score(bounded)
        print(f"  {name:<9} {won}/{total} ({100 * won / total:.0f}%)")

    rho = max(RHOS)
    print(f"\nWidest available ranges at rho={rho} (error in records):")
    for ax, (attr, _) in ORD.items():
        available = [b for b in reversed(BANDS)
                     if stat(rho, True, False, ["range_error", ax, b])
                     == stat(rho, True, False, ["range_error", ax, b])]
        if not available:
            continue
        band = available[0]
        print(f"  {attr} ({band})")
        for bounded, name in RELATIONS:
            s = stat(rho, bounded, False, ["range_error", ax, band])
            p = stat(rho, bounded, True, ["range_error", ax, band])
            print(f"    {name:<9} standard DP={s:.1f}, policy={p:.1f}, "
                  f"ratio={p/s:.2f}")

    print("\nUse --full for every budget-by-attribute table.")
    print(f"\nread {PATH}")


def full_report():
    """The original complete diagnostic report."""
    print("=" * 96)
    print("CELL-LEVEL ACCURACY       ratio = policy / standard DP within one relation")
    print("=" * 96)
    block("3-way workload error (AIM's own metric)", ["workload_error"])

    print("\n" + "=" * 96)
    print("RANGE QUERIES              where the threshold policy should pay off")
    print("=" * 96)
    for ax, (name, theta) in ORD.items():
        for band in BANDS:
            missing = all(
                stat(rho, bd, False, ["range_error", ax, band])
                != stat(rho, bd, False, ["range_error", ax, band])
                for rho in RHOS for bd, _ in RELATIONS)
            if not missing:
                block(f"{name} (theta={results.theta(theta)}), "
                      f"interval width {band}",
                      ["range_error", ax, band], "{:.1f}")

    print("\n" + "=" * 96)
    print("SELECT diversity (distinct marginals chosen in 10 rounds) -- diagnostic")
    print("=" * 96)
    print(f"  {'rho':>9}{'b-standard':>10}{'b-policy':>10}"
          f"{'u-standard':>10}{'u-policy':>10}")
    for rho in RHOS:
        print(f"  {rho:>9}"
              + "".join(f"{stat(rho, bd, pol, ['distinct']):>10.1f}"
                        for bd, _ in RELATIONS for pol in (False, True)))

    print(f"\nread {PATH}")


if ARGS.full:
    full_report()
else:
    summary()
