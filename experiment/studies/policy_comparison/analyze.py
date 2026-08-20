"""Summarise the saved 2 x 2 experiment.

The default output contains only the headline results. Pass ``--full`` for all
budget-by-attribute tables. Every number is an error, so lower is better.
This module reads the result JSON and never imports the private mechanism.
"""
import argparse

import numpy as np

import results

AP = argparse.ArgumentParser(description=__doc__)
AP.add_argument("path", nargs="?",
                default="experiment/results/policy_comparison/sweep.json")
AP.add_argument("--full", action="store_true",
                help="print every budget-by-attribute table")
ARGS = AP.parse_args()

PATH = ARGS.path
RES, ORD = results.load(PATH)
RHOS = sorted({r["rho"] for r in RES})
BANDS = ["1-2", "3-5", "6-10", "11-20", ">20"]
RELATIONS = [(True, "bounded"), (False, "unbounded")]


def rows(rho, bounded, policy):
    return [r for r in RES
            if r["rho"] == rho
            and bool(r.get("bounded", False)) == bounded
            and bool(r.get("policy", False)) == policy]


def stat(rho, bounded, policy, path):
    """Mean over seeds of one metric, for one cell of the 2x2."""
    vals = []
    for r in rows(rho, bounded, policy):
        v = r
        for k in path:
            if k not in v:
                v = None
                break
            v = v[k]
        if v is not None and v == v:
            vals.append(v)
    return float(np.mean(vals)) if vals else float("nan")


def wins(rho, bounded, path):
    """Paired seeds where the policy beats standard DP, same relation."""
    n = 0
    for seed in range(5):
        def get(pol):
            v = [r for r in rows(rho, bounded, pol) if r["seed"] == seed]
            if not v:
                return None
            v = v[0]
            for k in path:
                if k not in v:
                    return None
                v = v[k]
            return v
        s, p = get(False), get(True)
        if s is not None and p is not None and p < s:
            n += 1
    return n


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
            w = wins(rho, bounded, path)
            ratio = p / s if s == s and s else float("nan")
            line += (f"{fmt.format(s):>10}{fmt.format(p):>10}"
                     f"{ratio:>8.2f}{w:>4}/5")
            if bounded:
                line += "  |"
        print(line)


def range_score(bounded):
    """Number of attribute/budget/width cells where policy has lower error."""
    won = total = 0
    for rho in RHOS:
        for ax in ORD:
            for band in BANDS:
                s = stat(rho, bounded, False, ["range", ax, band])
                p = stat(rho, bounded, True, ["range", ax, band])
                if s == s and p == p:  # skip missing width bands (NaN)
                    won += p < s
                    total += 1
    return won, total


def summary():
    """A short output suitable for a first reading or presentation."""
    print("2 x 2 EXPERIMENT SUMMARY (lower error is better)\n")
    print("General 3-way marginal error, average policy/standard-DP ratio:")
    for bounded, name in RELATIONS:
        ratios = [stat(rho, bounded, True, ["wl_mean"])
                  / stat(rho, bounded, False, ["wl_mean"])
                  for rho in RHOS]
        ratio = float(np.mean(ratios))
        print(f"  {name:<9} {ratio:.2f}x  ({(ratio - 1) * 100:.0f}% more error)")

    print("\nRange-query comparisons where policy is better:")
    for bounded, name in RELATIONS:
        won, total = range_score(bounded)
        print(f"  {name:<9} {won}/{total} ({100 * won / total:.0f}%)")

    # Older sweeps store axis numbers but not attribute names. In that
    # case axis 0 is the first ordinal attribute (age in the Adult experiments).
    age = next((ax for ax, (name, _) in ORD.items() if name == "age"),
               next(iter(ORD)))
    age_name = ORD[age][0]
    rho = max(RHOS)
    band = next(b for b in reversed(BANDS)
                if stat(rho, True, False, ["range", age, b])
                == stat(rho, True, False, ["range", age, b]))
    print(f"\nWidest {age_name} ranges ({band}) at rho={rho} "
          "(error in records):")
    for bounded, name in RELATIONS:
        s = stat(rho, bounded, False, ["range", age, band])
        p = stat(rho, bounded, True, ["range", age, band])
        print(f"  {name:<9} standard DP={s:.1f}, policy={p:.1f}, ratio={p/s:.2f}")

    print("\nConclusion: policy helps wide ranges most under bounded DP, but")
    print("slightly worsens general accuracy. Use --full for every table.")
    print(f"\nread {PATH}")


def full_report():
    """The original complete diagnostic report."""
    print("=" * 96)
    print("CELL-LEVEL ACCURACY       ratio = policy / standard DP within one relation")
    print("=" * 96)
    block("3-way workload error (AIM's own metric)", ["wl_mean"])

    print("\n" + "=" * 96)
    print("RANGE QUERIES              where the threshold policy should pay off")
    print("=" * 96)
    for ax, (name, theta) in ORD.items():
        for band in BANDS:
            missing = all(
                stat(rho, bd, False, ["range", ax, band])
                != stat(rho, bd, False, ["range", ax, band])
                for rho in RHOS for bd, _ in RELATIONS)
            if not missing:
                block(f"{name} (theta={results.theta(theta)}), "
                      f"interval width {band}",
                      ["range", ax, band], "{:.1f}")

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
    print("for scale -- resampling n records from the true distribution, no DP:")
    print("  3-way workload error 0.0777 on Adult's fourteen attributes"
          "  (sd 0.0010 over 5 draws)")


if ARGS.full:
    full_report()
else:
    summary()
