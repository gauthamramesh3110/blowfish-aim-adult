"""Summarise the saved 2 x 2 experiment; every number is an error."""
import argparse

import numpy as np

from experiment.evaluation import results


DEFAULT_PATH = "experiment/studies/policy_comparison/adult/results/sweep.json"
RELATIONS = ("bounded", "unbounded")


def metric_rows(tables, metric, attribute=None, band=None):
    rows = tables.metrics[tables.metrics["metric"] == metric]
    if attribute is not None:
        rows = rows[rows["attribute"] == attribute]
    if band is not None:
        rows = rows[rows["band"] == band]
    return rows


def stat(rows, rho, relation, measurement):
    values = rows.loc[
        (rows["rho"] == rho)
        & (rows["relation"] == relation)
        & (rows["measurement"] == measurement),
        "value",
    ]
    return float(values.mean()) if not values.empty else float("nan")


def wins(rows, rho, relation):
    paired = rows.loc[
        (rows["rho"] == rho) & (rows["relation"] == relation)
    ].pivot(index="seed", columns="measurement", values="value")
    if not {"standard", "policy"}.issubset(paired):
        return 0, 0
    paired = paired.dropna(subset=["standard", "policy"])
    return int((paired["policy"] < paired["standard"]).sum()), len(paired)


def block(title, rows, rhos, fmt="{:.4f}"):
    print(f"\n{title}")
    print(f"  {'':>9}{'BOUNDED':>34}  |{'UNBOUNDED':>34}")
    print(f"  {'rho':>9}{'standard':>10}{'policy':>10}{'ratio':>8}{'win':>6}  |"
          f"{'standard':>10}{'policy':>10}{'ratio':>8}{'win':>6}")
    for rho in rhos:
        line = f"  {rho:>9}"
        for relation in RELATIONS:
            standard = stat(rows, rho, relation, "standard")
            policy = stat(rows, rho, relation, "policy")
            won, total = wins(rows, rho, relation)
            ratio = policy / standard if np.isfinite(standard) and standard else np.nan
            line += (f"{fmt.format(standard):>10}{fmt.format(policy):>10}"
                     f"{ratio:>8.2f}{won:>4}/{total:<1}")
            if relation == "bounded":
                line += "  |"
        print(line)


def range_score(tables, rhos, relation, ordered):
    won = total = 0
    for rho in rhos:
        for attribute in ordered:
            for band in results.RANGE_BANDS:
                rows = metric_rows(tables, "range", attribute, band)
                standard = stat(rows, rho, relation, "standard")
                policy = stat(rows, rho, relation, "policy")
                if np.isfinite(standard) and np.isfinite(policy):
                    won += policy < standard
                    total += 1
    return won, total


def summary(result, tables, path):
    rhos = sorted(result["grid"]["rho"])
    ordered = list(result["encoding"])
    workload = metric_rows(tables, "workload")
    print("2 x 2 EXPERIMENT SUMMARY (lower error is better)\n")
    print("General 3-way marginal error, average policy/standard-DP ratio:")
    for relation in RELATIONS:
        ratios = [stat(workload, rho, relation, "policy")
                  / stat(workload, rho, relation, "standard") for rho in rhos]
        ratio = float(np.mean(ratios))
        change = (ratio - 1) * 100
        direction = "less" if change < 0 else "more"
        print(f"  {relation:<9} {ratio:.2f}x  "
              f"({abs(change):.0f}% {direction} error)")

    print("\nRange-query comparisons where policy is better:")
    for relation in RELATIONS:
        won, total = range_score(tables, rhos, relation, ordered)
        print(f"  {relation:<9} {won}/{total} ({100 * won / total:.0f}%)")

    rho = max(rhos)
    print(f"\nWidest available ranges at rho={rho} (error in records):")
    for attribute in ordered:
        available = [
            band for band in reversed(results.RANGE_BANDS)
            if np.isfinite(stat(metric_rows(tables, "range", attribute, band),
                                rho, "bounded", "standard"))
        ]
        if not available:
            continue
        band = available[0]
        print(f"  {attribute} ({band})")
        rows = metric_rows(tables, "range", attribute, band)
        for relation in RELATIONS:
            standard = stat(rows, rho, relation, "standard")
            policy = stat(rows, rho, relation, "policy")
            print(f"    {relation:<9} standard DP={standard:.1f}, policy={policy:.1f}, "
                  f"ratio={policy/standard:.2f}")

    print("\nUse --full for every budget-by-attribute table.")
    print(f"\nread {path}")


def full_report(result, tables, path):
    rhos = sorted(result["grid"]["rho"])
    print("=" * 96)
    print("CELL-LEVEL ACCURACY       ratio = policy / standard DP within one relation")
    print("=" * 96)
    block("3-way workload error (AIM's own metric)",
          metric_rows(tables, "workload"), rhos)

    print("\n" + "=" * 96)
    print("RANGE QUERIES              where the threshold policy should pay off")
    print("=" * 96)
    for attribute in result["encoding"]:
        theta = result["thresholds"].get(attribute, "?")
        for band in results.RANGE_BANDS:
            rows = metric_rows(tables, "range", attribute, band)
            if not rows.empty:
                block(f"{attribute} (theta={theta}), interval width {band}",
                      rows, rhos, "{:.1f}")

    print("\n" + "=" * 96)
    print("SELECT diversity (distinct marginals chosen in 10 rounds) -- diagnostic")
    print("=" * 96)
    print(f"  {'rho':>9}{'b-standard':>10}{'b-policy':>10}"
          f"{'u-standard':>10}{'u-policy':>10}")
    for rho in rhos:
        values = []
        for relation in RELATIONS:
            for measurement in ("standard", "policy"):
                rows = tables.runs.loc[
                    (tables.runs["rho"] == rho)
                    & (tables.runs["relation"] == relation)
                    & (tables.runs["measurement"] == measurement),
                    "distinct",
                ]
                values.append(float(rows.mean()))
        print(f"  {rho:>9}" + "".join(f"{value:>10.1f}" for value in values))
    print(f"\nread {path}")


def main(path=DEFAULT_PATH, full=False):
    result = results.load(path, "policy_comparison")
    tables = results.tables(result)
    full_report(result, tables, path) if full else summary(result, tables, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default=DEFAULT_PATH)
    parser.add_argument("--full", action="store_true")
    arguments = parser.parse_args()
    main(arguments.path, arguments.full)
