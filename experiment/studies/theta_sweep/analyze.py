"""Summarise a fixed-rho threshold-radius sweep from saved JSON only."""
import argparse
import json
import math
import statistics


BANDS = ["1-2", "3-5", "6-10", "11-20", ">20"]
DEFAULT_PATH = "experiment/studies/theta_sweep/adult/age/results/sweep.json"


def mean(values):
    return statistics.fmean(values) if values else float("nan")


def range_values(row):
    """Read current results and the historical Adult-age result format."""
    return row.get("range", row.get("age_range", {}))


def axis_picks(row):
    return row.get("axis_picks", row.get("age_picks", 0))


def main(path):
    with open(path, encoding="utf-8") as f:
        result = json.load(f)
    if result.get("experiment") not in {"theta-sweep", "age-theta"}:
        raise ValueError(f"not a theta-sweep result: {path}")

    rows = result["rows"]
    thetas = result["thetas"]
    seeds = result["seeds"]
    axis = result["axis"]
    name = axis["name"]
    print(f"{name.upper()} THETA SWEEP (lower error is better)\n")
    print(f"rho={result['rho']}, {name} domain={axis['size']}, "
          f"theta units={axis['theta_units']}")
    print(f"seeds={seeds}\n")

    for relation in result["relations"]:
        bounded = relation == "bounded"
        standard = [r for r in rows
                    if not r["policy"] and bool(r["bounded"]) == bounded]
        if not standard:
            print(f"{relation.upper()}: no completed standard-DP baseline\n")
            continue

        standard_mean = {
            band: mean([range_values(r)[band] for r in standard
                        if band in range_values(r)])
            for band in BANDS
        }
        present = [band for band in BANDS if not math.isnan(standard_mean[band])]
        print(relation.upper())
        print("  standard-DP mean error: "
              + ", ".join(f"{band}={standard_mean[band]:.1f}"
                          for band in present))
        print(f"  {'theta':>5} {name + ' picks':>12} "
              + " ".join(f"{band + ' err/ratio':>17}" for band in present)
              + f" {'widest wins':>12}")

        standard_by_seed = {r["seed"]: r for r in standard}
        for theta in thetas:
            policy = [r for r in rows
                      if r["policy"] and r["theta"] == theta
                      and bool(r["bounded"]) == bounded]
            if not policy:
                continue
            cells = []
            for band in present:
                value = mean([range_values(r)[band] for r in policy
                              if band in range_values(r)])
                ratio = value / standard_mean[band]
                cells.append(f"{value:7.1f}/{ratio:<5.2f}")
            widest = present[-1]
            wins = sum(
                range_values(r)[widest]
                < range_values(standard_by_seed[r["seed"]])[widest]
                for r in policy if r["seed"] in standard_by_seed
            )
            picks = mean([axis_picks(r) for r in policy])
            print(f"  {theta:>5} {picks:>12.1f} " + " ".join(cells)
                  + f" {wins:>5}/{len(policy):<6}")
        print()

    print("Each cell is policy mean error / standard-DP mean error.")
    print(f"read {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", nargs="?", default=DEFAULT_PATH)
    main(ap.parse_args().path)
