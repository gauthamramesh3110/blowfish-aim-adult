"""Summarise a fixed-rho threshold-radius sweep from saved JSON only."""
import argparse
import math
import statistics

from experiment.evaluation import results


BANDS = ["1-2", "3-5", "6-10", "11-20", ">20"]
DEFAULT_PATH = "experiment/studies/theta_sweep/adult/age/results/sweep.json"


def mean(values):
    return statistics.fmean(values) if values else float("nan")


def main(path):
    result = results.load(path, "theta_sweep")

    rows = result["runs"]
    thetas = result["sweep"]["values"]
    seeds = result["grid"]["seeds"]
    name = result["sweep"]["attribute"]
    units = result["sweep"]["units"]
    print(f"{name.upper()} THETA SWEEP (lower error is better)\n")
    print(f"rho={result['grid']['rho'][0]}, {name} domain={result['domain'][name]}, "
          f"theta units={units}")
    print(f"seeds={seeds}\n")

    for relation in result["grid"]["relations"]:
        standard = [r for r in rows
                    if r["measurement"] == "standard" and r["relation"] == relation]
        if not standard:
            print(f"{relation.upper()}: no completed standard-DP baseline\n")
            continue

        standard_mean = {
            band: mean([r["range_error"][name][band] for r in standard
                        if band in r["range_error"][name]])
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
            policy = [r for r in rows if r["measurement"] == "policy"
                      and r["theta"] == theta and r["relation"] == relation]
            if not policy:
                continue
            cells = []
            for band in present:
                value = mean([r["range_error"][name][band] for r in policy
                              if band in r["range_error"][name]])
                ratio = value / standard_mean[band]
                cells.append(f"{value:7.1f}/{ratio:<5.2f}")
            widest = present[-1]
            wins = sum(
                r["range_error"][name][widest]
                < standard_by_seed[r["seed"]]["range_error"][name][widest]
                for r in policy if r["seed"] in standard_by_seed
            )
            picks = mean([sum(name in clique for clique in r["selected"])
                          for r in policy])
            print(f"  {theta:>5} {picks:>12.1f} " + " ".join(cells)
                  + f" {wins:>5}/{len(policy):<6}")
        print()

    print("Each cell is policy mean error / standard-DP mean error.")
    print(f"read {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", nargs="?", default=DEFAULT_PATH)
    main(ap.parse_args().path)
