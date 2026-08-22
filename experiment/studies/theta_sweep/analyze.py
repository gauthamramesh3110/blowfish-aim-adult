"""Summarise a fixed-rho threshold-radius sweep from saved JSON only."""
import argparse

from experiment.evaluation import results


DEFAULT_PATH = "experiment/studies/theta_sweep/adult/age/results/sweep.json"


def main(path=DEFAULT_PATH):
    result = results.load(path, "theta_sweep")
    tables = results.tables(result)
    attribute = result["sweep"]["attribute"]
    metrics = tables.metrics[
        (tables.metrics["metric"] == "range")
        & (tables.metrics["attribute"] == attribute)
    ]
    print(f"{attribute.upper()} THETA SWEEP (lower error is better)\n")
    print(f"rho={result['grid']['rho'][0]}, {attribute} domain="
          f"{result['domain'][attribute]}, theta units={result['sweep']['units']}")
    print(f"seeds={result['grid']['seeds']}\n")

    for relation in result["grid"]["relations"]:
        relation_metrics = metrics[metrics["relation"] == relation]
        standard = relation_metrics[relation_metrics["measurement"] == "standard"]
        if standard.empty:
            print(f"{relation.upper()}: no completed standard-DP baseline\n")
            continue

        standard_mean = standard.groupby("band")["value"].mean()
        present = [band for band in results.RANGE_BANDS if band in standard_mean]
        print(relation.upper())
        print("  standard-DP mean error: "
              + ", ".join(f"{band}={standard_mean[band]:.1f}" for band in present))
        print(f"  {'theta':>5} {attribute + ' picks':>12} "
              + " ".join(f"{band + ' err/ratio':>17}" for band in present)
              + f" {'widest wins':>12}")

        standard_widest = standard[standard["band"] == present[-1]][
            ["seed", "value"]].rename(columns={"value": "standard"})
        for theta in result["sweep"]["values"]:
            policy = relation_metrics[
                (relation_metrics["measurement"] == "policy")
                & (relation_metrics["theta"] == theta)
            ]
            if policy.empty:
                continue
            policy_mean = policy.groupby("band")["value"].mean()
            cells = [
                f"{policy_mean[band]:7.1f}/{policy_mean[band]/standard_mean[band]:<5.2f}"
                for band in present
            ]
            widest = policy[policy["band"] == present[-1]][
                ["seed", "value"]].rename(columns={"value": "policy"})
            paired = widest.merge(standard_widest, on="seed")
            wins = int((paired["policy"] < paired["standard"]).sum())

            policy_runs = policy["run"].unique()
            selected = tables.selections[tables.selections["run"].isin(policy_runs)].copy()
            selected["picked"] = selected["clique"].map(lambda clique: attribute in clique)
            picks = selected.groupby("run")["picked"].sum().reindex(
                policy_runs, fill_value=0).mean()
            print(f"  {theta:>5} {picks:>12.1f} " + " ".join(cells)
                  + f" {wins:>5}/{len(paired):<6}")
        print()

    print("Each cell is policy mean error / standard-DP mean error.")
    print(f"read {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default=DEFAULT_PATH)
    main(parser.parse_args().path)
