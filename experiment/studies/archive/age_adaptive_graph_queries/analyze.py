"""Verify completed cases and report paired performance across Adult budgets."""
import argparse
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

from experiment.studies.archive.age_adaptive_aim.run import digest, save
from experiment.studies.archive.age_adaptive_graph_queries.run import (
    ARMS, RHOS, ROOT, SEEDS, case_path, sources_match, verify,
)
from experiment.studies.archive.age_adaptive_transformed_workload.analyze import (
    COLORS, MARKERS, save_csv,
)


LABELS = ("Standard DP · mixed", "Blowfish · mixed", "Blowfish · marginals only")
SUBSETS = ("all", "age", "non_age")
METRICS = (*SUBSETS, "rounds", "weighted_counts", "discounted_rounds",
           "policy_savings", "rho_select", "rho_measure", "terminal_stddev",
           "terminal_dp_stddev", "anneals", "repeated_rounds")
COMPARISONS = (("blowfish_mixed", "dp_mixed"), ("blowfish_mixed", "blowfish_marginals"))


def read_cases(theta, rhos):
    results, paths = [], []
    metadata = None
    for rho in rhos:
        for seed in SEEDS:
            for arm in ARMS:
                path = case_path(theta, rho, seed, arm)
                doc = json.loads(path.read_text(encoding="utf-8"))
                assert doc["case"] == dict(rho=rho, seed=seed, arm=arm)
                if metadata is None:
                    metadata = doc["metadata"]
                assert metadata == doc["metadata"]
                verify(doc)
                ledger = doc["ledger"]
                rounds, warm = ledger["rounds"], ledger["warm"]
                ordinary = rounds[:-1]
                savings = [max(0., e["same_query_dp_rho"] - e["rho_measure"])
                           for e in ordinary
                           if e["same_query_dp_rho"] > e["rho_measure"] * (1 + 1e-12)]
                results.append(dict(
                    **doc["case"], **doc["metrics"], rounds=len(rounds),
                    weighted_counts=sum(e["query_type"] == "weighted_count" for e in rounds),
                    discounted_rounds=len(savings), policy_savings=math.fsum(savings),
                    rho_select=math.fsum(e["rho_select"] for e in rounds),
                    rho_measure=math.fsum(e["rho_measure"] for e in warm + rounds),
                    terminal_stddev=rounds[-1]["stddev"],
                    terminal_dp_stddev=rounds[-1]["sensitivity_dp"]
                    / math.sqrt(2 * rounds[-1]["rho_measure"]),
                    anneals=sum(e["annealed"] for e in rounds),
                    repeated_rounds=sum(e["repeats"] > 1 for e in rounds),
                    predicted_first=doc["public_adult_diagnostics"][0]["predicted_gain"],
                    observed_first=doc["public_adult_diagnostics"][0]["observed_gain"],
                    predicted_terminal=doc["public_adult_diagnostics"][-1]["predicted_gain"],
                    observed_terminal=doc["public_adult_diagnostics"][-1]["observed_gain"],
                    elapsed_seconds=doc["elapsed_seconds"],
                    peak_working_set_mib=doc["peak_working_set_mib"],
                ))
                paths.append(path)
    assert metadata["thresholds"] == {"age": theta}
    assert digest("dataset/adult.csv") == metadata["dataset_sha256"]
    assert sources_match(metadata["source_sha256"])
    return results, paths


def paired_interval(differences):
    mean = float(differences.mean())
    size = len(differences)
    radius = t.ppf(.975, size - 1) * differences.std(ddof=1) / math.sqrt(size)
    return mean, mean - radius, mean + radius


def summarize(results, rhos):
    summary, paired = [], []
    lookup = {(row["rho"], row["seed"], row["arm"]): row for row in results}
    for rho in rhos:
        for metric in METRICS:
            values = {arm: np.array([lookup[rho, seed, arm][metric] for seed in SEEDS])
                      for arm in ARMS}
            for arm in ARMS:
                summary.append(dict(rho=rho, metric=metric, arm=arm,
                                    mean=float(values[arm].mean())))
            for trial, reference in COMPARISONS:
                delta = values[trial] - values[reference]
                difference, low, high = paired_interval(delta)
                percent = (None, None, None)
                if np.all(values[reference] != 0):
                    percent = paired_interval(100 * delta / values[reference])
                paired.append(dict(
                    rho=rho, metric=metric, trial=trial, reference=reference,
                    difference=difference, ci_low=low, ci_high=high,
                    percent_change=percent[0], percent_ci_low=percent[1], percent_ci_high=percent[2],
                    lower_seeds=int((delta < 0).sum()), higher_seeds=int((delta > 0).sum()),
                    seeds=len(delta),
                ))
    return summary, paired


def plot(summary, rhos, theta, output):
    means = {(row["rho"], row["arm"], row["metric"]): row["mean"] for row in summary}
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.1), layout="constrained")
    for axis, metric, title in zip(axes, SUBSETS, ("All 364 tables", "78 with age", "286 without age")):
        for i, arm in enumerate(ARMS):
            errors = [100 * means[rho, arm, metric] for rho in rhos]
            x = rhos if len(rhos) > 1 else (i,)
            axis.plot(x, errors, color=COLORS[i], marker=MARKERS[i],
                      linestyle=("-", "--", "-.")[i], label=LABELS[i])
        if len(rhos) > 1:
            axis.set(xscale="log", xticks=rhos, xticklabels=[f"{rho:g}" for rho in rhos],
                     xlabel="Total privacy budget ρ")
            axis.minorticks_off()
        else:
            axis.set(xticks=[])
        axis.set_title(title)
        axis.grid(axis="y", alpha=.25)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean three-way L1 error (% of row count)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    trial = f"Adult · Adaptive AIM with age threshold θ={theta}"
    if len(rhos) == 1:
        trial += f" and budget ρ={rhos[0]:g}"
    fig.suptitle(f"{trial}\n"
                 "Each point averages five paired seeds. Panel scales differ.")
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"three_way_error.{suffix}", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--theta", type=int, default=4)
    parser.add_argument("--rho", type=float, nargs="+", default=RHOS)
    args = parser.parse_args()
    rhos = sorted(set(args.rho))
    results, paths = read_cases(args.theta, rhos)
    summary, pairs = summarize(results, rhos)
    output = ROOT / "analysis" / f"theta-{args.theta}"
    if rhos != list(RHOS):
        output /= "rho-" + "-".join(f"{rho:g}" for rho in rhos)
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "runs.csv", results)
    save_csv(output / "summary.csv", summary)
    save_csv(output / "paired.csv", pairs)
    plot(summary, rhos, args.theta, output)
    save(output / "manifest.json", dict(
        theta=args.theta, rhos=rhos, seeds=SEEDS, analysis_sha256=digest(__file__),
        cases={path.name: digest(path) for path in paths},
        figures={f.name: digest(f) for f in output.glob("three_way_error.*")},
        intervals="Exploratory, unadjusted paired Student t intervals over algorithm seeds.",
    ))
    print(f"Verified {len(paths)} cases. Analysis written to {output}.", flush=True)


if __name__ == "__main__":
    main()
