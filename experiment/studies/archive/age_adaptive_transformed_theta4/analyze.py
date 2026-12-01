"""Report paired comparisons and plot only five-seed means at each rho."""

import argparse
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
from scipy.stats import t

from experiment.studies.archive.age_adaptive_aim.run import digest, save
from experiment.studies.archive.age_adaptive_transformed_workload.analyze import (
    COLORS, MARKERS, METRICS, save_csv,
)
from experiment.studies.archive.age_adaptive_transformed_theta4.run import (
    ARMS, RHOS, ROOT, SEEDS, THETA, case_path, verify,
)


LABELS = ("Standard DP", "Transform, equal budget", "Transform, proportional budget")
TABLE_COUNTS = {"all": 364, "age": 78, "non_age": 286}


def read_results():
    cases = {}
    metadata = None
    for rho in RHOS:
        for seed in SEEDS:
            for arm in ARMS:
                path = case_path(rho, seed, arm)
                doc = json.loads(path.read_text(encoding="utf-8"))
                assert doc["case"] == dict(rho=rho, seed=seed, arm=arm)
                if metadata is None:
                    metadata = doc["metadata"]
                assert metadata == doc["metadata"]
                verify(doc["ledger"], rho, arm, "age", len(metadata["domain"]))
                for label, count in TABLE_COUNTS.items():
                    subset = [row for row in doc["tables"] if label == "all" or (
                        row["transformed"] == (label == "age")
                    )]
                    assert len(subset) == count
                    for metric, field in (("modified", "modified_mae"), ("cell_l1", "cell_l1")):
                        assert math.isclose(doc["metrics"][f"{metric}_{label}"],
                                            np.mean([row[field] for row in subset]))
                rounds = doc["ledger"]["rounds"]
                measurements = doc["ledger"]["warm"] + rounds
                cases[rho, seed, arm] = dict(
                    **doc["case"], **doc["metrics"], rounds=len(rounds),
                    age_rounds=sum("age" in row["clique"] for row in rounds),
                    age_budget_share=sum(row["rho_measure"] for row in measurements
                                         if "age" in row["clique"]) / rho,
                    saved_share=sum(row["saved_against_nominal"] for row in measurements) / rho,
                )
    assert metadata["thresholds"] == {"age": THETA}
    assert digest("dataset/adult.csv") == metadata["dataset_sha256"]
    assert all(digest(path) == sha for path, sha in metadata["source_sha256"].items())
    return cases


def summarize(cases):
    summary, paired = [], []
    for rho in RHOS:
        for metric in METRICS + ("rounds", "age_rounds", "age_budget_share", "saved_share"):
            values = {arm: np.array([cases[rho, seed, arm][metric] for seed in SEEDS])
                      for arm in ARMS}
            for arm in ARMS:
                summary.append(dict(rho=rho, metric=metric, arm=arm, mean=values[arm].mean()))
            if metric not in METRICS:
                continue
            for trial, baseline in ((ARMS[1], ARMS[0]), (ARMS[2], ARMS[0]), (ARMS[2], ARMS[1])):
                diff = values[trial] - values[baseline]
                mean = diff.mean()
                half = t.ppf(.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
                paired.append(dict(rho=rho, metric=metric, trial=trial, reference=baseline,
                                   difference=mean, percent_lower=-100 * mean / values[baseline].mean(),
                                   lower_seeds=int((diff < 0).sum()), n=len(diff),
                                   ci95_low=mean - half, ci95_high=mean + half))
    return summary, paired


def plot(summary, output):
    means = {(row["rho"], row["arm"], row["metric"]): row["mean"] for row in summary}
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.3), layout="constrained")
    for axis, metric, title in zip(
        axes, METRICS[:3], ("All 364 tables", "78 with age", "286 without age")
    ):
        for index, arm in enumerate(ARMS):
            values = [1e6 * means[rho, arm, metric] for rho in RHOS]
            axis.plot(RHOS, values, linestyle=("-", "--", "-.")[index],
                      marker=MARKERS[index], color=COLORS[index], label=LABELS[index])
        axis.set(xscale="log", xticks=RHOS, xticklabels=[f"{rho:g}" for rho in RHOS],
                 xlabel="Total privacy budget ρ", ylabel=None, title=title, ylim=(0, None))
        axis.xaxis.set_minor_locator(NullLocator())
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Mean absolute error per coordinate\n(per million records)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle(f"Adult · Adaptive AIM with age θ = {THETA}\n"
                 f"Each marker is the mean of {len(SEEDS)} matched seeds. Y scales vary by panel.")
    hashes = {}
    for extension in ("png", "pdf"):
        path = output / f"modified-three-way-error-theta{THETA}.{extension}"
        fig.savefig(path, dpi=300)
        hashes[path.name] = digest(path)
    plt.close(fig)
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    cases = read_results()
    summary, paired = summarize(cases)
    output = ROOT / "analysis"
    output.mkdir(exist_ok=True)
    save_csv(output / "run_metrics.csv", list(cases.values()))
    save_csv(output / "summary.csv", summary)
    save_csv(output / "paired_contrasts.csv", paired)
    figures = plot(summary, output)
    paths = [case_path(*key) for key in cases]
    save(output / "manifest.json", dict(
        theta=THETA, rhos=RHOS, seeds=SEEDS, dpi=300, matplotlib=matplotlib.__version__,
        figure_sha256=figures, analysis_sha256=digest(__file__),
        case_sha256={path.name: digest(path) for path in paths},
        plot="Means only. Each point is the arithmetic mean of five algorithm seeds.",
        intervals="Exploratory, unadjusted 95% paired Student t intervals.",
    ))
    print(f"Verified {len(cases)} cases and wrote five-seed means to {output}.")


if __name__ == "__main__":
    main()
