"""Regenerate policy-comparison SVG and PDF figures."""
import argparse
import re
from pathlib import Path

from experiment.evaluation import results
from experiment.studies import plotting

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402


DISPLAY = {
    "GenHlth": "general health",
    "MentHlth": "mental health days",
    "PhysHlth": "physical health days",
}


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", display(name).lower()).strip("-")


def display(name):
    return DISPLAY.get(name, name)


class Study:
    """The two aggregate tables used by every policy-comparison figure."""

    def __init__(self, path):
        self.result = results.load(path, "policy_comparison")
        tables = results.tables(self.result)
        workload = tables.metrics[tables.metrics["metric"] == "workload"]
        ranges = tables.metrics[tables.metrics["metric"] == "range"]
        self.workload = workload.groupby(
            ["rho", "relation", "measurement"], as_index=False)["value"].mean()
        self.ranges = ranges.groupby(
            ["rho", "relation", "measurement", "attribute", "band"],
            as_index=False,
        )["value"].mean()
        self.rhos = self.result["grid"]["rho"]
        self.seeds = self.result["grid"]["seeds"]
        self.ordered = list(self.result["encoding"])

    def range_mean(self, rho, relation, measurement, attribute, band):
        values = self.ranges.loc[
            (self.ranges["rho"] == rho)
            & (self.ranges["relation"] == relation)
            & (self.ranges["measurement"] == measurement)
            & (self.ranges["attribute"] == attribute)
            & (self.ranges["band"] == band),
            "value",
        ]
        return float(values.iloc[0]) if not values.empty else np.nan

    def ratio(self, rho, relation, attribute, band):
        standard = self.range_mean(rho, relation, "standard", attribute, band)
        policy = self.range_mean(rho, relation, "policy", attribute, band)
        return policy / standard if np.isfinite(standard) and standard else np.nan

    def bands(self, attribute):
        present = set(self.ranges.loc[
            self.ranges["attribute"] == attribute, "band"])
        return [band for band in results.RANGE_BANDS if band in present]


def workload_figure(study, out):
    fig, ax = plt.subplots(figsize=(8.2, 4.6), constrained_layout=True)
    sns.lineplot(
        data=study.workload,
        x="rho",
        y="value",
        hue="relation",
        style="measurement",
        palette=plotting.COLORS,
        markers=True,
        dashes={"standard": (3, 2), "policy": ""},
        linewidth=2,
        legend=False,
        ax=ax,
    )
    ax.set_xscale("log", base=4)
    ax.set_xticks(study.rhos, [str(rho) for rho in study.rhos])
    fig.suptitle("Three-way workload error across matched privacy budgets",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    ax.set_title(f"Mean over {len(study.seeds)} paired seeds; lower is better.",
                 loc="left", fontsize=9, fontweight="normal", color="#73716b")
    ax.set_xlabel("zCDP budget rho")
    ax.set_ylabel("mean normalized L1 error")
    plotting.arm_legend(ax, "upper right")
    plotting.save(fig, out / "workload-error.svg")


def range_figure(study, out, attribute):
    rho = max(study.rhos)
    bands = study.bands(attribute)
    data = study.ranges[
        (study.ranges["rho"] == rho)
        & (study.ranges["attribute"] == attribute)
    ].copy()
    data["width"] = data["band"].map({band: i for i, band in enumerate(bands)})
    fig, ax = plt.subplots(figsize=(8.2, 4.6), constrained_layout=True)
    sns.lineplot(
        data=data,
        x="width",
        y="value",
        hue="relation",
        style="measurement",
        palette=plotting.COLORS,
        markers=True,
        dashes={"standard": (3, 2), "policy": ""},
        linewidth=2,
        legend=False,
        ax=ax,
    )
    theta = study.result["thresholds"].get(attribute)
    fig.suptitle(f"Range error on {display(attribute)} by interval width",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    ax.set_title(
        f"rho={rho}; {len(study.seeds)} paired seeds; policy theta={theta}; lower is better.",
        loc="left", fontsize=9, fontweight="normal", color="#73716b")
    ax.set_xlabel("interval width in adjacent encoded values")
    ax.set_ylabel("mean absolute error in records")
    ax.set_xticks(range(len(bands)), bands)
    plotting.arm_legend(ax, "upper left")
    plotting.save(fig, out / f"range-{slug(attribute)}.svg")


def ratio_facets(study, out):
    rho = max(study.rhos)
    rows = len(study.ordered)
    fig, axes = plt.subplots(
        rows, 2, figsize=(9.2, 1.65 * rows + 1.1), sharex=True,
        constrained_layout=True, squeeze=False)
    for row, attribute in enumerate(study.ordered):
        bands = study.bands(attribute)
        for col, relation in enumerate(("bounded", "unbounded")):
            ax = axes[row, col]
            ratios = [study.ratio(rho, relation, attribute, band) for band in bands]
            x = np.arange(len(bands))
            sns.lineplot(x=x, y=ratios, color=plotting.COLORS[relation],
                         marker="o", linewidth=2, ax=ax)
            ax.axhline(1, color="#77756f", linestyle="--", linewidth=1)
            ax.set_ylim(0, max(2.0, np.nanmax(ratios) * 1.12))
            if col == 0:
                theta = study.result["thresholds"].get(attribute)
                ax.set_ylabel(f"{display(attribute)}\ntheta={theta}")
            if row == 0:
                ax.set_title(relation.capitalize())
            ax.set_xticks(x, bands if row == rows - 1 else [])
            if row == rows - 1:
                ax.set_xlabel("interval width")
            for index in (0, len(ratios) - 1):
                ax.annotate(f"{ratios[index]:.2f}", (x[index], ratios[index]),
                            xytext=(0, 6), textcoords="offset points",
                            ha="center", fontsize=8, color="#52514e")
    fig.suptitle(
        f"Range error ratio: policy / standard DP at rho={rho}\n"
        "Values below 1 favor the policy transform", x=0.01, ha="left",
        fontsize=13, fontweight="bold")
    plotting.save(fig, out / "range-ratio-by-attribute.svg")


def ratio_grid(study, out):
    rows = len(study.ordered)
    fig, axes = plt.subplots(
        rows, 2, figsize=(10.2, 2.05 * rows + 1.5), constrained_layout=True,
        squeeze=False)
    for row, attribute in enumerate(study.ordered):
        bands = study.bands(attribute)
        for col, relation in enumerate(("bounded", "unbounded")):
            ratio = [[study.ratio(rho, relation, attribute, band) for band in bands]
                     for rho in study.rhos]
            ax = axes[row, col]
            plotting.ratio_heatmap(
                ax, ratio, bands, [str(rho) for rho in study.rhos], 1.5,
                colorbar=(row == rows - 1 and col == 1))
            theta = study.result["thresholds"].get(attribute)
            ax.set_title(f"{display(attribute)} (theta={theta}) - {relation}", loc="left")
            ax.set_xlabel("interval width")
            if col == 0:
                ax.set_ylabel("rho")
    fig.suptitle(
        "Range-query error ratio across every budget and width\n"
        "Blue favors policy; red favors standard DP", x=0.01, ha="left",
        fontsize=13, fontweight="bold")
    plotting.save(fig, out / "range-ratio-grid.svg")


def main(path, out_dir):
    plotting.theme("blowfish-aim")
    study = Study(path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    workload_figure(study, out)
    for attribute in study.ordered:
        range_figure(study, out, attribute)
    ratio_facets(study, out)
    ratio_grid(study, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", nargs="?",
        default="experiment/studies/policy_comparison/adult/results/sweep.json")
    parser.add_argument(
        "--out-dir", default="experiment/studies/policy_comparison/adult/figures")
    arguments = parser.parse_args()
    main(arguments.path, arguments.out_dir)
