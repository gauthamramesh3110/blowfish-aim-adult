"""Regenerate threshold-radius SVG and PDF figures."""
import argparse
from pathlib import Path

from experiment.evaluation import results
from experiment.studies import plotting

import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402


def summary(result, tables, relation):
    attribute = result["sweep"]["attribute"]
    rows = tables.metrics[
        (tables.metrics["metric"] == "range")
        & (tables.metrics["attribute"] == attribute)
        & (tables.metrics["relation"] == relation)
    ]
    bands = [band for band in results.RANGE_BANDS if band in set(rows["band"])]
    standard = rows[rows["measurement"] == "standard"].groupby("band")["value"].mean()
    policy = rows[rows["measurement"] == "policy"].pivot_table(
        index="theta", columns="band", values="value", aggfunc="mean")
    return bands, standard, policy


def error_curves(result, tables, relations, out):
    thetas = result["sweep"]["values"]
    summaries = {relation: summary(result, tables, relation) for relation in relations}
    bands = summaries[relations[0]][0]
    attribute = result["sweep"]["attribute"]
    fig, axes = plt.subplots(
        len(relations), len(bands), figsize=(3.15 * len(bands), 3.0 * len(relations)),
        constrained_layout=True, squeeze=False)
    for row, relation in enumerate(relations):
        _, standard, policy = summaries[relation]
        for col, band in enumerate(bands):
            ax = axes[row, col]
            sns.lineplot(x=thetas, y=policy.loc[thetas, band],
                         color=plotting.COLORS[relation], marker="o",
                         linewidth=2, ax=ax)
            ax.axhline(standard[band], color="#66645f",
                       linestyle=(0, (3, 2)), linewidth=1.4,
                       label="standard DP")
            ax.set_xscale("log", base=2)
            ax.set_xticks(thetas, [str(theta) for theta in thetas])
            ax.set_title(f"width {band}")
            if col == 0:
                ax.set_ylabel(f"{relation}\nmean absolute error")
            if row == len(relations) - 1:
                ax.set_xlabel(f"{attribute} threshold theta")
            if col == len(bands) - 1:
                plotting.measurement_legend(ax, relation, "upper right")
    fig.suptitle(
        f"{attribute.capitalize()} range error across threshold radii at "
        f"rho={result['grid']['rho'][0]}\n"
        f"Mean over {len(result['grid']['seeds'])} paired seeds; lower is better",
        x=0.01, ha="left", fontsize=13, fontweight="bold")
    plotting.save(fig, out / "range-error-by-theta.svg")


def ratio_grid(result, tables, relations, out):
    thetas = result["sweep"]["values"]
    summaries = {relation: summary(result, tables, relation) for relation in relations}
    bands = summaries[relations[0]][0]
    attribute = result["sweep"]["attribute"]
    current = result["thresholds"][attribute]
    fig, axes = plt.subplots(
        1, len(relations), figsize=(5.2 * len(relations), 5.5),
        constrained_layout=True, squeeze=False)
    for col, relation in enumerate(relations):
        _, standard, policy = summaries[relation]
        ratio = policy.loc[thetas, bands].div(standard[bands], axis="columns")
        ax = axes[0, col]
        labels = [f"{theta}{' current' if theta == current else ''}" for theta in thetas]
        plotting.ratio_heatmap(
            ax, ratio, bands, labels, 1.7, colorbar=(col == len(relations) - 1))
        current_row = thetas.index(current)
        ax.add_patch(plt.Rectangle(
            (0, current_row), len(bands), 1,
            fill=False, edgecolor="#111111", linewidth=2))
        ax.set_title(relation.capitalize())
        ax.set_xlabel("interval width")
        if col == 0:
            ax.set_ylabel(f"{attribute} threshold theta")
    fig.suptitle(
        f"{attribute.capitalize()} range error ratio across threshold radii\n"
        "Blue favors policy; red favors standard DP; outlined row is the declared policy",
        x=0.01, ha="left", fontsize=13, fontweight="bold")
    plotting.save(fig, out / "range-ratio-grid.svg")


def main(path, relation, out_dir):
    plotting.theme("blowfish-aim-theta")
    result = results.load(path, "theta_sweep")
    tables = results.tables(result)
    relations = result["grid"]["relations"] if relation == "all" else [relation]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    error_curves(result, tables, relations, out)
    ratio_grid(result, tables, relations, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", nargs="?",
        default="experiment/studies/theta_sweep/adult/age/results/sweep.json")
    parser.add_argument(
        "--relation", choices=("all", "bounded", "unbounded"), default="all")
    parser.add_argument(
        "--out", default="experiment/studies/theta_sweep/adult/age/figures")
    arguments = parser.parse_args()
    main(arguments.path, arguments.relation, arguments.out)
