"""Regenerate threshold-radius SVG and PDF figures with Matplotlib."""
import argparse
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
import numpy as np  # noqa: E402

from experiment.evaluation import results


BANDS = ["1-2", "3-5", "6-10", "11-20", ">20"]
COLORS = {"bounded": "#2a78d6", "unbounded": "#eb6834"}


def style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#fcfcfb",
        "axes.edgecolor": "#b8b7b0",
        "axes.labelcolor": "#52514e",
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "grid.color": "#deddd6",
        "grid.linewidth": 0.7,
        "legend.frameon": False,
        "svg.hashsalt": "blowfish-aim-theta",
        "xtick.color": "#52514e",
        "ytick.color": "#52514e",
    })


def summary(result, relation):
    attribute = result["sweep"]["attribute"]
    rows = [run for run in result["runs"] if run["relation"] == relation]
    standard_rows = [run for run in rows if run["measurement"] == "standard"]
    bands = [band for band in BANDS
             if all(band in run["range_error"][attribute] for run in rows)]
    standard = {
        band: statistics.fmean(
            run["range_error"][attribute][band] for run in standard_rows)
        for band in bands
    }
    policy = {
        theta: {
            band: statistics.fmean(
                run["range_error"][attribute][band] for run in rows
                if run["measurement"] == "policy" and run["theta"] == theta)
            for band in bands
        }
        for theta in result["sweep"]["values"]
    }
    return bands, standard, policy


def finish(fig, path):
    fig.savefig(path, format="svg", bbox_inches="tight", metadata={"Date": None})
    fig.savefig(path.with_suffix(".pdf"), format="pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("wrote", path)


def error_curves(result, relations, out):
    thetas = result["sweep"]["values"]
    summaries = {relation: summary(result, relation) for relation in relations}
    bands = summaries[relations[0]][0]
    fig, axes = plt.subplots(
        len(relations), len(bands), figsize=(3.15 * len(bands), 3.0 * len(relations)),
        constrained_layout=True, squeeze=False)
    for row, relation in enumerate(relations):
        _, standard, policy = summaries[relation]
        for col, band in enumerate(bands):
            ax = axes[row, col]
            values = [policy[theta][band] for theta in thetas]
            ax.plot(thetas, values, color=COLORS[relation], marker="o", linewidth=2)
            ax.axhline(standard[band], color="#66645f", linestyle="--", linewidth=1.4,
                       label="standard DP")
            ax.set_xscale("log", base=2)
            ax.set_xticks(thetas, [str(theta) for theta in thetas])
            ax.grid(axis="y")
            ax.set_title(f"width {band}")
            if col == 0:
                ax.set_ylabel(f"{relation}\nmean absolute error")
            if row == len(relations) - 1:
                ax.set_xlabel("age threshold theta")
            if row == 0 and col == len(bands) - 1:
                ax.legend(loc="upper right")
    fig.suptitle(
        f"Age range error across threshold radii at rho={result['grid']['rho'][0]}\n"
        f"Mean over {len(result['grid']['seeds'])} paired seeds; lower is better",
        x=0.01, ha="left", fontsize=13, fontweight="bold")
    finish(fig, out / "range-error-by-theta.svg")


def ratio_grid(result, relations, out):
    thetas = result["sweep"]["values"]
    summaries = {relation: summary(result, relation) for relation in relations}
    bands = summaries[relations[0]][0]
    fig, axes = plt.subplots(
        1, len(relations), figsize=(5.2 * len(relations), 5.5),
        constrained_layout=True, squeeze=False)
    images = []
    current = result["thresholds"][result["sweep"]["attribute"]]
    for col, relation in enumerate(relations):
        _, standard, policy = summaries[relation]
        ratio = np.array([
            [policy[theta][band] / standard[band] for band in bands]
            for theta in thetas])
        logged = np.log2(ratio)
        ax = axes[0, col]
        image = ax.imshow(
            logged, cmap="RdBu_r",
            norm=TwoSlopeNorm(vmin=-1.7, vcenter=0, vmax=1.7), aspect="auto")
        images.append(image)
        for i in range(ratio.shape[0]):
            for j in range(ratio.shape[1]):
                color = "white" if abs(logged[i, j]) > 0.8 else "#222222"
                ax.text(j, i, f"{ratio[i, j]:.2f}", ha="center", va="center",
                        fontsize=9, color=color)
        current_row = thetas.index(current)
        ax.add_patch(plt.Rectangle(
            (-0.5, current_row - 0.5), len(bands), 1,
            fill=False, edgecolor="#111111", linewidth=2))
        ax.set_title(relation.capitalize())
        ax.set_xticks(range(len(bands)), bands)
        ax.set_yticks(range(len(thetas)),
                      [f"{theta}{' current' if theta == current else ''}"
                       for theta in thetas])
        ax.set_xlabel("interval width")
        if col == 0:
            ax.set_ylabel("age threshold theta")
    colorbar = fig.colorbar(images[0], ax=axes, shrink=0.7, pad=0.03)
    colorbar.set_label("log2(policy / standard DP)")
    fig.suptitle(
        "Age range error ratio across threshold radii\n"
        "Blue favors policy; red favors standard DP; outlined row is the declared policy",
        x=0.01, ha="left", fontsize=13, fontweight="bold")
    finish(fig, out / "range-ratio-grid.svg")


def main(path, relation, out_dir):
    style()
    result = results.load(path, "theta_sweep")
    relations = result["grid"]["relations"] if relation == "all" else [relation]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    error_curves(result, relations, out)
    ratio_grid(result, relations, out)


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
