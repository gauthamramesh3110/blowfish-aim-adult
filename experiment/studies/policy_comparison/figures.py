"""Regenerate policy-comparison SVG and PDF figures with Matplotlib."""
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
import numpy as np  # noqa: E402

from experiment.evaluation import results


BANDS = ["1-2", "3-5", "6-10", "11-20", ">20"]
DISPLAY = {
    "GenHlth": "general health",
    "MentHlth": "mental health days",
    "PhysHlth": "physical health days",
}
ARMS = [
    ("bounded", "standard", "bounded standard DP", "#2a78d6", "--"),
    ("bounded", "policy", "bounded policy", "#2a78d6", "-"),
    ("unbounded", "standard", "unbounded standard DP", "#eb6834", "--"),
    ("unbounded", "policy", "unbounded policy", "#eb6834", "-"),
]


def style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#fcfcfb",
        "axes.edgecolor": "#b8b7b0",
        "axes.labelcolor": "#52514e",
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "grid.color": "#deddd6",
        "grid.linewidth": 0.7,
        "legend.frameon": False,
        "svg.hashsalt": "blowfish-aim",
        "xtick.color": "#52514e",
        "ytick.color": "#52514e",
    })


def slug(name):
    label = DISPLAY.get(name, name)
    return re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")


def display(name):
    return DISPLAY.get(name, name)


class Study:
    def __init__(self, path):
        self.result = results.load(path, "policy_comparison")
        self.runs = self.result["runs"]
        self.rhos = self.result["grid"]["rho"]
        self.seeds = self.result["grid"]["seeds"]
        self.ordered = list(self.result["encoding"])

    def mean(self, rho, relation, measurement, path):
        values = []
        for run in self.runs:
            if (run["rho"], run["relation"], run["measurement"]) != (
                    rho, relation, measurement):
                continue
            value = results.value(run, path)
            if value is not None:
                values.append(value)
        return float(np.mean(values)) if values else np.nan

    def ratio(self, rho, relation, attribute, band):
        standard = self.mean(
            rho, relation, "standard", ["range_error", attribute, band])
        policy = self.mean(
            rho, relation, "policy", ["range_error", attribute, band])
        return policy / standard if np.isfinite(standard) and standard else np.nan


def finish(fig, path):
    fig.savefig(path, format="svg", bbox_inches="tight", metadata={"Date": None})
    fig.savefig(path.with_suffix(".pdf"), format="pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("wrote", path)


def workload_figure(study, out):
    fig, ax = plt.subplots(figsize=(8.2, 4.6), constrained_layout=True)
    x = np.arange(len(study.rhos))
    for relation, measurement, label, color, line in ARMS:
        values = [study.mean(rho, relation, measurement, ["workload_error"])
                  for rho in study.rhos]
        ax.plot(x, values, color=color, linestyle=line, marker="o",
                linewidth=2, markersize=5, label=label)
    fig.suptitle("Three-way workload error across matched privacy budgets",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    ax.set_title(f"Mean over {len(study.seeds)} paired seeds; lower is better.",
                 loc="left", fontsize=9, fontweight="normal", color="#73716b")
    ax.set_xlabel("zCDP budget rho")
    ax.set_ylabel("mean normalized L1 error")
    ax.set_xticks(x, [str(rho) for rho in study.rhos])
    ax.grid(axis="y")
    ax.legend(ncol=2, loc="upper right")
    finish(fig, out / "workload-error.svg")


def range_figure(study, out, attribute):
    rho = max(study.rhos)
    available = [band for band in BANDS
                 if any(band in run["range_error"].get(attribute, {})
                        for run in study.runs)]
    fig, ax = plt.subplots(figsize=(8.2, 4.6), constrained_layout=True)
    x = np.arange(len(available))
    for relation, measurement, label, color, line in ARMS:
        values = [study.mean(
            rho, relation, measurement, ["range_error", attribute, band])
            for band in available]
        ax.plot(x, values, color=color, linestyle=line, marker="o",
                linewidth=2, markersize=5, label=label)
    theta = study.result["thresholds"].get(attribute)
    fig.suptitle(f"Range error on {display(attribute)} by interval width",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    ax.set_title(
        f"rho={rho}; {len(study.seeds)} paired seeds; policy theta={theta}; lower is better.",
        loc="left", fontsize=9, fontweight="normal", color="#73716b")
    ax.set_xlabel("interval width in adjacent encoded values")
    ax.set_ylabel("mean absolute error in records")
    ax.set_xticks(x, available)
    ax.grid(axis="y")
    ax.legend(ncol=2, loc="upper left")
    finish(fig, out / f"range-{slug(attribute)}.svg")


def ratio_facets(study, out):
    rho = max(study.rhos)
    rows = len(study.ordered)
    fig, axes = plt.subplots(
        rows, 2, figsize=(9.2, 1.65 * rows + 1.1), sharex=True,
        constrained_layout=True, squeeze=False)
    for row, attribute in enumerate(study.ordered):
        available = [band for band in BANDS
                     if any(band in run["range_error"].get(attribute, {})
                            for run in study.runs)]
        for col, (relation, color) in enumerate(
                (("bounded", "#2a78d6"), ("unbounded", "#eb6834"))):
            ax = axes[row, col]
            ratios = [study.ratio(rho, relation, attribute, band)
                      for band in available]
            x = np.arange(len(available))
            ax.plot(x, ratios, color=color, marker="o", linewidth=2, markersize=4)
            ax.axhline(1, color="#77756f", linestyle="--", linewidth=1)
            ax.grid(axis="y")
            ax.set_ylim(0, max(2.0, np.nanmax(ratios) * 1.12))
            if col == 0:
                theta = study.result["thresholds"].get(attribute)
                ax.set_ylabel(f"{display(attribute)}\ntheta={theta}")
            if row == 0:
                ax.set_title(relation.capitalize())
            if row == rows - 1:
                ax.set_xticks(x, available)
                ax.set_xlabel("interval width")
            else:
                ax.set_xticks(x)
            for index in (0, len(ratios) - 1):
                ax.annotate(f"{ratios[index]:.2f}", (x[index], ratios[index]),
                            xytext=(0, 6), textcoords="offset points",
                            ha="center", fontsize=8, color="#52514e")
    fig.suptitle(
        f"Range error ratio: policy / standard DP at rho={rho}\n"
        "Values below 1 favor the policy transform", x=0.01, ha="left",
        fontsize=13, fontweight="bold")
    finish(fig, out / "range-ratio-by-attribute.svg")


def ratio_grid(study, out):
    rows = len(study.ordered)
    fig, axes = plt.subplots(
        rows, 2, figsize=(10.2, 2.05 * rows + 1.5), constrained_layout=True,
        squeeze=False)
    images = []
    for row, attribute in enumerate(study.ordered):
        available = [band for band in BANDS
                     if any(band in run["range_error"].get(attribute, {})
                            for run in study.runs)]
        for col, relation in enumerate(("bounded", "unbounded")):
            ax = axes[row, col]
            ratio = np.array([
                [study.ratio(rho, relation, attribute, band) for band in available]
                for rho in study.rhos])
            logged = np.log2(ratio)
            image = ax.imshow(
                logged, cmap="RdBu_r",
                norm=TwoSlopeNorm(vmin=-1.5, vcenter=0, vmax=1.5), aspect="auto")
            images.append(image)
            for i in range(ratio.shape[0]):
                for j in range(ratio.shape[1]):
                    value = ratio[i, j]
                    color = "white" if abs(logged[i, j]) > 0.75 else "#222222"
                    ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                            fontsize=7.5, color=color)
            theta = study.result["thresholds"].get(attribute)
            ax.set_title(f"{display(attribute)} (theta={theta}) - {relation}", loc="left")
            ax.set_xticks(range(len(available)), available)
            ax.set_yticks(range(len(study.rhos)), [str(rho) for rho in study.rhos])
            ax.set_xlabel("interval width")
            if col == 0:
                ax.set_ylabel("rho")
    colorbar = fig.colorbar(images[0], ax=axes, shrink=0.45, pad=0.02)
    colorbar.set_label("log2(policy / standard DP)")
    fig.suptitle(
        "Range-query error ratio across every budget and width\n"
        "Blue favors policy; red favors standard DP", x=0.01, ha="left",
        fontsize=13, fontweight="bold")
    finish(fig, out / "range-ratio-grid.svg")


def main(path, out_dir):
    style()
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
