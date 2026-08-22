"""Shared, deliberately small Matplotlib/Seaborn presentation helpers."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402


COLORS = {"bounded": "#2a78d6", "unbounded": "#eb6834"}


def theme(hashsalt):
    sns.set_theme(
        context="notebook",
        style="whitegrid",
        font="DejaVu Sans",
        rc={
            "figure.facecolor": "white",
            "axes.facecolor": "#fcfcfb",
            "axes.edgecolor": "#b8b7b0",
            "axes.labelcolor": "#52514e",
            "axes.titleweight": "bold",
            "grid.color": "#deddd6",
            "grid.linewidth": 0.7,
            "legend.frameon": False,
            "svg.hashsalt": hashsalt,
            "xtick.color": "#52514e",
            "ytick.color": "#52514e",
        },
    )


def save(fig, path):
    path = Path(path)
    fig.savefig(path, format="svg", bbox_inches="tight", metadata={"Date": None})
    fig.savefig(path.with_suffix(".pdf"), format="pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("wrote", path)


def ratio_heatmap(ax, ratio, xlabels, ylabels, limit, colorbar=False, cbar_ax=None):
    """Plot policy/standard ratios on a centered log2 color scale."""
    ratio = np.asarray(ratio, dtype=float)
    logged = np.log2(ratio)
    labels = np.vectorize(lambda value: f"{value:.2f}")(ratio)
    sns.heatmap(
        logged,
        ax=ax,
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
        annot=labels,
        fmt="",
        xticklabels=xlabels,
        yticklabels=ylabels,
        cbar=colorbar,
        cbar_ax=cbar_ax,
        cbar_kws={"label": "log2(policy / standard DP)"} if colorbar else None,
    )
    for text, value in zip(ax.texts, logged.ravel()):
        text.set_color("white" if abs(value) > limit / 2 else "#222222")
    return logged
