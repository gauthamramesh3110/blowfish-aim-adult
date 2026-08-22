"""Shared, deliberately small Matplotlib/Seaborn presentation helpers."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402


COLORS = {"bounded": "#2a78d6", "unbounded": "#eb6834"}
STYLES = {
    "standard": {"linestyle": (0, (3, 2)), "marker": "x"},
    "policy": {"linestyle": "-", "marker": "o"},
}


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


def _handle(color, measurement, label):
    return Line2D(
        [0], [0], color=color, linewidth=2.2, markersize=6,
        markeredgewidth=1.4, label=label, **STYLES[measurement])


def arm_legend(ax, loc):
    """Show each color/style combination as the arm it represents."""
    handles = [
        _handle(COLORS[relation], measurement,
                f"{relation} {'standard DP' if measurement == 'standard' else 'policy'}")
        for relation in ("bounded", "unbounded")
        for measurement in ("standard", "policy")
    ]
    ax.legend(
        handles=handles, title="experiment arm", ncol=2, loc=loc,
        handlelength=3.0, columnspacing=1.4, fontsize=9, title_fontsize=9,
        frameon=True, facecolor="white", framealpha=0.9, edgecolor="none",
    )


def measurement_legend(ax, relation, loc):
    """Show the two measurement styles for one relation."""
    handles = [
        _handle(COLORS[relation], "policy", "policy measurement"),
        _handle("#66645f", "standard", "standard DP"),
    ]
    ax.legend(
        handles=handles, title=relation, loc=loc, handlelength=3.0,
        fontsize=9, title_fontsize=9, frameon=True, facecolor="white",
        framealpha=0.9, edgecolor="none",
    )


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
