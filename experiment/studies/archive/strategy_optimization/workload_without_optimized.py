"""Recreate the confirmation workload figure with optimized arms omitted.

Run from blowfish-aim-adult:
    ./.venv/Scripts/python.exe -m experiment.studies.archive.strategy_optimization.workload_without_optimized
Original results, figures, and analysis code are read only.
"""
import sys
sys.dont_write_bytecode = True
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

from experiment.studies.archive.strategy_optimization.analyze import COLORS, LABELS, MARKERS, interval

ROOT = Path(__file__).resolve().parents[3]
ANALYSIS = ROOT / "experiment/studies/archive/strategy_optimization/analysis"
NAME = "confirmation-bounded-workload-no-optimized"
KEEP = ("standard3", "policy", "graph3")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = ANALYSIS / "run_metrics.csv"
    summary_source = ANALYSIS / "summary.csv"
    original = ANALYSIS / "figures/confirmation-bounded-workload.png"
    originals = [original.with_suffix("." + ext) for ext in ("png", "svg", "pdf")]
    before = {str(path): digest(path) for path in originals}
    all_rows = pd.read_csv(source)
    reference = all_rows[(all_rows.phase == "confirmation") & (all_rows.relation == "bounded")]
    selected = reference[reference.arm.isin(KEEP)].copy()
    assert set(reference.arm) == set(KEEP) | {"optimized3"}
    assert len(selected) == 90
    assert not selected.duplicated(["dataset", "rho", "arm", "seed"]).any()
    assert set(selected.seed) == {10, 11, 12, 13, 14}
    assert set(selected.dataset) == {"adult", "diabetes"}
    assert set(selected.rho) == {0.0025, 0.01, 0.04}
    assert selected.groupby(["dataset", "rho", "arm"]).size().eq(5).all()
    saved_summary = pd.read_csv(summary_source)
    statistics = []
    for (dataset, budget, arm), group in selected.groupby(["dataset", "rho", "arm"]):
        mean, lo, hi = interval(group.workload_error)
        saved = saved_summary[(saved_summary.dataset == dataset)
            & (saved_summary.phase == "confirmation") & (saved_summary.relation == "bounded")
            & (saved_summary.rho == budget) & (saved_summary.arm == arm)]
        assert len(saved) == 1
        np.testing.assert_allclose([mean, lo, hi],
            saved[["mean_l1", "ci95_low", "ci95_high"]].iloc[0].to_numpy(dtype=float),
            rtol=1e-12, atol=1e-14)
        statistics.append(dict(dataset=dataset, rho=budget, arm=arm, n=len(group),
                               mean_l1=mean, ci95_low=lo, ci95_high=hi))

    outputs = [ANALYSIS / "figures" / (NAME + "." + ext) for ext in ("png", "svg", "pdf")]
    data_output = ANALYSIS / (NAME + "-data.csv")
    summary_output = ANALYSIS / (NAME + "-summary.csv")
    manifest_output = ANALYSIS / (NAME + "-manifest.json")
    for path in outputs + [data_output, summary_output, manifest_output]:
        if path.exists():
            raise FileExistsError("Refusing to overwrite " + str(path))

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})

    def draw(frame):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), squeeze=False, layout="constrained")
        for ax, dataset in zip(axes[0], ("adult", "diabetes")):
            subset = frame[frame.dataset == dataset]
            for arm in COLORS:
                arm_rows = subset[subset.arm == arm]
                if arm_rows.empty:
                    continue
                budgets = sorted(arm_rows.rho.unique())
                means, los, his = [], [], []
                for budget in budgets:
                    values = arm_rows[arm_rows.rho == budget].workload_error
                    mean, lo, hi = interval(values)
                    means.append(mean); los.append(lo); his.append(hi)
                    ax.scatter(np.repeat(budget, len(values)), values,
                        color=COLORS[arm], marker=MARKERS[arm], s=12, alpha=.4)
                ax.plot(budgets, means, color=COLORS[arm], marker=MARKERS[arm],
                    linestyle="--" if arm in ("standard", "graph2", "graph3") else "-",
                    label=LABELS[arm])
                ax.fill_between(budgets, los, his, color=COLORS[arm], alpha=.10)
            ax.set(xscale="log", xlabel="zCDP budget rho",
                ylabel="Mean three-way normalized L1",
                title=f"{dataset.title()} / bounded / confirmation\nn=5 seeds per arm/budget")
            visible = sorted(frame.rho.unique())
            ax.set_xticks(visible, [f"{value:g}" for value in visible])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.grid(alpha=.2)
            ax.legend(fontsize=6.5, ncol=1)
        return fig, axes[0]

    # Recover the original autoscaled limits before omitting any series.
    reference_fig, reference_axes = draw(reference)
    reference_fig.canvas.draw()
    limits = [(ax.get_xlim(), ax.get_ylim(), ax.get_yticks()) for ax in reference_axes]
    plt.close(reference_fig)
    fig, axes = draw(selected)
    for ax, (xlim, ylim, ticks) in zip(axes, limits):
        ax.set_yticks(ticks)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        assert set(ax.get_legend_handles_labels()[1]) == {LABELS[arm] for arm in KEEP}
    for path in outputs:
        fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    selected.to_csv(data_output, index=False)
    pd.DataFrame(statistics).to_csv(summary_output, index=False)
    assert before == {str(path): digest(path) for path in originals}
    from PIL import Image
    with Image.open(outputs[0]) as raster:
        assert raster.size == (3600, 1440)
        raster_info = dict(size_pixels=list(raster.size), dpi=list(raster.info.get("dpi", ())))
    manifest = {
        "caption": "Adult and Diabetes, bounded confirmation. All three-way tables have equal weight. "
            "Dots are individual algorithm seeds; lines are means; bands are descriptive 95% Student t "
            "intervals across five seeds (10-14). The budget axis is logarithmic. "
            "Optimized3 is omitted by request; all retained observations and original axis limits are preserved.",
        "source_figure": str(original.relative_to(ROOT)),
        "source_data": str(source.relative_to(ROOT)),
        "source_sha256": digest(source),
        "summary_sha256": digest(summary_source),
        "script_sha256": digest(Path(__file__)),
        "included_arms": list(KEEP), "excluded_arms": ["optimized3"],
        "phase": "confirmation", "relation": "bounded",
        "age_only_policy": False,
        "scope_note": "Existing multi-attribute policies; this is a replot, not a new age-only experiment.",
        "unchanged_original_sha256": before,
        "observations": len(selected), "summary_rows_verified": len(statistics),
        "axes": [{"dataset": d, "xlim": list(lim[0]), "ylim": list(lim[1])}
                 for d, lim in zip(("adult", "diabetes"), limits)],
        "raster": raster_info,
        "versions": {"matplotlib": matplotlib.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "outputs": {str(path.relative_to(ROOT)): digest(path) for path in outputs + [data_output, summary_output]},
        "alt_text": "Two panels compare three-way marginal L1 error across three privacy budgets. "
            "Adult errors decline with budget; graph Blowfish stays close to matched DP. "
            "Diabetes graph Blowfish and matched DP are also close; original two-way Blowfish has higher error."
    }
    manifest_output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"files": [str(p) for p in outputs], "verified_seed_rows": len(selected),
                      "verified_summary_rows": len(statistics), "originals_unchanged": True}))


if __name__ == "__main__":
    main()
