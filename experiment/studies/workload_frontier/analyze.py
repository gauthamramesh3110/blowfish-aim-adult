"""Analyze saved workload-frontier cases into tables and figures.

    python -B -m experiment.studies.workload_frontier.analyze

Outputs go to ``analysis/``: run_metrics.csv, summary.csv, paired.csv,
slopes.csv (H1), dominance.csv (H3), frontier.{png,svg}, and
objective_gap.{png,svg}. Incomplete cells of the grid are skipped.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path("experiment/studies/workload_frontier")
OUT = ROOT / "analysis"
ARMS = {"standard_dp": "Standard DP", "blowfish": "Blowfish (age θ=1)"}
COLORS = {"standard_dp": "#c2410c", "blowfish": "#1d4ed8"}
METRICS = ("objective", "range_error", "cell_error", "attribute_cell_error",
           "range_mae_records", "histogram_mae_records", "age_budget_share",
           "distinct_age_marginals", "rounds")


def load():
    rows = []
    for path in sorted((ROOT / "results" / "cases").glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        case, outcome = doc["case"], doc["outcome"]
        metrics = outcome["metrics"]
        rounds = outcome["rounds"]
        age = [r for r in rounds if "age" in r["clique"]]
        measured = sum(r["rho_measure"] for r in rounds)
        alpha = case["alpha"]
        rows.append(dict(
            **case,
            objective=alpha * metrics["range_error"] + (1 - alpha) * metrics["cell_error"],
            range_error=metrics["range_error"], cell_error=metrics["cell_error"],
            attribute_cell_error=metrics["attribute_cell_error"],
            range_mae_records=metrics["range_mae_records"],
            histogram_mae_records=metrics["histogram_mae_records"],
            age_budget_share=sum(r["rho_measure"] for r in age) / measured,
            distinct_age_marginals=len({tuple(r["clique"]) for r in age}),
            rounds=len(rounds), seconds=outcome["seconds"]))
    return pd.DataFrame(rows)


def interval(values):
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    if len(values) < 2:
        return mean, np.nan, np.nan
    half = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return mean, mean - half, mean + half


def paired(frame):
    wide = frame.pivot_table(index=["rho", "alpha", "seed"], columns="arm", values=list(METRICS))
    rows = []
    for (rho, alpha), group in wide.groupby(level=["rho", "alpha"]):
        for metric in METRICS:
            pair = group[metric].dropna()
            if pair.empty or not set(ARMS) <= set(pair.columns):
                continue
            difference = pair["blowfish"] - pair["standard_dp"]
            mean, low, high = interval(difference)
            rows.append(dict(rho=rho, alpha=alpha, metric=metric, n=len(difference),
                             standard_dp=pair["standard_dp"].mean(),
                             blowfish=pair["blowfish"].mean(),
                             ratio_of_means=pair["blowfish"].mean() / pair["standard_dp"].mean(),
                             difference=mean, ci_low=low, ci_high=high,
                             seeds_favoring_blowfish=int((difference < 0).sum())))
    return pd.DataFrame(rows)


def slopes(frame):
    """H1: per-seed least-squares slope of the objective gap over α."""
    wide = frame.pivot_table(index=["rho", "seed", "alpha"], columns="arm", values="objective")
    wide = wide.dropna()
    rows = []
    for rho, group in wide.groupby(level="rho"):
        seed_slopes = []
        for seed, seed_group in group.groupby(level="seed"):
            alphas = seed_group.index.get_level_values("alpha").to_numpy()
            if len(alphas) < 5:
                continue
            gap = (seed_group["blowfish"] - seed_group["standard_dp"]).to_numpy()
            seed_slopes.append(np.polyfit(alphas, gap, 1)[0])
        if not seed_slopes:
            continue
        mean, low, high = interval(seed_slopes)
        verdict = ("supported" if high < 0 else "falsified" if low > 0 else "inconclusive")
        rows.append(dict(rho=rho, seeds=len(seed_slopes), mean_slope=mean, ci_low=low,
                         ci_high=high, verdict=verdict, primary=bool(np.isclose(rho, 0.01))))
    return pd.DataFrame(rows)


def dominance(summary):
    rows = []
    for rho, group in summary.groupby("rho"):
        blowfish = group[group.arm == "blowfish"]
        for _, point in group[group.arm == "standard_dp"].iterrows():
            better = blowfish[(blowfish.range_error < point.range_error)
                              & (blowfish.cell_error < point.cell_error)]
            rows.append(dict(rho=rho, standard_dp_alpha=point.alpha,
                             standard_dp_range_error=point.range_error,
                             standard_dp_cell_error=point.cell_error,
                             dominated=not better.empty,
                             dominating_blowfish_alphas=" ".join(f"{a:g}" for a in better.alpha)))
    return pd.DataFrame(rows)


def figures(frame, summary, gaps):
    rhos = sorted(frame.rho.unique())
    fig, axes = plt.subplots(1, len(rhos), figsize=(5.2 * len(rhos), 4.6), squeeze=False)
    for ax, rho in zip(axes[0], rhos):
        for arm, label in ARMS.items():
            points = frame[(frame.rho == rho) & (frame.arm == arm)]
            ax.scatter(points.range_error * 100, points.cell_error * 100, s=10, alpha=0.25,
                       color=COLORS[arm], linewidths=0)
            means = summary[(summary.rho == rho) & (summary.arm == arm)].sort_values("alpha")
            ax.plot(means.range_error * 100, means.cell_error * 100, "-o", color=COLORS[arm],
                    label=label, markersize=5)
            for _, row in means.iterrows():
                ax.annotate(f"α={row.alpha:g}", (row.range_error * 100, row.cell_error * 100),
                            textcoords="offset points", xytext=(5, 4), fontsize=7,
                            color=COLORS[arm])
        ax.set_title(f"ρ = {rho:g}")
        ax.set_xlabel("Range workload error E_R (%)")
        ax.set_ylabel("Three-way cell error E_C (%)")
        ax.grid(alpha=0.3)
    axes[0][0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Each arm's frontier as the workload shifts from cells (α=0) to ranges (α=1)."
                 "\nLower left is better. Large markers are five-seed means.", fontsize=10)
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"frontier.{suffix}", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(rhos), figsize=(5.2 * len(rhos), 4), squeeze=False)
    for ax, rho in zip(axes[0], rhos):
        cell = gaps[(gaps.rho == rho) & (gaps.metric == "objective")].sort_values("alpha")
        ax.axhline(0, color="#6b7280", linewidth=0.8)
        ax.errorbar(cell.alpha, cell.difference * 100,
                    yerr=[(cell.difference - cell.ci_low) * 100,
                          (cell.ci_high - cell.difference) * 100],
                    fmt="-o", color=COLORS["blowfish"], capsize=3)
        ax.set_title(f"ρ = {rho:g}")
        ax.set_xlabel("Range weight α")
        ax.set_ylabel("Blowfish − standard DP in E_α (points)")
        ax.grid(alpha=0.3)
    fig.suptitle("Paired gap in each run's own objective; below zero favours Blowfish."
                 "\nBars are unadjusted 95% t intervals over five seeds.", fontsize=10)
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"objective_gap.{suffix}", dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frame = load()
    frame.to_csv(OUT / "run_metrics.csv", index=False)
    summary = frame.groupby(["rho", "alpha", "arm"], as_index=False)[list(METRICS)].mean()
    summary["seeds"] = frame.groupby(["rho", "alpha", "arm"]).size().to_numpy()
    summary.to_csv(OUT / "summary.csv", index=False)
    gaps = paired(frame)
    gaps.to_csv(OUT / "paired.csv", index=False)
    h1 = slopes(frame)
    h1.to_csv(OUT / "slopes.csv", index=False)
    h3 = dominance(summary)
    h3.to_csv(OUT / "dominance.csv", index=False)
    figures(frame, summary, gaps)
    print(f"{len(frame)} fitted cases")
    print(h1.to_string(index=False))
    print(h3.groupby("rho").dominated.agg(["sum", "count"]).to_string())


if __name__ == "__main__":
    main()
