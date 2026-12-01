"""Analyze saved rectangle-frontier cases into tables and figures.

    python -B -m experiment.studies.rectangle_frontier.analyze

Outputs go to ``analysis/``. Incomplete parts of the grid are skipped.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path("experiment/studies/rectangle_frontier")
OUT = ROOT / "analysis"
ARMS = {"standard_dp": "Standard DP", "blowfish": "Blowfish"}
COLORS = {"standard_dp": "#c2410c", "blowfish": "#1d4ed8"}
AREAS = ("1", "2-4", "5-16", "17-64", "65-256", ">256")


def load():
    rows, areas, tables = [], [], []
    for path in sorted((ROOT / "results" / "cases").glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        case, outcome = doc["case"], doc["outcome"]
        m, rounds = outcome["metrics"], outcome["rounds"]
        ordered = set(doc["metadata"]["thresholds"])
        touched = [r for r in rounds if ordered & set(r["clique"])]
        alpha = case["alpha"]
        row = dict(**case,
                   objective=alpha * m["range_error"] + (1 - alpha) * m["cell_error"],
                   range_error=m["range_error"], cell_error=m["cell_error"],
                   range_table_cell_error=m["range_table_cell_error"],
                   rectangle_mae_records=m["rectangle_mae_records"],
                   ordered_budget_share=(sum(r["rho_measure"] for r in touched)
                                         / sum(r["rho_measure"] for r in rounds)),
                   rounds=len(rounds), seconds=outcome["seconds"])
        for attr, values in m["one_way_range"].items():
            row[f"range_1d_{attr}"] = values["mae_records"]
        rows.append(row)
        areas += [dict(**case, area=k, mae=v) for k, v in m["rectangle_mae_by_area"].items()]
        tables += [dict(**case, table=" × ".join(t["clique"]), range_l1=t["range_l1"])
                   for t in m["tables"]]
    return pd.DataFrame(rows), pd.DataFrame(areas), pd.DataFrame(tables)


def interval(values):
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    if len(values) < 2:
        return mean, np.nan, np.nan
    half = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return mean, mean - half, mean + half


def paired(frame, keys, metric):
    wide = frame.pivot_table(index=[*keys, "seed"], columns="arm", values=metric).dropna()
    rows = []
    if not set(ARMS) <= set(wide.columns):
        return pd.DataFrame(rows)
    for key, group in wide.groupby(level=list(keys)):
        difference = group["blowfish"] - group["standard_dp"]
        mean, low, high = interval(difference)
        rows.append(dict(zip(keys, key if isinstance(key, tuple) else (key,)), metric=metric,
                         n=len(group), standard_dp=group["standard_dp"].mean(),
                         blowfish=group["blowfish"].mean(),
                         ratio_of_means=group["blowfish"].mean() / group["standard_dp"].mean(),
                         difference=mean, ci_low=low, ci_high=high,
                         seeds_favoring_blowfish=int((difference < 0).sum())))
    return pd.DataFrame(rows)


def verdict(row):
    return ("supported" if row.ci_high < 0 else "falsified" if row.ci_low > 0
            else "inconclusive")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frame, areas, tables = load()
    frame.to_csv(OUT / "run_metrics.csv", index=False)
    metrics = [c for c in frame.columns if c not in ("rho", "seed", "alpha", "arm", "seconds")]
    summary = frame.groupby(["rho", "alpha", "arm"], as_index=False)[metrics].mean()
    summary["seeds"] = frame.groupby(["rho", "alpha", "arm"]).size().to_numpy()
    summary.to_csv(OUT / "summary.csv", index=False)
    gaps = pd.concat([paired(frame, ("rho", "alpha"), m) for m in metrics], ignore_index=True)
    gaps.to_csv(OUT / "paired.csv", index=False)

    h1 = gaps[(gaps.metric == "range_error") & (gaps.alpha == 1.0)].copy()
    h1["verdict"] = h1.apply(verdict, axis=1)
    h1["primary"] = np.isclose(h1.rho, 0.01)
    h1.to_csv(OUT / "h1_range_error.csv", index=False)

    h2 = paired(areas, ("rho", "alpha", "area"), "mae")
    if not h2.empty:
        h2["area"] = pd.Categorical(h2.area, AREAS, ordered=True)
        h2 = h2.sort_values(["rho", "alpha", "area"])
    h2.to_csv(OUT / "h2_area.csv", index=False)

    h3 = gaps[(gaps.metric == "cell_error") & (gaps.alpha == 0.0)].copy()
    h3["within_5_percent"] = h3.ratio_of_means.between(0.95, 1.05)
    h3.to_csv(OUT / "h3_cell_error.csv", index=False)

    steering, dominance = [], []
    for rho, group in summary.groupby("rho"):
        means = group.set_index(["arm", "alpha"])
        steers = {arm: bool(means.loc[(arm, 1.0), "range_error"] < means.loc[(arm, 0.0), "range_error"])
                  for arm in ARMS if (arm, 1.0) in means.index and (arm, 0.0) in means.index}
        steering.append(dict(rho=rho, **{f"{arm}_steers": v for arm, v in steers.items()}))
        if len(steers) == 2 and all(steers.values()):
            blowfish = group[group.arm == "blowfish"]
            for _, point in group[group.arm == "standard_dp"].iterrows():
                better = blowfish[(blowfish.range_error < point.range_error)
                                  & (blowfish.cell_error < point.cell_error)]
                dominance.append(dict(rho=rho, standard_dp_alpha=point.alpha,
                                      dominated=not better.empty,
                                      by_blowfish_alphas=" ".join(f"{a:g}" for a in better.alpha)))
    pd.DataFrame(steering).to_csv(OUT / "h4_steering.csv", index=False)
    pd.DataFrame(dominance).to_csv(OUT / "h4_dominance.csv", index=False)

    per_table = paired(tables[tables.alpha == 1.0], ("rho", "table"), "range_l1")
    per_table.to_csv(OUT / "per_table_alpha1.csv", index=False)

    rhos = sorted(frame.rho.unique())
    fig, axes = plt.subplots(1, len(rhos), figsize=(5 * len(rhos), 4.4), squeeze=False)
    for ax, rho in zip(axes[0], rhos):
        for arm, label in ARMS.items():
            pts = frame[(frame.rho == rho) & (frame.arm == arm)]
            ax.scatter(pts.range_error * 100, pts.cell_error * 100, s=10, alpha=0.25,
                       color=COLORS[arm], linewidths=0)
            means = summary[(summary.rho == rho) & (summary.arm == arm)].sort_values("alpha")
            ax.plot(means.range_error * 100, means.cell_error * 100, "-o", color=COLORS[arm],
                    label=label, markersize=5)
            for _, r in means.iterrows():
                ax.annotate(f"α={r.alpha:g}", (r.range_error * 100, r.cell_error * 100),
                            textcoords="offset points", xytext=(5, 4), fontsize=7,
                            color=COLORS[arm])
        ax.set(title=f"ρ = {rho:g}", xlabel="Rectangle error E_R (% of N)",
               ylabel="Three-way cell error E_C (%)")
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Frontier as the workload shifts from cells (α=0) to rectangles (α=1); "
                 "lower left is better.", fontsize=10)
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"frontier.{suffix}", dpi=160)
    plt.close(fig)

    if not h2.empty:
        fig, axes = plt.subplots(1, len(rhos), figsize=(5 * len(rhos), 4), squeeze=False)
        for ax, rho in zip(axes[0], rhos):
            for alpha, style in ((0.0, "--"), (1.0, "-")):
                cell = h2[(h2.rho == rho) & (h2.alpha == alpha)]
                ax.plot(cell.area.astype(str), cell.ratio_of_means, style + "o",
                        color=COLORS["blowfish"], label=f"α={alpha:g}")
            ax.axhline(1, color="#6b7280", linewidth=0.8)
            ax.set(title=f"ρ = {rho:g}", xlabel="Rectangle area (cells)",
                   ylabel="Rectangle MAE, Blowfish / standard DP")
            ax.grid(alpha=0.3)
        axes[0][0].legend(fontsize=8)
        fig.suptitle("Below 1 favours Blowfish; ratio of five-seed means.", fontsize=10)
        fig.tight_layout()
        for suffix in ("png", "svg"):
            fig.savefig(OUT / f"area_ratio.{suffix}", dpi=160)
        plt.close(fig)

    print(f"{len(frame)} fitted cases")
    cols = ["rho", "n", "standard_dp", "blowfish", "ratio_of_means", "difference",
            "ci_low", "ci_high", "seeds_favoring_blowfish"]
    print("H1 (E_R at alpha=1):\n" + h1[cols + ["verdict"]].to_string(index=False))
    print("H3 (E_C at alpha=0):\n" + h3[cols + ["within_5_percent"]].to_string(index=False))


if __name__ == "__main__":
    main()
