"""Validate the completed Adult grid and plot fitted errors and AIM diagnostics."""
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd
from scipy.stats import t

from experiment.studies.archive.age_adaptive_aim.run import (
    ARMS, METRICS, RHOS, ROOT, SEEDS, case_path, digest, save,
)


LABELS = {"standard_dp": "Standard DP", "threshold_graph": "Blowfish (age θ = 1)"}
STYLES = {"standard_dp": ("#0072B2", "o", "-"), "threshold_graph": ("#D55E00", "s", "--")}
PANELS = (
    ("age_range_mae_records", "Age-range error", "MAE (records)"),
    ("age_histogram_mae_records", "Fine age histogram", "MAE (records)"),
    ("three_way_age_l1", "Three-way tables containing age", "Mean normalized L1"),
    ("three_way_all_l1", "All three-way tables", "Mean normalized L1"),
    ("adaptive_rounds", "Adaptive rounds", "SELECT + MEASURE rounds"),
    ("annealing_events", "Annealing events", "Noise-scale reductions"),
)


def verify_schedule(row, rho, n_attributes):
    rounds = row["rounds"]
    horizon = 16 * n_attributes
    select = .1 * rho / horizon
    measure = .9 * rho / horizon
    assert row["initial_horizon"] == horizon
    assert math.isclose(row["rho_warm"], n_attributes * measure, rel_tol=1e-12)
    spent = row["rho_warm"]
    for number, event in enumerate(rounds, 1):
        remaining = rho - spent
        assert event["round"] == number
        assert event["final_round"] == (number == len(rounds))
        assert 0 < event["candidate_count"]
        if event["final_round"]:
            assert remaining <= 2 * (select + measure) + 1e-12 * rho
            np.testing.assert_allclose([event["rho_select"], event["rho_measure"]],
                                       [.1 * remaining, .9 * remaining], rtol=1e-10, atol=0)
        else:
            assert remaining > 2 * (select + measure) - 1e-12 * rho
            np.testing.assert_allclose([event["rho_select"], event["rho_measure"]],
                                       [select, measure], rtol=1e-10, atol=0)
        stddev = event["sensitivity"] / math.sqrt(2 * event["rho_measure"])
        assert math.isclose(event["measurement_stddev"], stddev, rel_tol=1e-12)
        spent = math.fsum((spent, event["rho_select"], event["rho_measure"]))
        assert spent <= rho + 1e-12 * rho
        assert math.isclose(event["rho_spent"], spent, rel_tol=1e-12)
        if not event["final_round"]:
            assert event["annealed"] == (event["model_change_l1"] <= event["expected_cell_l1"])
        if event["annealed"]:
            select *= 4
            measure *= 4
    assert math.isclose(row["rho_used"], rho, rel_tol=1e-12)
    assert math.isclose(spent, rho, rel_tol=1e-12)


def figures(frame, output):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5), layout="constrained")
    for ax, (metric, title, ylabel) in zip(axes.flat, PANELS):
        for arm in ARMS:
            rows = frame[frame.arm == arm]
            color, marker, linestyle = STYLES[arm]
            means = rows.groupby("rho")[metric].mean().sort_index()
            ax.scatter(rows.rho, rows[metric], s=21, alpha=.42, color=color, marker=marker)
            ax.plot(means.index, means.values, color=color, marker=marker,
                    linestyle=linestyle, linewidth=1.7, label=LABELS[arm])
        ax.set(xscale="log", xlabel="zCDP budget ρ (log scale)", ylabel=ylabel,
               title=title, ylim=(0, max(1e-12, 1.14 * frame[metric].max())))
        ax.set_xticks(RHOS, [f"{rho:g}" for rho in RHOS])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(alpha=.20)
    axes[0, 0].legend(fontsize=8.5, frameon=False)
    fig.suptitle("Adult · Adaptive AIM with an age threshold policy\n"
                 "Lines show means and light markers show five paired seeds", fontsize=14)
    paths = [output / f"adult-adaptive-aim.{ext}" for ext in ("png", "pdf")]
    for path in paths:
        fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return paths


def main():
    runs, data = [], []
    metadata = None
    for rho in RHOS:
        for seed in SEEDS:
            for arm in ARMS:
                doc = json.loads(case_path(rho, seed, arm).read_text(encoding="utf-8"))
                assert doc["case"] == dict(rho=rho, seed=seed, arm=arm)
                if metadata is None:
                    metadata = doc["metadata"]
                assert doc["metadata"] == metadata
                row = doc["outcome"]
                verify_schedule(row, rho, len(metadata["domain"]))
                assert all(math.isfinite(row["metrics"][metric]) for metric in METRICS)
                runs.append({**doc["case"], **row})
                data.append(dict(**doc["case"], **row["metrics"],
                                 adaptive_rounds=len(row["rounds"]),
                                 annealing_events=sum(e["annealed"] for e in row["rounds"]),
                                 seconds=row["seconds"], peak_working_set_mib=row["peak_working_set_mib"]))
    assert metadata["dataset"] == "adult" and metadata["thresholds"] == {"age": 1}
    assert metadata["dataset_sha256"] == digest("dataset/adult.csv")
    assert all(digest(path) == sha for path, sha in metadata["source_sha256"].items())
    raw = ROOT / "results" / "adult.json"
    save(raw, dict(metadata=metadata, runs=runs))
    frame = pd.DataFrame(data)
    output = ROOT / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "run_metrics.csv", index=False)
    metrics = [panel[0] for panel in PANELS]
    means = frame.groupby(["rho", "arm"])[metrics].mean()
    means.to_csv(output / "summary.csv")
    paired = []
    for rho in RHOS:
        subset = frame[frame.rho == rho].pivot(index="seed", columns="arm", values=metrics)
        for metric in metrics:
            dp, bf = (subset[metric][arm].to_numpy() for arm in ARMS)
            changes = bf - dp
            effect = float(np.mean(changes))
            half = t.ppf(.975, len(changes) - 1) * np.std(changes, ddof=1) / math.sqrt(len(changes))
            paired.append(dict(rho=rho, metric=metric, n_pairs=len(changes),
                               dp_mean=dp.mean(), blowfish_mean=bf.mean(), mean_difference=effect,
                               ci95_low=effect - half, ci95_high=effect + half,
                               blowfish_lower_seeds=int(np.sum(changes < 0))))
    pd.DataFrame(paired).to_csv(output / "paired_contrasts.csv", index=False)
    plots = figures(frame, output)
    save(output / "manifest.json",
         dict(raw_sha256=digest(raw), analysis_sha256=digest(__file__), dpi=300,
              figure_sha256={str(path): digest(path) for path in plots},
              figure_description="Adult fitted errors and adaptive round counts vs zCDP budget. "
              "Lines show means across five algorithm seeds; light markers show individual runs.",
              paired_intervals="Descriptive 95% Student t intervals across paired seeds, unadjusted."))
    print(means.to_string(), flush=True)
    print(f"Verified {len(runs)} completed adaptive schedules and wrote both figures.", flush=True)


if __name__ == "__main__":
    main()
