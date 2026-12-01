"""Compare matched runs on the common modified workload."""

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

from experiment.studies.archive.age_adaptive_aim.run import digest, save
from experiment.studies.archive.age_adaptive_transformed_workload.run import (
    ARMS, RHO, ROOT, SEEDS, case_path, verify,
)


LABELS = ("Standard DP", "Equal budget", "Proportional")
MARKERS = ("o", "s", "^")
COLORS = ("#0072B2", "#D55E00", "#009E73")
METRICS = ("modified_all", "modified_age", "modified_non_age",
           "cell_l1_all", "cell_l1_age", "cell_l1_non_age")


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    output = ROOT / "analysis"
    output.mkdir(exist_ok=True)
    runs = {}
    metadata = None
    for arm in ARMS:
        for seed in SEEDS:
            doc = json.loads(case_path(seed, arm).read_text(encoding="utf-8"))
            assert doc["case"] == dict(rho=RHO, seed=seed, arm=arm)
            if metadata is None:
                metadata = doc["metadata"]
            assert metadata == doc["metadata"]
            verify(doc["ledger"], RHO, arm, "age", len(metadata["domain"]))
            tables = doc["tables"]
            for label in ("all", "age", "non_age"):
                subset = [table for table in tables if label == "all" or (
                    table["transformed"] == (label == "age")
                )]
                assert len(subset) == {"all": 364, "age": 78, "non_age": 286}[label]
                for metric, key in (("modified", "modified_mae"), ("cell_l1", "cell_l1")):
                    value = np.mean([table[key] for table in subset])
                    assert math.isclose(doc["metrics"][f"{metric}_{label}"], value)
            ledger = doc["ledger"]
            measurements = ledger["warm"] + ledger["rounds"]
            runs[arm, seed] = dict(arm=arm, rho=RHO, seed=seed, **doc["metrics"],
                                   rounds=len(ledger["rounds"]),
                                   age_rounds=sum("age" in row["clique"] for row in ledger["rounds"]),
                                   age_budget_share=sum(row["rho_measure"] for row in measurements
                                                        if "age" in row["clique"]) / RHO,
                                   saved_share=sum(row["saved_against_nominal"] for row in
                                                   measurements) / RHO)
    assert digest("dataset/adult.csv") == metadata["dataset_sha256"]
    for source, sha in metadata["source_sha256"].items():
        path = Path(source)
        if path.as_posix() == "experiment/mechanism/transformed_adaptive_aim.py" and digest(path) != sha:
            path = ROOT / "provenance" / path.name
        assert digest(path) == sha, path
    save_csv(output / "run_metrics.csv", list(runs.values()))

    summary = []
    paired = []
    for metric in METRICS + ("rounds", "age_rounds", "age_budget_share", "saved_share"):
        values = {arm: np.array([runs[arm, seed][metric] for seed in SEEDS]) for arm in ARMS}
        for arm in ARMS:
            summary.append(dict(metric=metric, arm=arm, mean=values[arm].mean()))
        if metric not in METRICS:
            continue
        for trial, reference in ((ARMS[1], ARMS[0]), (ARMS[2], ARMS[0]), (ARMS[2], ARMS[1])):
            diff = values[trial] - values[reference]
            half_width = t.ppf(.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
            paired.append(dict(metric=metric, trial=trial, reference=reference,
                               difference=diff.mean(), percent_lower=-100 * diff.mean()
                               / values[reference].mean(), lower_seeds=int((diff < 0).sum()),
                               ci95_low=diff.mean() - half_width, ci95_high=diff.mean() + half_width))
    save_csv(output / "summary.csv", summary)
    save_csv(output / "paired_contrasts.csv", paired)

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.5), layout="constrained")
    for ax, metric, title in zip(axes, METRICS[:3], ("All 364 tables", "78 with age", "286 without age")):
        values = np.array([[runs[arm, seed][metric] for seed in SEEDS] for arm in ARMS]) * 1e6
        ax.plot(values, lw=1, color="#A1A1A1", zorder=1)
        for index, (color, marker) in enumerate(zip(COLORS, MARKERS)):
            ax.scatter(np.full(len(SEEDS), index), values[index], marker=marker, s=25,
                       facecolors="white", edgecolors=color, zorder=2)
            ax.scatter(index, values[index].mean(), marker=marker, s=66, color=color, zorder=3)
        ax.set(xticks=range(len(ARMS)), xticklabels=LABELS, title=title,
               ylim=(0, float(values.max()) * 1.10), xlim=(-.25, 2.25))
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Mean absolute error per coordinate\n(per million records)")
    fig.suptitle("Adult · Adaptive AIM at ρ = 0.01 and age θ = 1\n"
                 "Equal and proportional budget arms use the age transform.\n"
                 "Filled markers show means. Lines connect matched seeds. Y scales vary by panel.")
    figure_hashes = {}
    for ext in ("png", "pdf"):
        path = output / f"modified-three-way-error.{ext}"
        fig.savefig(path, dpi=300)
        figure_hashes[path.name] = digest(path)
    plt.close(fig)
    save(output / "manifest.json", dict(
        figure_sha256=figure_hashes, analysis_sha256=digest(__file__), dpi=300,
        rho=RHO, seeds=SEEDS, matplotlib=matplotlib.__version__,
        case_sha256={path.name: digest(path) for path in (
            case_path(seed, arm) for arm in ARMS for seed in SEEDS
        )},
        intervals="Descriptive 95% paired t intervals, unadjusted",
    ))
    print(f"Verified {len(runs)} ledgers and wrote paired comparisons in {output}.")


if __name__ == "__main__":
    main()
