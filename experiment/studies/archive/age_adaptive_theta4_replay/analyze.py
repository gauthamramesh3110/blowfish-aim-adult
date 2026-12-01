"""Score the three-arm replay comparison with five-seed mean curves."""

import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
from scipy.stats import t

from experiment.studies.archive.age_adaptive_aim.run import digest, save
from experiment.studies.archive.age_adaptive_transformed_theta4.analyze import (
    COLORS, MARKERS, METRICS, TABLE_COUNTS, save_csv, summarize,
)
from experiment.studies.archive.age_adaptive_theta4_replay.run import (
    ARMS, RHOS, ROOT, SEEDS, THETA, case_path, read_reference, reference,
    schedule_for, verify_provenance, verify_replay,
)
from experiment.studies.archive.age_adaptive_transformed_workload.run import verify as verify_adaptive


def read_results():
    cases, hashes = {}, {}
    metadata = None
    for rho in RHOS:
        for seed in SEEDS:
            baseline = read_reference(rho, seed)
            if metadata is None:
                metadata = baseline["metadata"]
                verify_provenance(metadata)
            assert metadata == baseline["metadata"]
            source = reference.case_path(rho, seed, "standard_dp")
            for arm in ARMS:
                if arm == "standard_dp":
                    path, doc = source, baseline
                    allocations = schedule_for(baseline)
                else:
                    path = case_path(rho, seed, arm)
                    doc = json.loads(path.read_text(encoding="utf-8"))
                    assert doc["case"] == dict(rho=rho, seed=seed, arm=arm)
                    assert doc["provenance"]["baseline_sha256"] == digest(source)
                    assert doc["provenance"]["thresholds"] == {"age": THETA}
                    assert all(digest(p) == sha for p, sha in doc["provenance"]["source_sha256"].items())
                    verify_replay(doc, baseline)
                    allocations = doc["allocations"]
                hashes[path.as_posix()] = digest(path)
                for group, count in TABLE_COUNTS.items():
                    tables = [row for row in doc["tables"] if group == "all" or (
                        row["transformed"] == (group == "age")
                    )]
                    assert len(tables) == count
                    for metric, field in (("modified", "modified_mae"), ("cell_l1", "cell_l1")):
                        assert math.isclose(doc["metrics"][f"{metric}_{group}"],
                                            np.mean([row[field] for row in tables]))
                rounds = [row for row in allocations if row["phase"] == "adaptive"]
                cases[rho, seed, arm] = dict(
                    **doc["case"], **doc["metrics"], rounds=len(rounds),
                    age_rounds=sum("age" in row["clique"] for row in rounds),
                    age_budget_share=sum(row["rho_measure"] for row in allocations
                                         if "age" in row["clique"]) / rho,
                    saved_share=sum(row.get("saved_against_nominal", 0.)
                                    for row in allocations) / rho,
                )
    return cases, hashes


def plot(summary, output):
    means = {(row["rho"], row["arm"], row["metric"]): row["mean"] for row in summary}
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.3), layout="constrained")
    labels = ("Standard DP", "Replay, equal budget", "Replay, proportional budget")
    for axis, metric, title in zip(
        axes, METRICS[:3], ("All 364 tables", "78 with age", "286 without age")
    ):
        for index, arm in enumerate(ARMS):
            axis.plot(RHOS, [1e6 * means[rho, arm, metric] for rho in RHOS],
                      linestyle=("-", "--", "-.")[index], marker=MARKERS[index],
                      color=COLORS[index], label=labels[index])
        axis.set(xscale="log", xticks=RHOS, xticklabels=[f"{rho:g}" for rho in RHOS],
                 xlabel="Reference privacy budget ρ", title=title, ylim=(0, None))
        axis.xaxis.set_minor_locator(NullLocator())
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Mean absolute error per coordinate\n(per million records)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle("Adult · Blowfish with standard-DP AIM's selected marginals\n"
                 "Age θ = 4. Each marker averages five matched seeds. Y scales vary by panel.")
    hashes = {}
    for extension in ("png", "pdf"):
        path = output / f"standard-dp-schedule-replay.{extension}"
        fig.savefig(path, dpi=300)
        hashes[path.name] = digest(path)
    plt.close(fig)
    return hashes


def compare_with_adaptive(cases, hashes):
    comparisons = []
    for rho in RHOS:
        for arm in ARMS[1:]:
            adaptive = []
            for seed in SEEDS:
                path = reference.case_path(rho, seed, arm)
                doc = json.loads(path.read_text(encoding="utf-8"))
                assert doc["case"] == dict(rho=rho, seed=seed, arm=arm)
                assert doc["metadata"] == read_reference(rho, seed)["metadata"]
                verify_adaptive(doc["ledger"], rho, arm, "age", len(doc["metadata"]["domain"]))
                adaptive.append(doc["metrics"])
                hashes[path.as_posix()] = digest(path)
            for metric in METRICS:
                old = np.array([row[metric] for row in adaptive])
                new = np.array([cases[rho, seed, arm][metric] for seed in SEEDS])
                differences = new - old
                mean = differences.mean()
                half = t.ppf(.975, len(SEEDS) - 1) * differences.std(ddof=1) / np.sqrt(len(SEEDS))
                comparisons.append(dict(
                    rho=rho, arm=arm, metric=metric, adaptive_mean=old.mean(), replay_mean=new.mean(),
                    difference=mean, percent_lower=-100 * mean / old.mean(),
                    lower_seeds=int((differences < 0).sum()), n=len(SEEDS),
                    ci95_low=mean - half, ci95_high=mean + half,
                ))
    return comparisons


def main():
    cases, hashes = read_results()
    summary, paired = summarize(cases)
    replay_effect = compare_with_adaptive(cases, hashes)
    output = ROOT / "analysis"
    output.mkdir(exist_ok=True)
    save_csv(output / "run_metrics.csv", list(cases.values()))
    save_csv(output / "summary.csv", summary)
    save_csv(output / "paired_contrasts.csv", paired)
    save_csv(output / "replay_vs_adaptive.csv", replay_effect)
    figs = plot(summary, output)
    save(output / "manifest.json", dict(
        theta=THETA, rhos=RHOS, seeds=SEEDS, dpi=300, matplotlib=matplotlib.__version__,
        case_sha256=hashes, figure_sha256=figs, analysis_sha256=digest(__file__),
        plot="Means only. Each point is the arithmetic mean of five algorithm seeds.",
        intervals="Exploratory, unadjusted 95% paired Student t intervals.",
    ))
    print("Verified 15 reference schedules and 30 replays. Saved five-seed averages.", flush=True)


if __name__ == "__main__":
    main()
