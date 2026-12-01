"""Summarize the paired Adult pilot of the additive selection bonus."""
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment.studies.archive.age_adaptive_aim.run import digest, save
from experiment.studies.archive.age_adaptive_graph_queries.analyze import paired_interval, save_csv
from experiment.studies.archive.age_adaptive_graph_queries.run import (
    BONUS_GRID, ROOT, SEEDS, case_path, sources_match, verify,
)


THETA = 4
RHO = .01
REFERENCES = ("ratio", "marginals_only")
METRICS = ("all", "age", "non_age", "rounds", "weighted_rounds", "discounted_rounds",
           "distinct_discounted", "discounted_share", "discounted_terminal",
           "discounted_before_terminal", "policy_savings", "policy_savings_share",
           "nominal_savings", "first_bound")


def label(bonus):
    return f"lambda={bonus:g}"


def read_cases():
    rows, paths = [], []
    settings = (
        *((label(bonus), "blowfish_mixed", bonus) for bonus in BONUS_GRID),
        ("ratio", "blowfish_mixed", None),
        ("marginals_only", "blowfish_marginals", None),
    )
    configuration = None
    for seed in SEEDS:
        for group, arm, bonus in settings:
            path = case_path(THETA, RHO, seed, arm, bonus)
            doc = json.loads(path.read_text(encoding="utf-8"))
            expected = dict(rho=RHO, seed=seed, arm=arm)
            if bonus is not None:
                expected["selection_bonus"] = bonus
            assert doc["case"] == expected
            verify(doc)
            metadata = doc["metadata"]
            assert metadata["thresholds"] == {"age": THETA}
            current = {key: value for key, value in metadata.items() if key != "source_sha256"}
            if configuration is None:
                configuration = current
            assert configuration == current
            assert digest("dataset/adult.csv") == metadata["dataset_sha256"]
            assert sources_match(metadata["source_sha256"])
            rounds = doc["ledger"]["rounds"]
            discounted = [event for event in rounds if event["sensitivity"]
                          < event["sensitivity_dp"] * (1 - 1e-12)]
            ordinary = [event for event in discounted if not event["final_round"]]
            saved = math.fsum(e["same_query_dp_rho"] - e["rho_measure"] for e in ordinary)
            nominal_saved = None if bonus is None else math.fsum(
                e["rho_measure_reference"] - e["rho_measure"] for e in rounds
                if not e["final_round"]
            )
            rows.append(dict(
                group=group, seed=seed, selection_bonus=bonus, **doc["metrics"],
                rounds=len(rounds),
                weighted_rounds=sum(e["query_type"] == "weighted_count" for e in rounds),
                discounted_rounds=len(discounted), discounted_share=len(discounted) / len(rounds),
                distinct_discounted=len({e["query_id"] for e in discounted}),
                discounted_terminal=len(discounted) - len(ordinary),
                discounted_before_terminal=len(ordinary), policy_savings=saved,
                policy_savings_share=saved / RHO, nominal_savings=nominal_saved,
                first_bound=rounds[0]["select_sensitivity"],
            ))
            paths.append(path)
    return rows, paths


def summarize(rows):
    groups = tuple(label(bonus) for bonus in BONUS_GRID) + REFERENCES
    lookup = {(row["group"], row["seed"]): row for row in rows}
    means, paired = [], []
    for metric in METRICS:
        values = {}
        for group in groups:
            data = [lookup[group, seed][metric] for seed in SEEDS]
            if all(value is not None for value in data):
                values[group] = np.asarray(data)
                means.append(dict(group=group, metric=metric, mean=float(values[group].mean())))
        for bonus in BONUS_GRID:
            trial = label(bonus)
            for reference in (label(0), *REFERENCES):
                if trial == reference or reference not in values:
                    continue
                delta = values[trial] - values[reference]
                mean, low, high = paired_interval(delta)
                paired.append(dict(metric=metric, trial=trial, reference=reference,
                                   difference=mean, ci_low=low, ci_high=high,
                                   lower_seeds=int((delta < 0).sum()),
                                   higher_seeds=int((delta > 0).sum()), seeds=len(SEEDS)))
    return means, paired


def plot(means, output):
    values = {(row["group"], row["metric"]): row["mean"] for row in means}
    x = 100 * np.asarray(BONUS_GRID)
    figure, (selection, error) = plt.subplots(1, 2, figsize=(9.5, 4), layout="constrained")
    selection.plot(x, [100 * values[label(b), "discounted_share"] for b in BONUS_GRID],
                   marker="o", color="#0072B2")
    selection.set(title="Selection of discounted queries", ylabel="Mean share of adaptive rounds (%)",
                  ylim=(0, None))
    for metric, name, color, style in (
        ("all", "All 364 tables", "#0072B2", "-"), ("age", "78 with age", "#D55E00", "--"),
    ):
        error.plot(x, [100 * values[label(b), metric] for b in BONUS_GRID],
                   marker="o", color=color, linestyle=style, label=name)
    error.set(title="Final three-way error", ylabel="Mean L1 error (% of row count)")
    error.legend(frameon=False)
    for axis in (selection, error):
        axis.set(xticks=x, xlabel="λ (error percentage points)")
        axis.grid(axis="y", alpha=.25)
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Adult · Age threshold θ=4 · Budget ρ=0.01\n"
                    "Each point averages five paired seeds.")
    for suffix in ("png", "pdf"):
        figure.savefig(output / f"lambda_sweep.{suffix}", dpi=300)
    plt.close(figure)


def main():
    rows, paths = read_cases()
    means, paired = summarize(rows)
    output = ROOT / "analysis" / f"theta-{THETA}" / "selection_bonus"
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "runs.csv", rows)
    save_csv(output / "summary.csv", means)
    save_csv(output / "paired.csv", paired)
    plot(means, output)
    save(output / "manifest.json", dict(
        theta=THETA, rho=RHO, bonuses=BONUS_GRID, seeds=SEEDS, analysis_sha256=digest(__file__),
        cases={path.as_posix(): digest(path) for path in paths},
        figures={f.name: digest(f) for f in output.glob("lambda_sweep.*")},
        intervals="Exploratory, unadjusted paired Student t intervals over algorithm seeds.",
    ))
    print(f"Verified {len(paths)} fits including references. Analysis written to {output}.", flush=True)


if __name__ == "__main__":
    main()
