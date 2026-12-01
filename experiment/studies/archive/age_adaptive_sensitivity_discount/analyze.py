"""Validate the discount arm and plot it against both saved adaptive controls."""
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd
from scipy.stats import t

from experiment.studies.archive.age_adaptive_aim import analyze as control_analysis
from experiment.studies.archive.age_adaptive_aim import run as control
from experiment.studies.archive.age_adaptive_sensitivity_discount.run import (
    ARM, DISCOUNT, METRICS, RHOS, ROOT, SEEDS, case_path, verify_ledger,
)


ARMS = (*control.ARMS, ARM)
LABELS = {**control_analysis.LABELS, ARM: "Blowfish + sensitivity discount"}
STYLES = {**control_analysis.STYLES, ARM: ("#009E73", "^", ":")}
PANELS = control_analysis.PANELS
DIAGNOSTICS = ("discounted_measurements", "saved_against_nominal_share",
               "age_measurement_share")


def load_controls():
    """Imported controls keep their own provenance, rechecked against current files."""
    rows, metadata = [], None
    for rho in RHOS:
        for seed in SEEDS:
            for arm in control.ARMS:
                doc = json.loads(control.case_path(rho, seed, arm).read_text(encoding="utf-8"))
                assert doc["case"] == dict(rho=rho, seed=seed, arm=arm)
                metadata = metadata or doc["metadata"]
                assert doc["metadata"] == metadata
                control_analysis.verify_schedule(doc["outcome"], rho, len(metadata["domain"]))
                rows.append((doc["case"], doc["outcome"]))
    assert metadata["dataset_sha256"] == control.digest("dataset/adult.csv")
    assert all(control.digest(path) == sha for path, sha in metadata["source_sha256"].items())
    return rows, metadata


def load_discount():
    rows, metadata = [], None
    for rho in RHOS:
        for seed in SEEDS:
            doc = json.loads(case_path(rho, seed).read_text(encoding="utf-8"))
            assert doc["case"] == dict(rho=rho, seed=seed, arm=ARM, discount=DISCOUNT)
            metadata = metadata or doc["metadata"]
            assert doc["metadata"] == metadata
            verify_ledger(doc["outcome"], rho, len(metadata["domain"]), DISCOUNT)
            rows.append((doc["case"], doc["outcome"]))
    assert metadata["dataset_sha256"] == control.digest("dataset/adult.csv")
    assert all(control.digest(path) == sha for path, sha in metadata["source_sha256"].items())
    return rows, metadata


def table_row(case, row):
    events = row.get("warm", []) + row["rounds"]
    measure = sum(e["rho_measure"] for e in row["rounds"]) + row["rho_warm"]
    age = sum(e["rho_measure"] for e in events if "age" in e["clique"])
    if "warm" not in row:  # Controls store only a warm total; every one-way got the nominal.
        age += row["rho_warm"] / (row["initial_horizon"] // 16)
    return dict(rho=case["rho"], seed=case["seed"], arm=case["arm"], **row["metrics"],
                adaptive_rounds=len(row["rounds"]),
                annealing_events=sum(e["annealed"] for e in row["rounds"]),
                discounted_measurements=sum(e.get("discount_applied", False) for e in events),
                saved_against_nominal_share=sum(e.get("saved_against_nominal", 0.)
                                                for e in events) / case["rho"],
                age_measurement_share=age / measure,
                seconds=row["seconds"], peak_working_set_mib=row["peak_working_set_mib"])


def figure(frame, output):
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
                    linestyle=linestyle, linewidth=1.8, label=LABELS[arm])
        ax.set(xscale="log", xlabel="zCDP budget ρ (log scale)", ylabel=ylabel,
               title=title, ylim=(0, max(1e-12, 1.14 * frame[metric].max())))
        ax.set_xticks(RHOS, [f"{rho:g}" for rho in RHOS])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(alpha=.20)
    axes[0, 0].legend(fontsize=8.5, frameon=False)
    fig.suptitle("Adult · Adaptive AIM: standard DP, Blowfish, and Blowfish with a banked "
                 "sensitivity discount\nLines show means and light markers show five paired "
                 "seeds; fitted-model errors", fontsize=13)
    paths = [output / f"adult-adaptive-aim-three-arms.{ext}" for ext in ("png", "pdf")]
    for path in paths:
        fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return paths


def main():
    controls, control_meta = load_controls()
    discount, meta = load_discount()
    for key in ("dataset", "age_bins", "thresholds", "domain", "rows", "settings",
                "measurement_share", "dataset_sha256", "environment"):
        assert meta[key] == control_meta[key], key
    shared = set(meta["source_sha256"]) & set(control_meta["source_sha256"])
    assert all(meta["source_sha256"][p] == control_meta["source_sha256"][p] for p in shared)
    raw = ROOT / "results" / "adult.json"
    control.save(raw, dict(metadata=meta, runs=[{**case, **row} for case, row in discount],
                           imported_controls=dict(
                               path=str(control.ROOT / "results" / "cases"),
                               arms=list(control.ARMS), metadata=control_meta)))
    frame = pd.DataFrame([table_row(case, row) for case, row in controls + discount])
    output = ROOT / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "run_metrics.csv", index=False)
    metrics = [panel[0] for panel in PANELS]
    means = frame.groupby(["rho", "arm"])[[*metrics, *DIAGNOSTICS]].mean()
    means.to_csv(output / "summary.csv")
    paired = []
    for rho in RHOS:
        subset = frame[frame.rho == rho].pivot(index="seed", columns="arm", values=metrics)
        for metric in metrics:
            new = subset[metric][ARM].to_numpy()
            for reference in control.ARMS:
                old = subset[metric][reference].to_numpy()
                changes = new - old
                effect = float(np.mean(changes))
                half = (t.ppf(.975, len(changes) - 1) * np.std(changes, ddof=1)
                        / math.sqrt(len(changes)))
                paired.append(dict(rho=rho, metric=metric, reference=reference,
                                   n_pairs=len(changes), reference_mean=old.mean(),
                                   discount_mean=new.mean(), mean_difference=effect,
                                   relative_difference=effect / old.mean(),
                                   ci95_low=effect - half, ci95_high=effect + half,
                                   discount_lower_seeds=int(np.sum(changes < 0))))
    pd.DataFrame(paired).to_csv(output / "paired_contrasts.csv", index=False)
    plots = figure(frame, output)
    control.save(output / "manifest.json",
                 dict(raw_sha256=control.digest(raw), analysis_sha256=control.digest(__file__),
                      dpi=300, figure_sha256={str(p): control.digest(p) for p in plots},
                      figure_description="Adult fitted errors and adaptive round counts vs zCDP "
                      "budget for three arms. Lines show means across five algorithm seeds; "
                      "light markers show individual runs.",
                      paired_intervals="Descriptive 95% Student t intervals across paired "
                      "seeds, discount arm minus each control, unadjusted."))
    pd.set_option("display.width", 250)
    print(means.to_string(), flush=True)
    print(f"Verified {len(controls)} control and {len(discount)} discount ledgers.", flush=True)


if __name__ == "__main__":
    main()
