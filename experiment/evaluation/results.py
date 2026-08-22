"""Read sweep JSON and expose its runs as small, named tables."""
import json
from dataclasses import dataclass

import pandas as pd


RANGE_STRATA = [
    ("1-2", 1, 2),
    ("3-5", 3, 5),
    ("6-10", 6, 10),
    ("11-20", 11, 20),
    (">20", 21, 10 ** 9),
]
RANGE_BANDS = [name for name, _, _ in RANGE_STRATA]


@dataclass(frozen=True)
class Tables:
    """Tabular views used by analyzers and figures; JSON remains canonical."""

    runs: pd.DataFrame
    metrics: pd.DataFrame
    selections: pd.DataFrame


def load(path, study=None):
    with open(path, encoding="utf-8") as file:
        result = json.load(file)
    if study is not None and result.get("study") != study:
        raise ValueError(f"expected {study!r} result: {path}")
    if "runs" not in result or "domain" not in result:
        raise ValueError(f"not a canonical sweep result: {path}")
    return result


def tables(result):
    """Return one-row-per-run, metric, and selected-clique DataFrames."""
    runs, metrics, selections = [], [], []
    for run_id, run in enumerate(result["runs"]):
        scalars = {
            key: value for key, value in run.items()
            if not isinstance(value, (dict, list))
        }
        identity = {key: value for key, value in scalars.items()
                    if key != "workload_error"}
        runs.append({
            "run": run_id,
            **scalars,
            "distinct": len({tuple(clique) for clique in run.get("selected", [])}),
        })
        if "workload_error" in run:
            metrics.append({
                "run": run_id,
                **identity,
                "metric": "workload",
                "attribute": None,
                "band": None,
                "value": run["workload_error"],
            })
        for attribute, bands in run.get("range_error", {}).items():
            for band, value in bands.items():
                metrics.append({
                    "run": run_id,
                    **identity,
                    "metric": "range",
                    "attribute": attribute,
                    "band": band,
                    "value": value,
                })
        for round_, clique in enumerate(run.get("selected", []), start=1):
            selections.append({
                "run": run_id,
                **identity,
                "round": round_,
                "clique": tuple(clique),
            })
    return Tables(
        pd.DataFrame(runs),
        pd.DataFrame(metrics),
        pd.DataFrame(selections),
    )
