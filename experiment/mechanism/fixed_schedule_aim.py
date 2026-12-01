"""Measure and fit an externally supplied marginal schedule."""

import math

import numpy as np

from experiment.mechanism import aim, pgm
from experiment.mechanism.adaptive_aim import merge


def allocate(schedule, plans, proportional):
    """Reinvest provisional discounts in the last scheduled measurement."""
    if not schedule:
        raise ValueError("expected a nonempty measurement schedule")
    allocations = []
    for index, entry in enumerate(schedule):
        clique = tuple(entry["clique"])
        nominal = entry["rho_measure"]
        if not math.isfinite(nominal) or nominal <= 0:
            raise ValueError("expected positive finite nominal measurement budget")
        actual = plans[clique].budget(nominal, proportional and index < len(schedule) - 1)
        allocations.append(dict(
            clique=list(clique), nominal_measure_rho=nominal, rho_measure=actual,
            saved_against_nominal=nominal - actual, reinvested_rho=0.0,
            phase=entry["phase"], round=entry.get("round"),
            reference_select_rho=entry.get("rho_select", 0.0),
        ))
    savings = math.fsum(entry["saved_against_nominal"] for entry in allocations)
    allocations[-1]["rho_measure"] += savings
    allocations[-1]["reinvested_rho"] = savings
    return allocations


def run(true, domain, schedule, plans, seed, *, proportional, iters, progress=None):
    """Preserve warm-start and per-round fitting on the fixed measurement path."""
    allocations = allocate(schedule, plans, proportional)
    rng = np.random.default_rng(seed)
    measurements = {}
    model = None
    for row in allocations:
        if row["phase"] == "adaptive":
            if model is None:
                model = pgm.fit(measurements, true.total, iters, domain)
            # Standard AIM uses a draw for its categorical selection. Consume
            # the corresponding draw so a direct replay retains the stream.
            rng.random()
        clique = tuple(row["clique"])
        query = plans[clique]
        values = query.answers(true.marginal(clique))
        stddev = (1 / math.sqrt(2 * row["rho_measure"])) * query.l2
        noisy = values + rng.normal(0, stddev, size=values.shape)
        if clique in measurements:
            merge(measurements[clique], noisy, stddev)
        else:
            measurements[clique] = aim.Measurement(noisy, stddev, query.graph)
        row.update(transformed=query.graph is not None, sensitivity=query.l2,
                   measurement_stddev=stddev, coordinates=values.size)
        if row["phase"] == "adaptive":
            model = pgm.fit(measurements, true.total, iters, domain, potentials=model.potentials)
            if progress is not None:
                progress(row)
    if model is None:
        model = pgm.fit(measurements, true.total, iters, domain)
    final = pgm.fit(measurements, true.total, iters * 5, domain, potentials=model.potentials)
    return final, allocations
