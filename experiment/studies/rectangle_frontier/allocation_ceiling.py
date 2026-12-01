"""Best-case cell gain from giving back Blowfish's range advantage.

    python -B -m experiment.studies.rectangle_frontier.allocation_ceiling

A planning calculation on public noise formulas, no new fits. For each saved
Blowfish α=0 run it takes the measured family (warm-start one-ways plus every
selected clique) and its measurement budget, then reallocates that budget:

- ``cell``: AIM's own cell objective, Σ_C w_C · E‖noise_C‖₁ / N, with the
  workload weights w_C used in selection.
- ``range``: expected range noise on each target covered by a measured
  clique, pooling all covering measurements by inverse variance. Targets are
  either rectangles over pairs of ordered attributes, or 1-D ranges over each
  ordered attribute.

Allocations, all with the same total measurement budget:

- ``baseline``: what AIM actually spent.
- ``keep``: minimise cell noise subject to range noise ≤ Blowfish baseline.
- ``give_back``: minimise cell noise subject to range noise ≤ the same
  measurements priced under standard DP (the "match standard DP" target).
- ``free``: minimise cell noise with no range constraint.

The gain from reallocation is keep → give_back. ``budget_multiplier`` is the
extra cell budget it is worth, (cell_keep / cell_give_back)². This bounds
measurement noise only. Model error, selection, and Private-PGM are ignored.
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from experiment.mechanism import aim, policy, range_workload as rw
from experiment.studies.sweep import load_dataset

ROOT = Path("experiment/studies/rectangle_frontier")
SQ = math.sqrt(2 / math.pi)
TARGETS = {"rectangles": 2, "1-D ranges": 1}


def range_energy(shape, target_axes, radii):
    """Per-query energy of ranges on ``target_axes``, summed over the other axes."""
    factors = [rw.interval_matrix(n) if k in target_axes else np.ones((1, n))
               for k, n in enumerate(shape)]
    squared = [np.einsum("ij,ij->i", a, a) for a in factors]

    def outer(vectors):
        out = np.ones(())
        for v in vectors:
            out = np.multiply.outer(out, v)
        return out

    if radii is None:
        return outer(squared).ravel()
    energy = 0.0
    for k, (a, n) in enumerate(zip(factors, shape)):
        edge = np.einsum("ij,ij->i", a @ rw.laplacian(n, radii[k]), a)
        energy = energy + outer([edge if j == k else squared[j] for j in range(len(shape))])
    return (energy + outer([a[:, 0] for a in factors]) ** 2).ravel()


class Family:
    """Public noise model for one measured family under one arm."""

    def __init__(self, cliques, domain, thresholds, weights, total, targets):
        self.total = total
        self.cell = np.empty(len(cliques))  # weighted E||noise||_1 / N at rho = 1
        sens = []
        for j, cl in enumerate(cliques):
            if thresholds is None:
                s, pen = aim.standard_sensitivity("bounded"), domain.cells(cl)
            else:
                g = policy.graph(cl, domain, thresholds, "bounded")
                s, pen = g.sensitivity, g.penalty
            sens.append(s)
            self.cell[j] = weights[cl] * SQ * s * pen / math.sqrt(2) / total
        self.tables = {}
        for target in targets:
            cols, prec = [], []
            for j, cl in enumerate(cliques):
                if set(target) <= set(cl):
                    radii = None if thresholds is None else tuple(thresholds.get(a) for a in cl)
                    energy = range_energy(domain.shape(cl), {cl.index(a) for a in target}, radii)
                    cols.append(j)
                    prec.append(2 / (sens[j] ** 2 * energy))  # precision per unit rho
            if cols:
                self.tables[target] = (np.array(cols), np.array(prec).T)

    def cell_noise(self, rho):
        return float(np.sum(self.cell / np.sqrt(rho)))

    def cell_grad(self, rho):
        return -0.5 * self.cell * rho ** -1.5

    def range_noise(self, rho):
        return float(np.mean([np.mean(SQ / np.sqrt(prec @ rho[cols]))
                              for cols, prec in self.tables.values()])) / self.total

    def range_grad(self, rho):
        grad = np.zeros_like(rho)
        for cols, prec in self.tables.values():
            s = prec @ rho[cols]
            grad[cols] += (-0.5 * SQ * s[:, None] ** -1.5 * prec).mean(axis=0)
        return grad / len(self.tables) / self.total


def optimise(family, budget, start, range_cap=None):
    cons = [dict(type="eq", fun=lambda u: u.sum() - 1, jac=lambda u: np.ones_like(u))]
    if range_cap is not None:
        cons.append(dict(type="ineq",
                         fun=lambda u: 1 - family.range_noise(u * budget) / range_cap,
                         jac=lambda u: -family.range_grad(u * budget) * budget / range_cap))
    f0 = family.cell_noise(start)
    result = minimize(lambda u: family.cell_noise(u * budget) / f0, start / budget,
                      jac=lambda u: family.cell_grad(u * budget) * budget / f0,
                      bounds=[(1e-9, 1)] * len(start), constraints=cons, method="SLSQP",
                      options=dict(maxiter=1000, ftol=1e-12))
    if not result.success:
        raise RuntimeError(result.message)
    return result.x * budget


def measured_family(doc, domain):
    out = doc["outcome"]
    warm_each = out["rho_warm"] / len(domain.names)
    spend = {(a,): warm_each for a in domain.names}
    for r in out["rounds"]:
        cl = tuple(r["clique"])
        spend[cl] = spend.get(cl, 0.0) + r["rho_measure"]
    return spend


def main():
    true, domain, thresholds = load_dataset("adult")
    total = float(true.total)
    counts = {}
    for cl in domain.three_way():
        for a in cl:
            counts[a] = counts.get(a, 0) + 1
    ordered = [a for a in domain.names if a in thresholds]
    rows = []
    for path in sorted((ROOT / "results" / "cases").glob("blowfish-a0-*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        case = doc["case"]
        spend = measured_family(doc, domain)
        cliques = list(spend)
        weights = {cl: sum(counts[a] for a in cl) for cl in cliques}
        base = np.array([spend[cl] for cl in cliques])
        budget = base.sum()
        for label, width in TARGETS.items():
            targets = list(itertools.combinations(ordered, width))
            bf = Family(cliques, domain, thresholds, weights, total, targets)
            dp = Family(cliques, domain, None, weights, total, list(bf.tables))
            free = optimise(bf, budget, base)
            if bf.tables:
                bf_range, dp_range = bf.range_noise(base), dp.range_noise(base)
                keep = optimise(bf, budget, base, bf_range)
                give = optimise(bf, budget, base, dp_range)
            else:  # no measured carrier: nothing to give back
                bf_range = dp_range = float("nan")
                keep = give = free
            cell = {k: bf.cell_noise(v) for k, v in
                    dict(baseline=base, keep=keep, give_back=give, free=free).items()}
            carriers = [j for j, cl in enumerate(cliques)
                        if any(set(t) <= set(cl) for t in bf.tables)]
            ordered_one_ways = [j for j, cl in enumerate(cliques)
                                if len(cl) == 1 and cl[0] in ordered]
            rows.append(dict(
                target=label, rho=case["rho"], seed=case["seed"], measured=len(cliques),
                covered=len(bf.tables), carrier_budget_share=base[carriers].sum() / budget,
                ordered_one_way_share_baseline=base[ordered_one_ways].sum() / budget,
                ordered_one_way_share_give_back=give[ordered_one_ways].sum() / budget,
                range_ratio_bf_dp=bf_range / dp_range,
                range_give_back_over_dp=(bf.range_noise(give) / dp_range
                                         if bf.tables else float("nan")),
                **{f"cell_{k}": v for k, v in cell.items()},
                multiplier=(cell["keep"] / cell["give_back"]) ** 2,
                multiplier_free_vs_keep=(cell["keep"] / cell["free"]) ** 2,
                multiplier_free_vs_baseline=(cell["baseline"] / cell["free"]) ** 2,
            ))
            r = rows[-1]
            print(f"{label:10} rho={case['rho']:<6g} seed={case['seed']} covered={r['covered']:2} "
                  f"range BF/DP={r['range_ratio_bf_dp']:.2f} "
                  f"1-way share {r['ordered_one_way_share_baseline']:.2f}"
                  f"->{r['ordered_one_way_share_give_back']:.2f} "
                  f"multiplier={r['multiplier']:.3f} "
                  f"free/baseline={r['multiplier_free_vs_baseline']:.3f}", flush=True)

    frame = pd.DataFrame(rows).sort_values(["target", "rho", "seed"])
    out = ROOT / "analysis"
    frame.to_csv(out / "allocation_ceiling.csv", index=False)
    observed = pd.read_csv(out / "summary.csv")
    obs = observed[(observed.alpha == 0) & (observed.arm == "blowfish")].set_index("rho").cell_error
    rhos = sorted(obs.index)
    elasticity = float(np.mean([math.log(obs[a] / obs[b]) / math.log(b / a)
                                for a, b in zip(rhos, rhos[1:])]))
    summary = frame.groupby(["target", "rho"]).agg(
        covered=("covered", "mean"),
        range_ratio_bf_dp=("range_ratio_bf_dp", "mean"),
        one_way_share_baseline=("ordered_one_way_share_baseline", "mean"),
        one_way_share_give_back=("ordered_one_way_share_give_back", "mean"),
        multiplier=("multiplier", "mean"),
        multiplier_max=("multiplier", "max"),
        free_vs_baseline=("multiplier_free_vs_baseline", "mean"))
    summary["cell_error_gain_estimate"] = 1 - summary.multiplier ** -elasticity
    summary["free_gain_estimate"] = 1 - summary.free_vs_baseline ** -elasticity
    summary.to_csv(out / "allocation_ceiling_summary.csv")
    print(f"\nE_C elasticity in rho (Blowfish, α=0): {elasticity:.3f}")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
