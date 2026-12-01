"""Small, self-contained Gaussian measurement/reconstruction screen; see PROTOCOL.md."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import null_space

from experiment.mechanism.policy import PolicyGraph

HERE = Path(__file__).resolve().parent
FAMILIES = ("smooth", "multimodal", "spiky")
STRENGTHS = np.r_[0., np.logspace(-6, 6, 49)]
TOTALS = (100, 1000, 10000)
RHOS = (.0025, .01, .04)


def smoothing(m, kernel):
    out = np.zeros((m + len(kernel) - 1, m))
    for j in range(m):
        out[j:j + len(kernel), j] = kernel
    return out


def operators(m, theta):
    graph = PolicyGraph(("age",), (m,), (theta,), "bounded")
    matrices = {
        "counts": np.eye(m),
        "haney": np.asarray(graph.P_G.T @ graph.inverse),
        "smooth3": smoothing(m, np.array([.25, .5, .25])),
        "smooth5": smoothing(m, np.array([.0625, .25, .375, .25, .0625])),
    }
    edges = [(i, j) for i in range(m) for j in range(i + 1, min(m, i + theta + 1))]
    answer = {}
    for name, A in matrices.items():
        delta = max(np.linalg.norm(A[:, i] - A[:, j]) for i, j in edges)
        answer[name] = (A, float(delta))
    np.testing.assert_allclose(answer["haney"][1], graph.sensitivity, rtol=1e-10)
    return answer


def workloads(m):
    ranges = []
    for start in range(m):
        for end in range(start + 1, m + 1):
            row = np.zeros(m)
            row[start:end] = 1
            ranges.append(row)
    return {"cells": np.eye(m), "ranges": np.array(ranges)}


def fixtures(m, seed, number):
    rng = np.random.default_rng(seed + m)
    positions = np.arange(m)
    result = {}
    for family in FAMILIES:
        rows = []
        for _ in range(number):
            if family == "smooth":
                center = rng.uniform(.2, .8) * (m - 1)
                width = rng.uniform(.12, .24) * m
                p = np.exp(-.5 * ((positions - center) / width) ** 2)
            elif family == "multimodal":
                modes = int(rng.integers(2, 4))
                centers = np.linspace(.15, .85, modes) * (m - 1)
                centers += rng.uniform(-.04, .04, modes) * m
                weights = rng.dirichlet(np.full(modes, 2.))
                widths = rng.uniform(.045, .09, modes) * m
                p = sum(w * np.exp(-.5 * ((positions - c) / s) ** 2) / s
                        for c, s, w in zip(centers, widths, weights))
            else:
                p = np.zeros(m)
                modes = int(rng.integers(1, 5))
                p[rng.choice(m, modes, replace=False)] = rng.dirichlet(np.ones(modes))
            p = .98 * p / p.sum() + .02 / m
            rows.append(p)
        result[family] = np.array(rows)
    return result


def round_counts(probabilities, total):
    expected = probabilities * total
    out = np.floor(expected).astype(int)
    for i, row in enumerate(out):
        remaining = total - row.sum()
        row[np.argsort(-(expected[i] - row), kind="stable")[:remaining]] += 1
    assert np.all(out.sum(axis=1) == total) and np.all(out >= 0)
    return out.astype(float)


def candidates(A, delta, rho):
    m = A.shape[1]
    B = null_space(np.ones((1, m)))
    C = A @ B
    sigma = delta / np.sqrt(2 * rho)
    information = C.T @ C / sigma ** 2
    penalties = {
        "uniform": np.eye(m),
        "first_difference": np.diff(np.eye(m), axis=0),
        "second_difference": np.diff(np.eye(m), n=2, axis=0),
    }
    result = []
    for penalty, D in penalties.items():
        R = (D @ B).T @ (D @ B)
        R *= np.trace(information) / np.trace(R)
        for strength in STRENGTHS:
            if strength == 0 and penalty != "uniform":
                continue
            T = np.linalg.solve(information + strength * R, C.T / sigma ** 2)
            decode = B @ T
            response = decode @ A
            result.append({
                "penalty": "none" if strength == 0 else penalty,
                "strength": float(strength), "sigma": float(sigma),
                "decode": decode, "response": response,
                "bias": response - np.eye(m),
                "covariance": sigma ** 2 * decode @ decode.T,
            })
    return result


def risk(candidate, histograms, W):
    m = histograms.shape[1]
    centered = histograms - histograms.sum(axis=1, keepdims=True) / m
    query_bias = centered @ candidate["bias"].T @ W.T
    squared_bias = np.mean(query_bias ** 2, axis=1)
    variance = float(np.einsum("qi,ij,qj->", W, candidate["covariance"], W) / len(W))
    return squared_bias + variance, squared_bias, variance


def settings(candidate, name):
    return {"measurement": name, "penalty": candidate["penalty"],
            "strength": candidate["strength"], "sigma": candidate["sigma"]}


def select(bank, tuning, W):
    winners = {}
    for name, options in bank.items():
        scores = [float(risk(option, tuning, W)[0].mean()) for option in options]
        index = int(np.argmin(scores))
        winners[name] = (options[index], scores[index], name)
    smooth_name = min(("smooth3", "smooth5"), key=lambda name: winners[name][1])
    winners["smooth"] = winners[smooth_name]
    return winners


def interval(numerator, denominator, rng):
    indices = rng.integers(0, len(numerator), (1000, len(numerator)))
    ratios = np.sqrt(numerator[indices].mean(axis=1) / denominator[indices].mean(axis=1))
    return np.quantile(ratios, [.025, .975]).tolist()


def simplex(values, total):
    ordered = np.sort(values, axis=-1)[..., ::-1]
    thresholds = (np.cumsum(ordered, axis=-1) - total) / np.arange(1, values.shape[-1] + 1)
    active = np.sum(ordered > thresholds, axis=-1) - 1
    shift = np.take_along_axis(thresholds, active[..., None], axis=-1)
    return np.maximum(values - shift, 0.)


def projection_check(config, selections, test, ws):
    """Frozen linear estimators, projected afterwards; no extra tuning."""
    m, total, theta, rho = (config[k] for k in ("bins", "total", "theta", "rho"))
    if m != 17 or theta != 1:
        return []
    rng = np.random.default_rng(np.random.SeedSequence([2026113004, m, total, theta, int(rho * 1e6)]))
    answer = []
    for family in FAMILIES:
        hist = test[family][:8]
        # Coupling is for variance reduction only. Each marginal draw is standard normal.
        max_rows = max(pair[0]["decode"].shape[1]
                       for group in selections.values() for winner in group.values()
                       for pair in winner.values())
        z = rng.standard_normal((len(hist), 512, max_rows))
        for tuning in ("pooled", family):
            for workload, W in ws.items():
                scores = {}
                for arm in ("smooth", "haney", "counts"):
                    candidate, _, name = selections[tuning][workload][arm]
                    center = total / m
                    mean = center + (hist - center) @ candidate["response"].T
                    noisy = mean[:, None, :] + candidate["sigma"] * (
                        z[..., :candidate["decode"].shape[1]] @ candidate["decode"].T)
                    estimate = simplex(noisy, total)
                    assert np.min(estimate) >= 0
                    np.testing.assert_allclose(estimate.sum(axis=-1), total, atol=1e-8)
                    errors = estimate - hist[:, None, :]
                    gram = W.T @ W / len(W)
                    per_hist = np.einsum("hsi,ij,hsj->hs", errors, gram, errors).mean(axis=1)
                    scores[arm] = {"rmse": float(np.sqrt(per_hist.mean()) / total),
                                   "per_histogram_mse": (per_hist / total ** 2).tolist(),
                                   "settings": settings(candidate, name)}
                answer.append({**config, "tuning": tuning, "test_family": family,
                               "workload": workload, "methods": scores,
                               "ratio": scores["smooth"]["rmse"] / scores["haney"]["rmse"]})
    return answer


def benchmark():
    """Reproduce prior mean-per-query-SD calculation and strengthen Haney baseline."""
    m = 17
    B = null_space(np.ones((1, m)))
    answer = []
    for theta in (1, 2, 3):
        ops = operators(m, theta)
        graph = PolicyGraph(("age",), (m,), (theta,), "bounded")
        for workload, W in workloads(m).items():
            reference = np.sqrt(np.einsum("qi,ij,qj->q", W, B @ B.T, W).clip(0))
            scale = reference.mean()
            for name, (A, delta) in ops.items():
                decoder = B @ np.linalg.pinv(A @ B)
                covariance = delta ** 2 / 2 * decoder @ decoder.T
                sd = np.sqrt(np.einsum("qi,ij,qj->q", W, covariance, W).clip(0))
                answer.append({"theta": theta, "workload": workload, "method": name,
                               "decoder": "known_total_GLS", "sensitivity": delta,
                               "condition": float(np.linalg.cond(A @ B)),
                               "ratio": float(sd.mean() / scale)})
            covariance = ops["haney"][1] ** 2 / 2 * (graph.P_G @ graph.P_G.T).toarray()
            sd = np.sqrt(np.einsum("qi,ij,qj->q", W, covariance, W).clip(0))
            answer.append({"theta": theta, "workload": workload, "method": "haney",
                           "decoder": "previous_unconditioned", "ratio": float(sd.mean() / scale)})
    return answer


def checks():
    ops = operators(17, 1)
    np.testing.assert_allclose([ops["counts"][1], ops["smooth3"][1]], [np.sqrt(2), .5])
    np.testing.assert_allclose(operators(17, 2)["smooth3"][1], np.sqrt(.625))
    np.testing.assert_allclose(operators(17, 3)["smooth3"][1], np.sqrt(.75))
    rng = np.random.default_rng(2026113000)
    x = rng.multinomial(1000, np.full(17, 1 / 17))
    for name, (A, delta) in ops.items():
        if name.startswith("smooth"):
            np.testing.assert_allclose(A.sum(axis=0), 1)
        candidate = candidates(A, delta, .01)[0]
        estimate = 1000 / 17 + candidate["response"] @ (x - 1000 / 17)
        np.testing.assert_allclose(estimate, x, atol=1e-6)
        np.testing.assert_allclose(candidate["decode"].sum(axis=0), 0, atol=1e-8)
        if name == "haney":
            draws = candidate["sigma"] * rng.standard_normal((30000, len(A))) @ candidate["decode"].T
            analytic = np.trace(candidate["covariance"])
            np.testing.assert_allclose(np.mean(np.sum(draws ** 2, axis=1)), analytic, rtol=.025)
    projected = simplex(rng.normal(0, 20, (100, 17)), 100)
    np.testing.assert_allclose(projected.sum(axis=1), 100)
    assert np.min(projected) >= 0
    baseline = benchmark()
    values = {(r["method"], r["workload"], r["decoder"]): r["ratio"]
              for r in baseline if r["theta"] == 1}
    np.testing.assert_allclose(values["smooth3", "ranges", "known_total_GLS"], 2.334800, rtol=3e-5)
    np.testing.assert_allclose(values["smooth5", "cells", "known_total_GLS"], 40.9084, rtol=1e-5)
    print("Checks passed: sensitivities, recovery, public total, covariance, simplex, prior benchmark.", flush=True)
    return baseline


def analyze(result):
    rows = result["analytic"]
    lines = ["# Smooth reconstruction screen", "", "Run date: 2026-11-30. See PROTOCOL.md for the frozen design.", "",
             "Ratios below 1 favor smoothing; all comparisons use equally tuned Haney reconstruction.",
             "Primary errors integrate Gaussian noise exactly. Settings were selected on separate synthetic fixtures.", "",
             "## Reference setting: 17 bins, N=1,000, theta=1, rho=.01", "",
             "| Tuning | Test family | Cell RMSE ratio | Range RMSE ratio |", "|---|---|---:|---:|"]
    reference = [r for r in rows if r["bins"] == 17 and r["total"] == 1000 and r["theta"] == 1 and r["rho"] == .01]
    for tuning, family in [("pooled", f) for f in (*FAMILIES, "pooled")] + [(f, f) for f in FAMILIES]:
        entries = {r["workload"]: r for r in reference if r["tuning"] == tuning and r["test_family"] == family}
        lines.append(f"| {tuning} | {family} | {entries['cells']['ratio']:.3f} | {entries['ranges']['ratio']:.3f} |")
    lines.extend(["", "## Prespecified follow-up screen", ""])
    qualified = []
    for tuning in ("pooled", *FAMILIES):
        for family in FAMILIES:
            if tuning not in ("pooled", family):
                continue
            for workload in ("cells", "ranges"):
                hits = []
                for rho in RHOS:
                    row = next(r for r in rows if all(r[k] == v for k, v in {
                        "bins": 17, "total": 1000, "theta": 1, "rho": rho,
                        "tuning": tuning, "test_family": family, "workload": workload}.items()))
                    projected = next(r for r in result["projected"] if all(r[k] == row[k]
                                     for k in ("bins", "total", "theta", "rho", "tuning", "test_family", "workload")))
                    if row["ratio"] <= .90 and projected["ratio"] < 1:
                        hits.append(rho)
                if len(hits) >= 2:
                    qualified.append({"tuning": tuning, "family": family, "workload": workload, "rho": hits})
    if qualified:
        lines.append("These narrow settings met the >=10% held-out linear RMSE improvement rule at >=2 budgets, with improvement retained after projection:")
        lines.extend(f"- {q['family']}, {q['workload']}, {q['tuning']} tuning; rho={q['rho']}" for q in qualified)
        lines.append("This is a screen for a focused replication, not evidence of general superiority or a reason to integrate into AIM yet.")
    else:
        lines.append("No setting met the >=10% improvement rule at >=2 budgets for N=1,000 while retaining an improvement after projection. Stop these kernels with this reconstruction menu here; do not integrate into AIM on this evidence.")
    lines.extend(["", "## Complete numerical results", "",
                  "results/full.json contains all grids, fixtures, chosen settings, per-histogram risks, bias/variance decomposition, paired shape-bootstrap intervals, and projection diagnostics.",
                  "Intervals are pointwise and exploratory; queries within a histogram are not independent replicates.",
                  "Family-specific tuning assumes a public family label. The linear screen permits negative estimates; projected results are valid nonnegative histograms with the known total.",
                  "This tests the stated kernels and three quadratic penalties. It does not rule out other kernels, nonlinear estimators, or data-dependent methods with proper privacy accounting.", "",
                  "Authoring guidance: Kassis et al. (2026), Scientific Agent Skills, https://doi.org/10.48550/arXiv.2609.00065.", ""])
    return "\n".join(lines), qualified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    baseline = checks()
    if args.check:
        return
    result = {"protocol_date": "2026-11-30", "versions": {"python": platform.python_version(),
              "numpy": np.__version__, "scipy": scipy.__version__},
              "source_hashes": {}, "unbiased_benchmark": baseline,
              "fixtures": {}, "analytic": [], "projected": []}
    for path in (Path(__file__), HERE / "PROTOCOL.md", Path("experiment/mechanism/policy.py")):
        result["source_hashes"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    boot_rng = np.random.default_rng(2026113003)
    for m in (17, 16):
        tune_p = fixtures(m, 2026113001, 24)
        test_p = fixtures(m, 2026113002, 48)
        result["fixtures"][str(m)] = {"tuning": {k: v.tolist() for k, v in tune_p.items()},
                                      "test": {k: v.tolist() for k, v in test_p.items()}}
        ws = workloads(m)
        for total in TOTALS:
            tune = {k: round_counts(v, total) for k, v in tune_p.items()}
            test = {k: round_counts(v, total) for k, v in test_p.items()}
            tune["pooled"] = np.concatenate(list(tune.values()))
            test["pooled"] = np.concatenate(list(test.values()))
            for theta in (1, 2, 3):
                ops = operators(m, theta)
                for rho in RHOS:
                    config = {"bins": m, "total": total, "theta": theta, "rho": rho}
                    bank = {name: candidates(A, delta, rho) for name, (A, delta) in ops.items()}
                    selections = {group: {workload: select(bank, hist, W) for workload, W in ws.items()}
                                  for group, hist in tune.items()}
                    for group, chosen in selections.items():
                        for family in ((*FAMILIES, "pooled") if group == "pooled" else (group,)):
                            hist = test[family]
                            for workload, W in ws.items():
                                scores = {}
                                for arm in ("counts", "haney", "smooth3", "smooth5", "smooth"):
                                    candidate, tune_mse, name = chosen[workload][arm]
                                    mse, bias, variance = risk(candidate, hist, W)
                                    scores[arm] = {"settings": settings(candidate, name),
                                        "tuning_mse": tune_mse / total ** 2,
                                        "rmse": float(np.sqrt(mse.mean()) / total),
                                        "bias_squared": float(bias.mean() / total ** 2),
                                        "variance": variance / total ** 2,
                                        "per_histogram_mse": (mse / total ** 2).tolist()}
                                numerator = np.array(scores["smooth"]["per_histogram_mse"])
                                denominator = np.array(scores["haney"]["per_histogram_mse"])
                                result["analytic"].append({**config, "tuning": group,
                                    "test_family": family, "workload": workload, "methods": scores,
                                    "ratio": scores["smooth"]["rmse"] / scores["haney"]["rmse"],
                                    "ratio_ci95": interval(numerator, denominator, boot_rng)})
                    result["projected"].extend(projection_check(config, selections, test, ws))
                    print(f"Completed bins={m}, N={total}, theta={theta}, rho={rho}", flush=True)
    report, qualified = analyze(result)
    result["qualified_followups"] = qualified
    (HERE / "results").mkdir(exist_ok=True)
    serialized = json.dumps(result, indent=2, allow_nan=False)
    (HERE / "results" / "full.json").write_text(serialized + "\n", encoding="utf-8")
    (HERE / "RESULT.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()

