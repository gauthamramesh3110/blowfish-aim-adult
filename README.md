# Policy-Aware AIM on Adult

What happens to a state-of-the-art DP synthetic data mechanism when you swap
its privacy definition for a more specific one?

This runs [AIM](docs/papers) — an adaptive select–measure–fit mechanism for
differentially private synthetic data — under a **Blowfish policy** instead of
standard differential privacy, and measures what that buys and what it costs on
the Adult census dataset.

## The idea in one paragraph

Standard DP promises that *any* two neighbouring databases look alike. A
Blowfish policy says which pairs actually need to: it is a graph per attribute,
where an edge between two values is a promise that those values stay
indistinguishable. Put a **threshold graph** on `age` — every pair within 7
years joined — and you have declined to hide whether someone is 30 or 34, while
still hiding whether they are 30 or 60. The hypothesis under test is that
queries spanning many ages get cheaper, because the mechanism no longer has to
protect distinctions inside that band.

The mechanism releases weights on the policy graph's **edges** rather than
counts on its **cells** (`x_G = P_G⁻¹x`, from the Design paper). Noise goes
there, where it stays isotropic, and is never reconstructed back.

## What is measured

Two metrics, both taken from the literature rather than invented here:

- **Workload error** — the mean L1 error over all 364 3-way marginals,
  normalised by `n`. AIM's own metric; it measures *cell-level* accuracy.
- **Range error** — the error of every interval query on an ordinal attribute
  ("how many people are aged 30–45?"), in records, grouped by the interval's
  **width**: how many adjacent values it spans. Reported per width band, never
  pooled.

## What is run

A 2×2 over the two things that vary — the privacy definition, and what the
mechanism releases:

| | stock — release the marginal | policy — release `x_G` |
|---|---|---|
| **bounded DP** | `bounded-stock` | `bounded-policy` |
| **unbounded DP** | `unbounded-stock` | `unbounded-policy` |

**100 runs** — 5 zCDP budgets × 4 arms × 5 seeds, all arms on the same seeds so
every comparison is paired.

All **fourteen** attributes of Adult are in play. The implied joint is 9.4×10¹⁴
cells and is never formed anywhere: the data stays as records, the model is a
graphical model over the measured cliques, and the policy transform is a
Kronecker factorisation of the product graph's Laplacian rather than a dense
inverse. Six attributes are ordinal and carry threshold graphs; the rest carry
partitions or complete graphs. The earlier five-attribute experiment is frozen
in [docs/archive/](docs/archive).

![Range error ratio, policy / stock, by attribute](docs/figures/range-ratio-by-attribute.svg)

*Range error ratio, policy ÷ stock, at `rho = 0.16`, one panel per ordinal
attribute. Below the dashed line the policy arm has the lower error. Under
bounded DP all six cross below 1.0; under unbounded DP only three ever do.*

Figures, tables and the full budget × width grid are in
**[experiment-results.md](docs/experiment-results.md)**; what follows from them
and the next steps are in **[conclusions.md](docs/conclusions.md)**.

## Docs

| | |
|---|---|
| **[experiment-results.md](docs/experiment-results.md)** | Readings, figures and the full grid — the measurements themselves |
| **[conclusions.md](docs/conclusions.md)** | What those readings support, and what they do not |
| **[kronecker-sum.md](docs/kronecker-sum.md)** | What a Kronecker sum is, and why the policy transform needs one |
| **[policy-aware-aim-spec.md](docs/policy-aware-aim-spec.md)** | The specification: data, policy, the `P_G` transform, sensitivity, protocol, metrics, reference values |
| **[architecture.md](docs/architecture.md)** | Module layout, the privacy boundary, and the mechanics of the transform |
| **[docs/archive/](docs/archive)** | The superseded five-attribute experiment, frozen |
| **[docs/papers/](docs/papers)** | The six source papers |

## Running it

Inference is [Private-PGM](https://github.com/ryan112358/mbi), so `pip install
-r requirements.txt` — that pulls `jax`, `optax`, `networkx` and `scipy` behind
it. Everything else is `numpy`.

```bash
export PYTHONPATH=experiment/mechanism:experiment/evaluation

python experiment/run.py                    # the sweep -- 100 runs, ~2.8 h
python experiment/run.py --dataset adult5   # a different schema, same code
python experiment/evaluation/analyze.py     # tables
python experiment/evaluation/figures.py     # figures -> docs/figures/
```

The attribute set and the policy are **arguments**. A dataset is a spec in
`experiment/mechanism/datasets/` — a CSV path and a column list declaring each
attribute's encoding and its Blowfish graph — and no mechanism code changes to
add one.

The sweep writes a JAX compilation cache to `.jaxcache/` (gitignored; it grows
to a few hundred MB). It is worth roughly 5× on a cold machine and is why the
sweep takes hours rather than a day — see the note at the top of `pgm.py`.
Deleting it costs time, never correctness.

`run.py` writes `experiment/results/sweep.json` after each budget block, so
partial results survive an interrupt. The committed `sweep.json` is what the
results doc reports, so `analyze.py` and `figures.py` work without re-running.

Each module has a self-test:

```bash
python experiment/mechanism/data.py      # dataset invariants
python experiment/mechanism/policy.py    # graph sizes, sensitivity, round-trip
python experiment/mechanism/pgm.py       # axis alignment, the P_G query, its adjoint
python experiment/mechanism/aim.py       # end-to-end smoke test
```

## Layout

```
dataset/adult.csv          32,561 records
experiment/
  mechanism/               the DP algorithm -- sees real data, spends budget
    schema.py              Schema, Attribute, and the three Blowfish graph kinds
    data.py                CSV -> integer records + a Schema.  Encoders only
    datasets/              one spec per dataset (adult.py, adult5.py)
    policy.py              Blowfish policy graphs: build, transform, sensitivity
    pgm.py                 Private-PGM adapter: cliques, the P_G query, the fit
    aim.py                 the SELECT / MEASURE / refit loop
  evaluation/              scoring -- post-processing, sees ground truth
    metrics.py             workload error, range error by width
    analyze.py             sweep.json -> tables
    figures.py             sweep.json -> SVGs
    results.py             read a sweep file and its schema block
  run.py                   the harness, the only module importing both sides
```

The `mechanism/` / `evaluation/` split is the **privacy boundary**, not just
tidiness: `mechanism/` is what would ship, `evaluation/` reads ground truth to
score the output — something you could not do in a real deployment. Nothing in
`mechanism/` imports `evaluation/`, and that is checkable.
