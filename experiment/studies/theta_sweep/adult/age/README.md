# Age-threshold study

This study fixes the privacy budget at `rho=0.16` and changes only the radius
of Adult’s age threshold graph:

```text
theta = 1, 2, 3, 5, 8, 12, 15
```

It measures age-range error by interval width and records how often AIM selects
a marginal containing age. Five seeds are used. The standard-DP baseline is
run once per neighbour rule because it does not use `theta`.

Smaller `theta` protects fewer age substitutions directly; larger `theta`
protects more. The result is therefore a privacy-policy/utility curve, not a
hyperparameter search for free accuracy. Age is encoded in public five-year
bands, so `theta` is measured in five-year bin steps.

The [shared theta-sweep runner](../../README.md) creates schema variants in
memory and does not modify the Adult dataset declaration. Results live in
`experiment/studies/theta_sweep/adult/age/results/`; figures and the
[result](RESULT.md) live in this directory.

## Run

From the repository root:

```bash
export PYTHONPATH=experiment/mechanism:experiment/evaluation:experiment/studies

# Four-run smoke test: bounded, seed 0, theta 1/2/15 plus standard.
.venv/bin/python experiment/studies/theta_sweep/run.py --quick
.venv/bin/python experiment/studies/theta_sweep/analyze.py \
  experiment/studies/theta_sweep/adult/age/results/quick.json

# Bounded study: 40 runs.
.venv/bin/python experiment/studies/theta_sweep/run.py --relations bounded

# Full bounded and unbounded study: 80 runs.
.venv/bin/python experiment/studies/theta_sweep/run.py
.venv/bin/python experiment/studies/theta_sweep/analyze.py
.venv/bin/python experiment/studies/theta_sweep/figures.py
```

Use `--resume` to continue a compatible interrupted sweep. This runner uses a
separate JAX cache, `.jaxcache-theta-sweep`.
