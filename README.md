# Blowfish AIM research

**Continue here:** [Research handoff, 2026-12-06](docs/research/HANDOFF_2026-12-06.md).
For a new machine, read [setup and recovery](docs/research/NEW_MACHINE.md).
The root [AGENTS.md](AGENTS.md) is self-contained; this chat and Codex memory
are not required.

The active branch is `experiment/aim-attribute-accounting`. It compares fully
adaptive Blowfish AIM with one shared budget versus attribute exposure budgets,
under the same product policy. One Adult paired pilot found about 21% lower
three-way error; this is exploratory, not a confirmed performance claim.

| Variant | Rounds | Mean normalized three-way L1 error |
|---|---:|---:|
| Adaptive scalar baseline | 25 | 0.14744743 |
| Scalar + 7000 extra fitting iterations | 25 | 0.14732482 |
| Adaptive attribute accounting | 32 | 0.11639422 |

Read the [pilot report](experiment/studies/adaptive_accounting/PILOT.md),
[plain one-page PDF](output/pdf/aim_attribute_accounting_simple_report.pdf),
and [figures with CSV data](experiment/studies/adaptive_accounting/figures/pilot_484021b8cb10/README.md).
The 240-fit adaptive confirmation is prepared but not launched. The fixed
study is preserved as a supporting ablation, with confirmation on hold.

## Check without fitting

Requires Python 3.11+ and Git; no JAX, NumPy or network access:

```bash
python -B -m experiment.diagnostics.handoff_check
```

For toy model validation in the Linux research environment:

```bash
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
 BLOWFISH_JAX_CACHE=/tmp/aim-handoff-check \
 python -B -m experiment.diagnostics.handoff_check --integration
```

This wrapper reports to stdout and does not overwrite frozen validation files.

## Where things live

- Active code: `experiment/mechanism/adaptive_accounting/`.
- Protocol, cases, checkpoints and source ZIP: `experiment/studies/adaptive_accounting/`.
- Supporting fixed study: `experiment/studies/attribute_accounting/`.
- Draft paper: [Accounting for Secrets](docs/papers/Accounting%20for%20Secrets%20-%20Structure%20and%20Budget%20Design%20for%20Policy-Aware%20Data%20Synthesis%20%28draft%202026-11%29.pdf).
- Transfer/runtime details: `docs/research/NEW_MACHINE.md`, `environment/`.
- Historical instructions: `docs/archive/instructions/`; the old main README is
  archived there. Older experiments remain on the archive branch, not in the
  active working tree. Do not restore the entire branch into this one.

## Continue from GitHub

Use the research branch, not main:

```bash
git clone --config core.autocrlf=false --branch experiment/aim-attribute-accounting https://github.com/gauthamramesh3110/blowfish-aim-adult.git
cd blowfish-aim-adult
git branch --track main origin/main
git branch --track archive/aim-research-2026-12-01 origin/archive/aim-research-2026-12-01
python -B -m experiment.diagnostics.handoff_check
```

These branch-creation commands are for a fresh clone. The local main/archive
anchors let the read-only verifier check preserved history. Read AGENTS.md and
[NEW_MACHINE.md](docs/research/NEW_MACHINE.md) next; rebuild the environment only
when you need fitting. No existing venv or offline transfer package is required
for active research. The offline package remains an additional forensic backup.
The separate `blowfish-tabpe` project is not part of this repository or package.
