# AGENTS.md

## Start here

Read [the current handoff](docs/research/HANDOFF_2026-12-06.md), then
[NEW_MACHINE.md](docs/research/NEW_MACHINE.md). These describe the active
research. Archived instructions are historical records, not active rules.

## Work and communication

- Keep explanations short, concrete, and one idea at a time. Distinguish
  demonstrated results from hypotheses. Let the user lead research ideation.
- Use available research skills when relevant: experimental-design,
  statistical-analysis, scientific-critical-thinking, literature-review,
  scientific-visualization. Read the selected skill and briefly announce it.
- Work on `experiment/aim-attribute-accounting` or a new branch from it.
  Never commit to main, reset branches, discard work, or push without a request.
- Main stays at `48f304e3efcf0f77eb4266b1e43e0957420ede1b`.
  Historical research stays on `archive/aim-research-2026-12-01`, commit
  `78ab1460509d6ab7549bdeb784b0735b8a5bce48`.
- Do not launch confirmation sweeps as part of setup or cleanup. The fixed
  study is a supporting ablation; its confirmation is on hold.

## Active experiment and claim boundaries

- Compare scalar and per-attribute accounting on the SAME fully adaptive
  Blowfish AIM and Cartesian product policy. Adult has six ordered threshold
  attributes; this is not age-only and not whole-record DP.
- Each policy edge changes one field of one record. Each measurement charges
  every field in its clique in full; SELECT charges all fields. The current
  code does not infer exposure constraints for arbitrary multi-field policies.
- The Adult pilot is one paired seed: scalar error 0.14744743, extra-fitting
  scalar 0.14732482, attribute 0.11639422. No confirmed performance claim.
- Attribute accounting is explicit in Accounting for Secrets. This experiment
  is a full-adaptive-AIM application, not the draft's full local BF-AIM algorithm.
  Its accuracy theorems do not automatically apply to this pilot.

## Evidence preservation

- Preserve both frozen studies, manifests, noisy NPZ checkpoints and source
  ZIPs. New experimental code/config belongs in a separately versioned study;
  do not silently edit frozen sources or overwrite past results.
- Adaptive fingerprint: `484021b8cb10a53dd319d7930ec9596639dd0884c5eba36f973d2525fcd7fc65`.
- Fixed fingerprint: `8207e1de4002587b1b01f81dfbc45e0da4c4263d600c2c359d7ff24f94bf0a46`.
- These hash exact bytes, including line endings. Keep `.gitattributes` rules.
  Verify before fitting: `python -B -m experiment.diagnostics.handoff_check`.
- Do not run `git clean` or delete old runtimes/caches. They are ignored and
  remain on the original machine; rebuild environments on the new machine.

## Runtime and implementation boundaries

- Use Linux or WSL Ubuntu for JAX. Build a new venv from
  `environment/requirements-linux-cpu.lock.txt`; do not copy a venv binary tree.
- Run modules from the repository root, with no PYTHONPATH overrides.
- Give concurrent JAX processes distinct caches. Use PYTHONHASHSEED=0 and two
  BLAS/OpenMP threads. Never assume the old `tmp/` runtime exists.
- Keep privacy code under `experiment/mechanism/` independent of evaluation.
  Truth-based evaluation is a public-benchmark diagnostic, not a free private
  operation. Never log fresh private scores.
- Baseline `aim.py`, `pgm.py`, `policy.py`, `data.py` and metrics remain unchanged.
  Preserve named-clique order, CSC edge construction, and exact sensitivities.
  Projection is eager (`jax.disable_jit`), fitting is jitted. Use 1000 iterations
  per round and 5000 final unless a new versioned study changes this explicitly.
- Bounded totals are public. An add/remove extension must account for row count.

## Further reading

- [Adaptive protocol](experiment/studies/adaptive_accounting/PROTOCOL.md)
- [Reference audit](experiment/studies/adaptive_accounting/REFERENCE_AUDIT.md)
- [Pilot](experiment/studies/adaptive_accounting/PILOT.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Archived instructions](docs/archive/instructions/README.md)
